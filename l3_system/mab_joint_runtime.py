"""A/C/B/D research orchestration for one source-mapped mAb joint-action cycle."""
from __future__ import annotations

import math
import time
from uuid import uuid4

import numpy as np

from l3_system.decision_agent import DecisionAgent
from l3_system.execution.joint_action_gateway import JointActionGateway
from l3_system.scheduling.leased_scheduler import LeasedScheduler
from l3_system.scheduling.worker_registry import Worker, WorkerRegistry


class MAbJointOrchestrator:
    """Plan with A, dispatch component tasks with C, execute once through B, review with D.

    The three process-unit component workers are in-process logical workers. They
    are not three supervisory agents or separate OS processes. Upstream currently
    uses the SMPL steady reference, buffer uses the B04 PI controller, and capture
    is held at the source no-switch value. This is a research integration probe,
    not a trained multi-agent policy.
    """

    def __init__(
        self,
        *,
        executor,
        monitor,
        partition_config,
        buffer_policy,
        decision=None,
        scheduler=None,
        worker_registry=None,
        clock=time.monotonic,
        cycle_timeout_seconds=5.0,
        lease_duration_seconds=30.0,
    ):
        self.executor = executor
        self.adapter = executor.adapter
        self.monitor = monitor
        self.partition_config = dict(partition_config)
        self.decision = decision or DecisionAgent()
        self.clock = clock
        for name, value in (
            ("cycle_timeout_seconds", cycle_timeout_seconds),
            ("lease_duration_seconds", lease_duration_seconds),
        ):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        self.cycle_timeout_seconds = float(cycle_timeout_seconds)
        self.lease_duration_seconds = float(lease_duration_seconds)
        self.scheduler = scheduler or LeasedScheduler(assignment_namespace=uuid4().hex)
        self.worker_registry = worker_registry or WorkerRegistry(heartbeat_timeout=60.0)
        self.buffer_policy = buffer_policy
        self.takeover_required = False
        self._validate_partition_policy_contract()
        self.gateway = JointActionGateway(
            executor, monitor, self.partition_config, clock=self.clock
        )
        self._register_component_workers()

    def _validate_partition_policy_contract(self):
        expected = {
            "upstream": (list(range(7)), list(range(17))),
            "buffer": ([7], [17]),
            "capture": ([8], [1956]),
        }
        if self.adapter.metadata.get("environment_id") != "MAbEnvGym":
            raise ValueError("MAbJointOrchestrator requires MAbEnvGym")
        if (self.partition_config.get("training_enabled") is not False
                or self.partition_config.get("C05_contract_confirmed") is not False
                or self.partition_config.get("production_acceptance") is not False):
            raise ValueError("This orchestrator is research-only and cannot enable learning or production acceptance")
        if getattr(self.buffer_policy, "adapter", None) is not self.adapter:
            raise ValueError("Buffer PI policy must be bound to the same live mAb adapter")
        if set(row["actor_id"] for row in self.partition_config["partitions"]) != set(expected):
            raise ValueError("Expected upstream, buffer and capture process-unit partitions")
        for row in self.partition_config["partitions"]:
            actor = row["actor_id"]
            if (row["action_indices"] != expected[actor][0]
                    or row["observation_indices"] != expected[actor][1]):
                raise ValueError(f"Partition for {actor} differs from the source-reviewed policy contract")
        if self.partition_config.get("discrete_actions") != {"8": [0, 1]}:
            raise ValueError("Capture switch must retain its declared binary action contract")
        if self.adapter.action_space.shape != (9,) or self.adapter.observation_space.shape != (1970,):
            raise ValueError("Live mAb spaces differ from the frozen partition dimensions")
        if not callable(getattr(self.buffer_policy, "predict_component", None)):
            raise TypeError("buffer_policy must implement predict_component(local_observation)")
        if not callable(getattr(self.buffer_policy, "commit", None)):
            raise TypeError("buffer_policy must implement commit(executed)")

    def _register_component_workers(self):
        now = self.clock()
        for row in self.partition_config["partitions"]:
            actor = row["actor_id"]
            task_type = f"mab_{actor}_action"
            worker = Worker(
                worker_id=actor,
                capabilities=frozenset({task_type}),
                environments=frozenset({"MAbEnvGym"}),
                cost_factor=1.0,
                heartbeat=now,
                load=0.0,
                available=True,
            )
            self.worker_registry.register(worker)

    def _refresh_worker_heartbeats(self, now):
        for worker in self.worker_registry.workers.values():
            WorkerRegistry.update(worker, heartbeat=now, load=0.0, available=True)

    def _propose(self, actor, local_observation, action_indices):
        if actor == "upstream":
            # A fixed, source-provided reference is retained until an upstream
            # controller has a separately validated closed-loop policy.
            value = np.asarray(self.adapter._env.steady_actions, dtype=float)[action_indices]
        elif actor == "buffer":
            # BufferLevelPID consumes only local observation index 17.
            value = self.buffer_policy.predict_component(local_observation)
        elif actor == "capture":
            # Do not switch a capture column until a closed-loop switch policy
            # and its D-reviewed process criteria are separately validated.
            value = np.zeros(len(action_indices), dtype=self.adapter.action_space.dtype)
        else:
            raise ValueError(f"Unknown mAb process actor {actor!r}")
        value = np.asarray(value)
        if (value.dtype.kind not in "fiu" or value.shape != (len(action_indices),)
                or not np.isfinite(value).all()):
            raise ValueError(f"{actor} policy returned an invalid action component")
        return value.astype(float, copy=True)

    def _collect_awarded_assignments(self, plan):
        assignments = {}
        for task in plan["component_tasks"]:
            key = task["subtask_id"]
            assignment = self.scheduler.assignments.get(key)
            if assignment and assignment.get("assignment_status") == "awarded":
                assignments[task["constraints"]["actor_id"]] = dict(assignment)
        return assignments

    def _safe_terminal_feedback(self, assignments, gateway_record):
        try:
            return self._terminal_feedback(assignments, gateway_record), None
        except Exception as error:
            self.takeover_required = True
            return [], type(error).__name__ + ": " + str(error)

    def _terminal_feedback(self, assignments, gateway_record):
        step_delta = gateway_record["step_delta"]
        if step_delta != 0 and not gateway_record["success"]:
            # A step may have happened but its result is uncertain. Keep C's
            # leases active; never turn this into a retryable not-executed task.
            self.takeover_required = True
            return []
        if gateway_record["success"]:
            status, outcome, failure_reason, exclude = "completed", "executed", None, False
        else:
            status, outcome = "failed", "not_executed"
            failure_reason = "safety_rejected" if gateway_record["rejected"] else gateway_record["status"]
            exclude = False if gateway_record["rejected"] else True
        feedback_rows = []
        for actor, assignment in assignments.items():
            feedback = {
                "task_id": assignment["task_id"],
                "subtask_id": assignment["subtask_id"],
                "assignment_id": assignment["assignment_id"],
                "attempt": assignment["attempt"],
                "winner_id": assignment["winner_id"],
                "execution_status": status,
                "outcome": outcome,
                "failure_reason": failure_reason,
                "exclude_failed_agent": exclude,
            }
            receipt = self.scheduler.update_feedback(feedback, now=self.clock())
            feedback_rows.append({"actor_id": actor, "feedback": feedback, "receipt": receipt})
        return feedback_rows

    def run_cycle(self, *, description="执行一次 mAb 缓冲罐液位联合控制周期"):
        if self.takeover_required or self.scheduler.active_agent_tasks:
            raise RuntimeError("Outstanding C assignments or uncertain execution require reconciliation")
        plan = self.decision.create_mab_component_plan(self.partition_config, description=description)
        parent = plan["parent_task"]
        cycle_id = f"{parent['task_id']}:{uuid4().hex}"
        context = self.gateway.begin(cycle_id, timeout_seconds=self.cycle_timeout_seconds)
        tasks = plan["component_tasks"]
        task_by_subtask = {task["subtask_id"]: task for task in tasks}
        assignments = {}
        actions = {}
        feedback = []
        buffer_candidate_pending = False
        now = self.clock()
        self._refresh_worker_heartbeats(now)
        bids_by_subtask = {}
        for task in tasks:
            bids_by_subtask[task["subtask_id"]] = self.worker_registry.bids(
                task,
                now=now,
                environment="MAbEnvGym",
                base_cost=1.0,
                occupied=set(self.scheduler.active_agent_tasks),
            )
        try:
            awards = self.scheduler.schedule_tasks(
                tasks,
                bids_by_subtask,
                now=now,
                lease_duration=self.lease_duration_seconds,
            )
            assignments = self._collect_awarded_assignments(plan)
            if len(awards) != len(tasks) or any(row["assignment_status"] != "awarded" for row in awards):
                record = self.gateway.abort(cycle_id, reason="cnp_component_unassigned")
                feedback, feedback_error = self._safe_terminal_feedback(assignments, record)
                result = self._result(plan, awards, assignments, actions, feedback, record, cycle_id)
                if feedback_error is not None:
                    result["C_feedback_error"] = feedback_error
                return result
            for award in awards:
                assignment = self.scheduler.assignment_for_execution(award, now=self.clock())
                task = task_by_subtask[assignment["subtask_id"]]
                actor = task["constraints"]["actor_id"]
                if assignment["winner_id"] != actor:
                    raise RuntimeError("CNP winner does not match the component policy binding")
                assignments[actor] = assignment
            for task in tasks:
                actor = task["constraints"]["actor_id"]
                local = context["local_observations"][actor]
                action = self._propose(actor, local, task["constraints"]["action_indices"])
                if actor == "buffer":
                    buffer_candidate_pending = True
                accepted = self.gateway.submit(
                    cycle_id,
                    actor,
                    action,
                    state_version=context["state_version"],
                    episode_id=context["episode_id"],
                    coordinate=context["coordinate"],
                )
                if accepted["status"] != "accepted":
                    raise RuntimeError(f"Component {actor} was not accepted")
                actions[actor] = action.tolist()
            record = self.gateway.finish(cycle_id)
        except Exception as error:
            record = self.gateway.finish(cycle_id) if cycle_id in self.gateway._results else self.gateway.abort(
                cycle_id, reason=f"component_orchestration_error:{type(error).__name__}"
            )
            if buffer_candidate_pending:
                self.buffer_policy.commit(False)
                buffer_candidate_pending = False
            assignments.update(self._collect_awarded_assignments(plan))
            feedback, feedback_error = self._safe_terminal_feedback(assignments, record)
            result = self._result(plan, [], assignments, actions, feedback, record, cycle_id)
            result["orchestration_error"] = type(error).__name__ + ": " + str(error)
            if feedback_error is not None:
                result["C_feedback_error"] = feedback_error
            return result

        if buffer_candidate_pending:
            self.buffer_policy.commit(bool(record["success"] and record["step_delta"] == 1))
        feedback, c_error = self._safe_terminal_feedback(assignments, record)
        result = self._result(plan, awards, assignments, actions, feedback, record, cycle_id)
        if c_error is not None:
            result["C_feedback_error"] = c_error
        return result

    def _result(self, plan, awards, assignments, actions, feedback, record, cycle_id):
        c_locks_released = not bool(self.scheduler.active_agent_tasks)
        if not c_locks_released or (record["step_delta"] != 0 and not record["success"]):
            self.takeover_required = True
        c_scheduler_called = any(
            task["subtask_id"] in self.scheduler.tasks for task in plan["component_tasks"]
        )
        roles = ["A"]
        if c_scheduler_called:
            roles.append("C")
        roles.append("B")
        if record["execution_result"] is not None:
            roles.append("D")
        return {
            "summary": {
                "cycle_id": cycle_id,
                "success": bool(record["success"]),
                "A_plan_created": True,
                "C_scheduler_called": c_scheduler_called,
                "C_component_tasks": len(plan["component_tasks"]),
                "C_awards": len(assignments),
                "C_feedback_receipts": len(feedback),
                "C_locks_released": c_locks_released,
                "B_step_delta": record["step_delta"],
                "D_joint_review_required": True,
                "D_review_completed": record["execution_result"] is not None,
                "D_rejected": record["rejected"],
                "supervisory_roles_exercised": roles,
                "process_component_actors": ["upstream", "buffer", "capture"],
                "training_ready": False,
                "C05_contract_confirmed": False,
                "production_acceptance": False,
                "R03_runtime_enabled": False,
                "takeover_required": bool(self.takeover_required or record["takeover_required"]),
            },
            "parent_plan": plan["parent_task"],
            "component_tasks": plan["component_tasks"],
            "C_awards": awards,
            "C_assignments": assignments,
            "component_actions": actions,
            "C_feedback": feedback,
            "B_D_gateway_record": record,
        }
