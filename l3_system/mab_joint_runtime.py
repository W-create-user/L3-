"""A/C/B/D research orchestration for one source-mapped mAb joint-action cycle."""
from __future__ import annotations

from copy import deepcopy
import math
import time
from uuid import uuid4

import numpy as np

from l3_system.algorithms.cnp_protocol import CNPError
from l3_system.decision_agent import DecisionAgent
from l3_system.execution.joint_action_gateway import JointActionGateway
from l3_system.scheduling.leased_scheduler import LeasedScheduler
from l3_system.scheduling.worker_registry import Worker, WorkerRegistry


def _can_match_workers(candidate_sets, reserved_worker):
    """Find a distinct available worker per remaining component."""
    held_by = {}

    def assign(component, seen):
        for worker in candidate_sets[component]:
            if worker == reserved_worker or worker in seen:
                continue
            seen.add(worker)
            if worker not in held_by or assign(held_by[worker], seen):
                held_by[worker] = component
                return True
        return False

    return all(assign(component, set()) for component in range(len(candidate_sets)))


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
        self.partition_config = deepcopy(partition_config)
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
        self._owns_worker_registry = worker_registry is None
        self.worker_registry = worker_registry if worker_registry is not None else WorkerRegistry(heartbeat_timeout=60.0)
        self.buffer_policy = buffer_policy
        self.takeover_required = False
        self._takeover_episode = None
        self._validate_partition_policy_contract()
        self.gateway = JointActionGateway(
            executor, monitor, self.partition_config, clock=self.clock
        )
        if self._owns_worker_registry:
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
        if self._owns_worker_registry:
            for worker in self.worker_registry.workers.values():
                WorkerRegistry.update(worker, heartbeat=now, load=worker.load, available=worker.available)

    def _bids(self, task, now, *, current_winner=None):
        return self.worker_registry.bids(
            task, now=now, environment="MAbEnvGym", base_cost=1.0,
            occupied=set(self.scheduler.active_agent_tasks) - {current_winner},
        )

    def _joint_bids(self, task, remaining_tasks, now):
        bids = self._bids(task, now)
        remaining_candidates = [[bid["agent_id"] for bid in self._bids(remaining, now)]
                                for remaining in remaining_tasks]
        viable = [bid for bid in bids if _can_match_workers(remaining_candidates, bid["agent_id"])]
        filtered = sorted({bid["agent_id"] for bid in bids} - {bid["agent_id"] for bid in viable})
        return viable, filtered

    def _dispatch_ready(self, tasks, assignments):
        now = self.clock()
        for task in tasks:
            assignment = assignments[task["constraints"]["actor_id"]]
            try:
                self.scheduler.assignment_for_execution(assignment, now=now)
            except CNPError:
                return False
            winner = assignment["winner_id"]
            if not any(bid["agent_id"] == winner for bid in self._bids(task, now, current_winner=winner)):
                return False
        return True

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
            if assignment and self.scheduler.get_task_status(task["task_id"], key) == "awarded":
                assignments[task["constraints"]["actor_id"]] = dict(assignment)
        return assignments

    def _feedback(self, actor, assignment, *, status, outcome, reason=None, exclude=False):
        feedback = {
            "task_id": assignment["task_id"], "subtask_id": assignment["subtask_id"],
            "assignment_id": assignment["assignment_id"], "attempt": assignment["attempt"],
            "winner_id": assignment["winner_id"], "execution_status": status, "outcome": outcome,
            "failure_reason": reason, "exclude_failed_agent": exclude,
        }
        # Only this orchestrator can advance the model through its gateway. The
        # caller already established a definite outcome, even if the lease aged.
        receipt = self.scheduler.update_feedback(feedback, now=self.clock(), reconciled=True)
        return {"actor_id": actor, "feedback": feedback, "receipt": receipt}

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
        return [self._feedback(actor, assignment, status=status, outcome=outcome,
                               reason=failure_reason, exclude=exclude)
                for actor, assignment in assignments.items()]

    def run_cycle(self, *, description="执行一次 mAb 缓冲罐液位联合控制周期"):
        if self.takeover_required or self.scheduler.active_agent_tasks:
            raise RuntimeError("Outstanding C assignments or uncertain execution require reconciliation")
        plan = self.decision.create_mab_component_plan(self.partition_config, description=description)
        parent = plan["parent_task"]
        cycle_id = f"{parent['task_id']}:{uuid4().hex}"
        context = self.gateway.begin(cycle_id, timeout_seconds=self.cycle_timeout_seconds)
        tasks = plan["component_tasks"]
        assignments = {}
        actions = {}
        feedback = []
        discarded_assignments = []
        awards = []
        filtered_workers = {}
        buffer_candidate_pending = False
        try:
            self._refresh_worker_heartbeats(self.clock())
            self.scheduler.register_tasks(tasks)
            for index, task in enumerate(tasks):
                now = self.clock()
                viable, filtered = self._joint_bids(task, tasks[index + 1:], now)
                if filtered:
                    filtered_workers[task["constraints"]["actor_id"]] = filtered
                award = self.scheduler.schedule(
                    task, viable, now=now, lease_duration=self.lease_duration_seconds,
                )
                awards.append(award)
                if award["assignment_status"] != "awarded":
                    raise RuntimeError("cnp_component_unassigned")
            assignments = self._collect_awarded_assignments(plan)
            for task in tasks:
                actor = task["constraints"]["actor_id"]
                assignment = assignments[actor]
                winner = assignment["winner_id"]
                now = self.clock()
                live_bids = self._bids(task, now, current_winner=winner)
                if now >= assignment["lease_deadline"] or not any(bid["agent_id"] == winner for bid in live_bids):
                    discarded_assignments.append(self._feedback(
                        actor, assignment, status="failed", outcome="not_executed",
                        reason="component_worker_unavailable_before_dispatch", exclude=True,
                    ))
                    retry = self.scheduler.retry_failed_task(
                        task["task_id"], task["subtask_id"], [bid for bid in live_bids if bid["agent_id"] != winner],
                        now=now, lease_duration=self.lease_duration_seconds,
                    )
                    awards.append(retry)
                    if retry["assignment_status"] != "awarded":
                        raise RuntimeError("no_replacement_component_worker")
                    assignment = retry
                assignments[actor] = self.scheduler.assignment_for_execution(assignment, now=self.clock())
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
            record = self.gateway.finish(
                cycle_id, dispatch_guard=lambda: self._dispatch_ready(tasks, assignments),
            )
        except Exception as error:
            record = self.gateway.abort(cycle_id, reason=f"component_orchestration_error:{type(error).__name__}")
            orchestration_error = type(error).__name__ + ": " + str(error)
        else:
            orchestration_error = None

        policy_error = None
        if buffer_candidate_pending:
            try:
                self.buffer_policy.commit(bool(record["success"] and record["step_delta"] == 1))
            except Exception as error:
                self.takeover_required = True
                policy_error = type(error).__name__
        post_review = None
        if record["success"]:
            try:
                raw = record["execution_result"]["raw_preclip_observation"]
                post_review = self.monitor.check_observation(raw, parent["task_id"])
            except Exception as error:
                post_review = {"approved": False, "reason": "preclip_state_review_failed",
                               "error_type": type(error).__name__}
            if post_review["approved"] is not True:
                self.takeover_required = True
        assignments = self._collect_awarded_assignments(plan)
        feedback, c_error = self._safe_terminal_feedback(assignments, record)
        result = self._result(plan, awards, assignments, actions, feedback, record, cycle_id)
        result["C_discarded_assignments"] = discarded_assignments
        result["C_workers_reserved_for_other_components"] = filtered_workers
        result["D_post_step_review"] = post_review
        if orchestration_error is not None:
            result["orchestration_error"] = orchestration_error
        if policy_error is not None:
            result["policy_commit_error"] = policy_error
        if c_error is not None:
            result["C_feedback_error"] = c_error
        return result

    def acknowledge_after_reset(self, *, operator, reason):
        """Confirm a new native episode after a known blocked or rejected cycle."""
        if not self.takeover_required:
            raise RuntimeError("No joint-cycle takeover is pending")
        if not all(isinstance(text, str) and text.strip() for text in (operator, reason)):
            raise ValueError("Operator identity and reason are required")
        if self.scheduler.active_agent_tasks or self.executor._pending:
            raise RuntimeError("Unresolved assignments or execution requests require reconciliation")
        self.adapter.require_ready()
        episode_id = self.adapter.metadata["episode_id"]
        if episode_id == self._takeover_episode or self.adapter.step_count != 0:
            raise RuntimeError("An explicit fresh episode with zero steps is required")
        review = self.monitor.check_observation(self.executor.get_safety_observation())
        if review.get("approved") is not True:
            raise RuntimeError("The new episode did not pass D's initial-state review")
        self.buffer_policy.reset()
        if self.gateway.takeover_required:
            self.gateway.acknowledge_after_reset(operator=operator, reason=reason)
        previous_episode = self._takeover_episode
        self._takeover_episode = None
        self.takeover_required = False
        return {"event": "joint_takeover_confirmed", "operator": operator, "reason": reason,
                "previous_episode_id": previous_episode, "episode_id": episode_id,
                "state_version": self.adapter.state_version, "step_delta": 0}

    def _result(self, plan, awards, assignments, actions, feedback, record, cycle_id):
        c_locks_released = not bool(self.scheduler.active_agent_tasks)
        if not c_locks_released or record["takeover_required"]:
            self.takeover_required = True
        if self.takeover_required:
            self._takeover_episode = self.adapter.metadata["episode_id"]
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
                "success": bool(record["success"] and not self.takeover_required),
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
                "R03_runtime_enabled": bool(getattr(getattr(self.monitor, "process_rules", None), "enabled", False)),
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
