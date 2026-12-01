"""One local orchestration path for A planning, C scheduling, B execution and D review."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from l3_system.config import EXECUTOR_ID
from l3_system.decision_agent import DecisionAgent
from l3_system.agents.scheduling_agent import SchedulingAgent
from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.adapters.a_to_c_adapter import convert_subtasks_for_c
from l3_system.adapters.assignment_adapter import assert_winner, build_b_task
from l3_system.adapters.b_to_d_adapter import make_d_safety_checker
from l3_system.adapters.feedback_adapter import execution_result_to_feedback
from l3_system.execution import EnvironmentAdapter, ExecutionAgent
from l3_system.scheduling.worker_registry import Worker, WorkerRegistry
from l3_system.scheduling.message_bus import MessageBusError
from l3_system.scheduling.transport import TransportError, TransportTimeout

DEFAULT_CONTROL_GOAL = "执行一次仿真控制任务"
DEFAULT_INSPECT_GOAL = "检查当前仿真状态"

OWNER_BY_TASK = {
    "collect_observation": EXECUTOR_ID,
    "evaluate_goal": "DecisionAgent-01",
    "select_hold_policy": "DecisionAgent-01",
    "select_adjust_policy": "DecisionAgent-01",
    "verify_goal": "DecisionAgent-01",
    "evaluate_state": "DecisionAgent-01",
    "return_state_result": "DecisionAgent-01",
    "generate_action_intent": "DecisionAgent-01",
    "safety_review": "MonitoringAgent-01",
    "execute_approved_action": EXECUTOR_ID,
    "verify_result": "DecisionAgent-01",
}


ROLE_BY_AGENT = {
    EXECUTOR_ID: "B",
    "DecisionAgent-01": "A",
    "MonitoringAgent-01": "D",
}


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _observation_reference(values):
    data = json.dumps(_plain(values), separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {"encoding": "finite-json-array", "shape": list(np.shape(values)),
            "sha256": hashlib.sha256(data).hexdigest()}


def _lifecycle_message_data(payload):
    """Keep full observations in the B request and result, outside the bus frame."""
    message = dict(payload)
    if "observation" in message:
        message["observation_ref"] = _observation_reference(message.pop("observation"))
    if "request" in message:
        request = message["request"]
        message["observation_ref"] = _observation_reference(request["observation"])
        message["request"] = {
            key: request[key] for key in (
                "schema_version", "request_id", "task_id", "subtask_id", "episode_id", "state_version", "action",
            )
        }
    return message


def configured_bids(task):
    """Compatibility helper for legacy bid fixtures; not the default runtime source."""
    return [{"task_id": task["task_id"], "subtask_id": task["subtask_id"],
             "agent_id": OWNER_BY_TASK[task["task_type"]],
             "estimated_cost": 1.0, "capability_match": 1.0, "load": 0.0}]


def build_installed_role_registry(environment, *, now=None, heartbeat_timeout=30.0):
    """Build bids only from installed logical role owners for this environment.

    This is a software-role registry, not a claim about physical equipment or
    hardware telemetry. Callers may inject a live registry with measured load,
    availability and heartbeat data.
    """
    if not isinstance(environment, str) or not environment.strip():
        raise ValueError("environment must be a nonempty environment identifier")
    if now is None:
        now = time.monotonic()
    registry = WorkerRegistry(heartbeat_timeout=heartbeat_timeout)
    capabilities = {}
    for task_type, worker_id in OWNER_BY_TASK.items():
        capabilities.setdefault(worker_id, set()).add(task_type)
    for worker_id, task_types in sorted(capabilities.items()):
        registry.register(Worker(
            worker_id=worker_id,
            capabilities=frozenset(task_types),
            environments=frozenset({environment}),
            cost_factor=1.0,
            heartbeat=float(now),
            load=0.0,
            available=True,
        ))
    return registry


def registry_bid_provider(registry, environment, *, clock=None):
    """Return current CNP bids from registry state; no synthetic backup bids."""
    if not isinstance(registry, WorkerRegistry):
        raise TypeError("registry must be a WorkerRegistry")
    if not isinstance(environment, str) or not environment.strip():
        raise ValueError("environment must be a nonempty environment identifier")

    def provide(task):
        current_time = time.monotonic() if clock is None else clock()
        return registry.bids(
            task, now=float(current_time), environment=environment,
            base_cost=1.0, occupied=set(),
        )
    return provide


class NoAvailableWorker(RuntimeError):
    """C did not award a worker to the ready subtask."""


class DependencyBlocked(RuntimeError):
    """The scheduler did not release the subtask's prerequisites."""


def _default_action_generator(observation, action_space, attempt=0):
    from l3_system.execution.local_policy import space_midpoint
    return space_midpoint(observation, action_space)


def run_control_cycle(*, goal, executor, monitor, executor_id=EXECUTOR_ID,
                      scheduler=None, decision=None, action_generator=None, event_path=None,
                      goal_cycle=None, bid_provider=None, worker_registry=None,
                      message_transport=None, llm_parser=None, stop_requested=None,
                      llm_read_only=False):
    """Run one HTN chain. Every awarded stage returns terminal feedback to C.

    B owns pending ActionRequests and invalidates them on use/reset. D reviews
    the same candidate before dispatch and immediately before B advances SMPL.
    Failures stop dependent work; no automatic repetition of a physical step.
    """
    if getattr(monitor, "demo_mode", True) is not False:
        raise RuntimeError("Formal run requires D initialized with the live action_space")
    if executor_id != EXECUTOR_ID:
        raise ValueError(f"Configured executor identity must be {EXECUTOR_ID!r}")
    from l3_system.planning.goal_runtime import GoalDeadlineExceeded, GoalInterrupted

    decision = decision if decision is not None else DecisionAgent()
    metadata = getattr(executor.adapter, "metadata", {})
    llm_receipt = None
    if goal_cycle is not None:
        parent = goal_cycle.parent_task()
    elif llm_parser is not None:
        if not isinstance(goal, str):
            raise ValueError("LLM intent parsing requires a natural-language string")
        llm_task, llm_receipt = decision.create_task_from_natural_language(
            goal, llm_parser,
            context={"environment_id": metadata.get("environment_id")},
            allowed_task_types=("inspect_state",) if llm_read_only else None,
        )
        parent = decision.task_to_dict(llm_task)
    else:
        parent = decision.task_to_dict(decision.create_task(goal))
    # Do not report a production goal as satisfied when its predicates have no
    # implementation. The finite MVP only verifies its documented task chain.
    if goal_cycle is None and (parent['preconditions']
            or parent['completion_criteria'] != ['all_subtasks_completed']
            or set(parent['constraints']) - {'environment'}
            or parent['constraints'].get('environment', 'AtropineEnv') != 'AtropineEnv'):
        raise NotImplementedError('Unsupported goal predicates or process constraints')
    tasks = convert_subtasks_for_c(parent)
    scheduler = scheduler if scheduler is not None else SchedulingAgent()
    scheduler.register_tasks(tasks)
    if bid_provider is not None and worker_registry is not None:
        raise ValueError("Supply bid_provider or worker_registry, not both")
    registry = worker_registry or build_installed_role_registry(
        metadata.get("environment_id", "AtropineEnvGym")
    )
    effective_bid_provider = (
        bid_provider if bid_provider is not None
        else registry_bid_provider(registry, metadata.get("environment_id", "AtropineEnvGym"))
    )
    checker = make_d_safety_checker(monitor)
    is_mab = metadata.get("environment_id") == "MAbEnvGym"
    if action_generator is not None:
        generator, controller_note = action_generator, "Caller-supplied simulation policy."
    elif is_mab:
        # B03's verification script uses this source reference for its steady-run case.
        reference_action = executor.adapter._env.steady_actions.copy()
        generator = lambda *_: reference_action.copy()
        controller_note = "B03 mAb steady reference action."
    else:
        generator, controller_note = _default_action_generator, "Atropine space midpoint interface baseline."
    events, stages = [], []
    event_file = Path(event_path) if event_path else None
    if event_file:
        event_file.parent.mkdir(parents=True, exist_ok=True)
    def emit(event, **payload):
        record = {"timestamp": datetime.now(timezone.utc).isoformat(),
                  "event": event, "task_id": parent["task_id"], **_plain(payload)}
        events.append(record)
        if event_file:
            with event_file.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    correlation_id = uuid4().hex
    transport_trace_start = len(message_transport.trace) if message_transport is not None else 0
    if message_transport is not None:
        message_transport.assert_ready()

    def route(sender, recipient, kind, task_ref, data):
        if message_transport is None:
            return None
        data = _lifecycle_message_data(data)
        if kind == "stage_result":
            data["result"] = _lifecycle_message_data(data["result"])
        task_ref = task_ref or {}
        result = message_transport.exchange(
            sender,
            recipient,
            {
                "schema_version": "L3-AgentMessage/1.0",
                "environment_id": metadata.get("environment_id", "unknown"),
                "stage": kind,
                "data": _plain(data),
            },
            kind=kind,
            task_id=parent["task_id"],
            subtask_id=task_ref.get("subtask_id"),
            attempt=int(task_ref.get("attempt", 1)),
            episode_id=metadata.get("episode_id"),
            state_version=int(getattr(executor.adapter, "state_version", 0)),
            correlation_id=correlation_id,
            execution_intent=False,
        )
        emit(
            "agent_message_routed",
            sender=sender,
            recipient=recipient,
            kind=kind,
            message_id=result["message"]["message_id"],
            correlation_id=correlation_id,
            ack_status=result["ack"]["status"],
        )
        return result

    if llm_receipt is not None:
        emit("llm_intent_structured", task_source=parent.get("source"),
             reasoning_receipt=llm_receipt)
    before = executor.adapter.step_calls
    observation = goal_cycle.observation if goal_cycle is not None else None
    request = review = execution = None
    failure = None
    execution_subtask = next((s for s in parent["subtasks"]
                              if s["name"] == "execute_approved_action"), None)
    for task, subtask in zip(tasks, parent["subtasks"]):
        sid, name = subtask["subtask_id"], subtask["name"]
        started = time.perf_counter()
        status, reason, payload = "completed", None, {}
        dispatch_started = False
        collecting_bids = False
        assignment = None
        owner_role = None
        try:
            if sid not in {t["subtask_id"] for t in scheduler.ready_tasks()}:
                raise DependencyBlocked("HTN dependency not completed")
            route("A", "C", "task_announcement", task, {
                "task": task, "parent_task_id": parent["task_id"], "goal": str(goal)
            })
            collecting_bids = True
            # Preserve the legacy fixture seam used by older fault tests,
            # while the actual default bid values are sourced from WorkerRegistry.
            if bid_provider is None and worker_registry is None and not configured_bids(task):
                bids = []
            else:
                bids = effective_bid_provider(task)
            collecting_bids = False
            awarded = scheduler.schedule(task, bids)
            if awarded["assignment_status"] == "unassigned":
                raise NoAvailableWorker("No eligible bid for the subtask")
            assignment = scheduler.assignment_for_execution(awarded)
            assert_winner(assignment, OWNER_BY_TASK[name])
            if assignment["task_id"] != parent["task_id"] or assignment["subtask_id"] != sid:
                raise ValueError("Assignment identity mismatch")
            if stop_requested is not None and stop_requested():
                raise GoalInterrupted("operator_requested_pause")
            if goal_cycle is not None:
                if name == "execute_approved_action":
                    goal_cycle.facts["resource_available"] = True
                goal_cycle.require_ready(name)
            emit("assignment_awarded", subtask_id=sid, task_type=name,
                 bids=bids, assignment=assignment, ranked_bids=awarded.get("ranked_bids", []))
            owner_role = ROLE_BY_AGENT.get(assignment["winner_id"])
            if owner_role is None:
                raise ValueError("Awarded agent has no A/B/C/D role mapping")
            route("C", "A", "assignment_awarded", task, {
                "assignment": assignment, "ranked_bids": awarded.get("ranked_bids", [])
            })
            route("C", owner_role, "task_dispatch", task, {
                "assignment": assignment, "task_type": name
            })
            if name == "collect_observation":
                count = executor.adapter.step_calls
                observation = executor.get_observation()
                arr = np.asarray(observation, dtype=float)
                if arr.shape != executor.adapter.observation_space.shape or not np.isfinite(arr).all():
                    raise ValueError("Invalid observation")
                if executor.adapter.step_calls != count:
                    raise RuntimeError("Observation read advanced the environment")
                payload = {"observation": observation}
            elif name in {"evaluate_goal", "evaluate_state"}:
                if observation is None:
                    raise ValueError("Missing current observation")
                payload = ({"evaluation": goal_cycle.plan.evaluation,
                            "numeric_process_target": goal_cycle.target_range}
                           if goal_cycle is not None else
                           {"evaluation": "finite_current_observation", "numeric_process_target": None})
            elif name in {"select_hold_policy", "select_adjust_policy"}:
                payload = {"policy": goal_cycle.plan.method}
            elif name == "verify_goal":
                payload = {"evaluation": goal_cycle.plan.evaluation}
            elif name == "return_state_result":
                payload = {"observation": observation}
            elif name == "generate_action_intent":
                action = generator(observation, executor.adapter.action_space, 0)
                request = executor.prepare_action(parent, action=action, subtask=execution_subtask)
                if goal_cycle is not None:
                    goal_cycle.check_action(request["action"])
                if executor.adapter.step_calls != before:
                    raise RuntimeError("Preparing an action advanced the environment")
                payload = {"request": request}
                route("B", "D", "action_candidate", execution_subtask, {"request": request})
            elif name == "safety_review":
                review = checker(copy.deepcopy(request), copy.deepcopy(observation))
                payload = {"safety_decision": review}
                route("D", "B", "safety_decision", execution_subtask or subtask, {
                    "request_id": request.get("request_id") if request else None,
                    "review_stage": "preflight",
                    "decision": review,
                })
                if review["decision"] != "pass":
                    status, reason = "failed", "safety_rejected"
                    execution = executor.reject_action_request(request, review)
            elif name == "execute_approved_action":
                assert_winner(assignment, executor_id)
                build_b_task(assignment, parent, subtask)
                if review is None or review["decision"] != "pass":
                    raise RuntimeError("No approved preflight review")
                # Fresh synchronous review is bound to the original pending request.
                final_review = checker(copy.deepcopy(request), executor.get_observation())
                review = final_review
                route("D", "B", "safety_decision", subtask, {
                    "request_id": request.get("request_id"),
                    "review_stage": "pre_dispatch",
                    "decision": final_review,
                })
                if stop_requested is not None and stop_requested():
                    raise GoalInterrupted("operator_requested_pause")
                if goal_cycle is not None:
                    goal_cycle.require_dispatch()
                dispatch_started = final_review["decision"] == "pass"
                execution = executor.execute_action(request, final_review)
                if (execution.get("task_id") != parent["task_id"] or execution.get("subtask_id") != sid
                        or execution.get("request_id") != request["request_id"]):
                    raise ValueError("B feedback identity mismatch")
                feedback = execution_result_to_feedback(execution)
                if feedback is None or feedback["execution_status"] not in {"completed", "failed"}:
                    raise ValueError("Synchronous B execution must return terminal feedback")
                status, reason = feedback["execution_status"], feedback.get("failure_reason")
                if execution.get("execution_status") == "rejected":
                    reason = "safety_rejected"
                payload = {"execution_result": execution}
                route("B", "C", "execution_feedback", subtask, {
                    "request_id": execution.get("request_id"),
                    "execution_status": execution.get("execution_status"),
                    "success": execution.get("success"),
                    "executed": execution.get("executed"),
                    "state_version": execution.get("state_version"),
                    "step_count": executor.adapter.step_count,
                    "failure_reason": reason,
                })
            elif name == "verify_result":
                if not (execution and execution.get("request_id") == request["request_id"]
                        and execution.get("state_version") == executor.adapter.state_version
                        and execution.get("success") is True
                        and execution.get("executed") is True
                        and executor.adapter.step_calls - before == 1):
                    raise RuntimeError("Expected exactly one successful environment step")
                observed = executor.get_observation()
                # mAb returns clipped observations: audit the underlying evidence too.
                truth = execution.get("raw_preclip_observation", observed)
                if (metadata.get("observation_return") == "source_clipped_to_model_Box_not_a_safety_limit"
                        and "raw_preclip_observation" not in execution):
                    raise RuntimeError("mAb execution lacks pre-clip observation evidence")
                state_review = monitor.check_observation(truth, parent["task_id"])
                if state_review["approved"] is not True:
                    status, reason = "failed", "invalid_post_execution_observation"
                elif not np.array_equal(execution.get("observation"), observed):
                    status, reason = "failed", "execution_result_unknown"
                payload = {"verified": status == "completed", "step_delta": 1,
                           "state_review": state_review}
            else:
                raise ValueError(f"Unsupported HTN stage: {name}")
            if name != "execute_approved_action":
                route(owner_role, "C", "stage_result", subtask, {
                    "task_type": name, "execution_status": status, "result": payload
                })
            if goal_cycle is not None and status == "completed":
                goal_cycle.complete(name)
        except Exception as exc:
            status = "failed"
            if dispatch_started:
                reason = "execution_result_unknown"
            elif isinstance(exc, GoalInterrupted):
                reason = "operator_requested_pause"
            elif isinstance(exc, GoalDeadlineExceeded):
                reason = "goal_deadline_exceeded"
            elif collecting_bids and isinstance(exc, TimeoutError):
                reason = "message_timeout"
            elif isinstance(exc, NoAvailableWorker) or (collecting_bids and isinstance(exc, ConnectionError)):
                reason = "no_resource"
            elif isinstance(exc, DependencyBlocked):
                reason = "dependency_blocked"
            elif isinstance(exc, (MessageBusError, TransportError, TransportTimeout)):
                reason = "message_timeout"
            else:
                reason = "safety_review_error" if name == "safety_review" else "module_error"
            payload = {"exception_type": type(exc).__name__, "exception": str(exc)}
            emit("module_error", subtask_id=sid, task_type=name, **payload)
        feedback = {"task_id": parent["task_id"], "subtask_id": sid,
                    "execution_status": status, "failure_reason": reason,
                    "exclude_failed_agent": False}
        try:
            scheduler.update_feedback(feedback)
            if scheduler.get_active_assignment(parent["task_id"], sid) is not None:
                raise RuntimeError("Terminal feedback did not release C's lock")
            route("C", "A", "subtask_feedback", subtask, {
                "feedback": feedback,
                "assignment_id": assignment.get("assignment_id") if assignment else None,
                "task_type": name,
            })
        except Exception:
            if request is not None:
                executor.cancel_action_request(request["request_id"], "feedback_release_unconfirmed")
            raise
        stages.append({"subtask_id": sid, "task_type": name, "execution_status": status,
                       "duration_seconds": time.perf_counter() - started, **_plain(payload)})
        emit("subtask_completed" if status == "completed" else "subtask_failed",
             subtask_id=sid, task_type=name, feedback=feedback)
        if status != "completed":
            failure = reason
            break
    if failure and request is not None:
        executor.cancel_action_request(request["request_id"], failure)
    for subtask in parent["subtasks"]:
        subtask["status"] = scheduler.get_task_status(parent["task_id"], subtask["subtask_id"])
        if failure and subtask["status"] == "pending":
            subtask["status"] = "blocked"
            scheduler.tasks[subtask["subtask_id"]]["status"] = "blocked"
    parent["status"] = "failed" if failure else "completed"
    summary = {
        "run_status": "incomplete_or_failed" if failure else "completed",
        "failure_reason": failure, "task_id": parent["task_id"], "task_type": parent["task_type"],
        "subtask_count": len(tasks),
        "completed_subtasks": sum(s["status"] == "completed" for s in parent["subtasks"]),
        "subtask_statuses": {s["subtask_id"]: s["status"] for s in parent["subtasks"]},
        "step_calls": executor.adapter.step_calls, "step_delta": executor.adapter.step_calls - before,
        "step_count": executor.adapter.step_count, "executor_id": executor_id,
        "d_demo_mode": monitor.demo_mode, "bids_are_live": False,
        "transport_backend": getattr(message_transport, "backend", None),
        "transport_message_count": (
            len(message_transport.trace) - transport_trace_start
            if message_transport is not None else 0
        ),
        "transport_trace": (
            _plain(message_transport.trace[transport_trace_start:])
            if message_transport is not None else []
        ),
        "bids_source": "caller" if bid_provider is not None else "WorkerRegistry",
        "bids_note": (
            "Caller-supplied bids; execution remains limited to installed role owners."
            if bid_provider is not None else
            "Registry-backed logical role bids; heartbeat/load/availability are software state, not hardware telemetry."
        ),
        "all_C_locks_released": not scheduler.active_agent_tasks,
        "controller_note": controller_note,
        "r03_enabled": getattr(getattr(monitor, "process_rules", None), "enabled", False),
        "safety_decision": _plain(review) if failure == "safety_rejected" else None,
    }
    if goal_cycle is not None:
        summary.update(goal_id=goal_cycle.plan.goal_id, htn_method=goal_cycle.plan.method,
                       parent_plan_id=goal_cycle.plan.parent_plan_id)
    emit("A_task_feedback", task=parent, summary=summary)
    return {"summary": summary, "parent_task": _plain(parent), "c_tasks": _plain(tasks),
            "stage_results": stages, "events": events,
            "assignments": [scheduler.get_assignment_history(parent["task_id"], t["subtask_id"]) for t in tasks],
            "d_logs": monitor.get_logs() if hasattr(monitor, "get_logs") else []}


def execute_awarded_subtask(*, parent_task, c_task, assignment, scheduler,
                            executor, monitor, executor_id=EXECUTOR_ID,
                            action=None, action_policy=None):
    """Backward-compatible one-subtask adapter retained for prior A tests/tools."""
    assert_winner(assignment, executor_id)
    matches = [item for item in parent_task.get("subtasks", [])
               if item.get("subtask_id") == assignment.get("subtask_id")]
    if len(matches) != 1 or assignment.get("task_id") != parent_task.get("task_id"):
        raise ValueError("Assignment does not identify exactly one original A HTN subtask")
    subtask = matches[0]
    name = subtask.get("name")
    if name == "collect_observation":
        observation = executor.get_observation()
        result = {"task_id": parent_task["task_id"],
                  "subtask_id": subtask["subtask_id"],
                  "execution_status": "completed", "success": True,
                  "executed": False, "observation": _plain(observation),
                  "failure_reason": None}
    elif name == "execute_approved_action":
        checker = make_d_safety_checker(monitor)
        result = executor.execute_assignment(parent_task, checker, action=action,
                                             action_policy=action_policy, subtask=subtask)
    else:
        raise NotImplementedError(f"No compatibility handler for {name!r}")
    from l3_system.adapters.feedback_adapter import update_scheduler_from_result
    feedback_result = update_scheduler_from_result(scheduler, result)
    return {"execution_result": result, "scheduler_feedback": feedback_result}

def run_live(*, goal=None, source_dir=None, seed=1101,
             max_steps=60, output_dir=None, cycles=1, scenario="normal",
             environment="AtropineEnvGym", goal_spec=None, goal_registry=None, timeout_seconds=None,
             bid_provider=None, worker_registry=None, controller="reference", process_rules=None,
             allow_experimental_rules=False, llm_intent=False,
             transport_backend=None):
    if type(cycles) is not int or cycles < 1:
        raise ValueError("cycles must be a positive integer")
    if transport_backend not in {None, "local", "zmq"}:
        raise ValueError("transport_backend must be None, 'local' or 'zmq'")
    if scenario not in {"normal", "reject", "inspect"}:
        raise ValueError("Unknown scenario")
    if type(llm_intent) is not bool:
        raise ValueError("llm_intent must be boolean")
    if llm_intent and (scenario == "reject" or cycles != 1):
        raise ValueError("LLM intent requires one explicitly requested inspection or control run")
    if llm_intent and scenario == "normal" and goal is None:
        raise ValueError("LLM-assisted control requires an explicit --goal")
    if llm_intent and scenario == "normal" and environment == "MAbEnvGym" and goal_spec is None:
        raise ValueError("LLM-assisted mAb control requires an explicit GoalSpec and registry")
    if (goal_spec is None) != (goal_registry is None):
        raise ValueError("goal_spec and goal_registry must be supplied together")
    if goal_spec is not None and (scenario != "normal" or cycles != 1):
        raise ValueError("A numeric goal manages its own cycles and requires the normal scenario")
    if controller not in {"reference", "buffer-p"} or (controller != "reference" and goal_spec is None):
        raise ValueError("buffer-p requires an explicit numeric goal and registry")
    if scenario == "inspect" and (not llm_intent or goal is None):
        goal = DEFAULT_INSPECT_GOAL
    elif goal is None:
        goal = DEFAULT_CONTROL_GOAL
    from l3_system.integration import build_monitor, build_goal_policy
    from l3_system.planning.goal_runtime import open_environment
    out = Path(output_dir) if output_dir else Path("outputs") / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    monitor = None
    llm_parser = None
    message_transport = None
    try:
        if llm_intent:
            from l3_system.planning.llm_goal_parser import LLMGoalParser
            llm_parser = LLMGoalParser()
        with open_environment(environment, source_dir=source_dir, max_steps=max_steps,
                              atropine_factory=EnvironmentAdapter) as adapter:
            monitor = build_monitor(adapter, rules_path=process_rules,
                                    allow_experimental=allow_experimental_rules)
            executor = ExecutionAgent(adapter, log_path=out / "B_events.jsonl")
            executor.reset(seed=seed)
            if transport_backend is not None:
                from l3_system.scheduling.agent_transport import AgentMessageTransport
                message_transport = AgentMessageTransport(
                    backend=transport_backend,
                    event_path=out / "agent_messages.jsonl",
                )
            from l3_system.runtime import MultiAgentSystem
            system = MultiAgentSystem(
                executor=executor, monitor=monitor,
                event_path=out / "events.jsonl", bid_provider=bid_provider,
                worker_registry=worker_registry, message_transport=message_transport,
            )
            results = []
            if goal_spec is not None:
                from l3_system.planning.goal_runtime import run_numeric_goal
                policy = build_goal_policy(adapter, goal_spec, goal_registry, controller)
                if llm_parser is not None:
                    task, receipt = system.decision.create_task_from_natural_language(
                        goal, llm_parser,
                        context={"environment_id": environment, "numeric_goal_configured": True},
                        allowed_task_types=("control_cycle",),
                    )
                    system._transition(system.state, "llm_intent_structured", task_id=task.task_id,
                                       goal_id=goal_spec["goal_id"], reasoning_receipt=receipt)
                result = run_numeric_goal(system, goal_spec, goal_registry,
                                          environment=environment, timeout_seconds=timeout_seconds,
                                          policy=policy)
                if llm_parser is not None:
                    result["summary"].update(llm_task_id=task.task_id, llm_request_id=receipt["request_id"])
                result["summary"].update(seed=seed, adapter_max_steps=max_steps,
                                         total_step_calls=adapter.step_calls, controller=controller)
                (out / "result.json").write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
                monitor.export_logs(out / "D_reviews.jsonl")
                return result
            for cycle in range(cycles):
                if adapter.done:
                    break
                result = system.run_cycle(
                    goal=goal,
                    action_generator=(lambda obs, space, attempt: space.high.astype(float) + 1) if scenario == "reject" else None,
                    llm_parser=llm_parser, llm_read_only=llm_parser is not None and scenario == "inspect")
                results.append(result)
                if result["summary"]["run_status"] != "completed":
                    break
            summary = dict(results[-1]["summary"])
            if llm_parser is not None:
                summary.update(llm_task_id=summary["task_id"], llm_request_id=llm_parser.last_receipt["request_id"])
            summary.update({"environment": f"SMPL.{environment}", "seed": seed,
                            "scenario": scenario, "requested_cycles": cycles,
                            "finished_cycles": len(results), "total_step_calls": adapter.step_calls,
                            "observation_space_shape": list(adapter.observation_space.shape),
                            "action_space_shape": list(adapter.action_space.shape),
                            "action_low": adapter.action_space.low.tolist(),
                            "action_high": adapter.action_space.high.tolist()})
            if summary["run_status"] == "completed" and len(results) < cycles:
                summary["run_status"] = "incomplete_or_failed"
                summary["failure_reason"] = "episode_ended_before_requested_cycles"
            result = {"summary": summary, "cycles": results}
            (out / "result.json").write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2), encoding="utf-8")
            monitor.export_logs(out / "D_reviews.jsonl")
            return result
    except Exception as exc:
        if monitor is not None:
            monitor.export_logs(out / "D_reviews.jsonl")
        failure = {"run_status": "blocked_or_failed", "exception_type": type(exc).__name__, "exception": str(exc)}
        if llm_parser is not None and llm_parser.last_receipt is not None:
            failure["reasoning_receipt"] = llm_parser.last_receipt
        (out / "run_error.json").write_text(json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8")
        raise
    finally:
        if message_transport is not None:
            message_transport.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="四智能体 HTN → CNP → 安全监管 → SMPL 执行闭环")
    parser.add_argument("--transport", choices=["local", "zmq"], default="local",
                        help="Route A/B/C/D lifecycle messages through the local or ZeroMQ message bus")
    parser.add_argument("--scenario", choices=["normal", "reject", "inspect"], default="normal")
    parser.add_argument("--goal",
                        help="Natural-language task; use --llm-intent for configured LLM parsing")
    parser.add_argument("--llm-intent", action="store_true",
                        help="Use the configured LLM to structure intent into an existing DecisionAgent template")
    parser.add_argument("--source-dir", help="External SMPL source tree (defaults to vendor/smpl)")
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--output-dir", "--output", dest="output_dir")
    parser.add_argument("--offline-preview", action="store_true")
    parser.add_argument("--environment", choices=["AtropineEnvGym", "MAbEnvGym"], default="AtropineEnvGym")
    parser.add_argument("--goal-spec", type=Path)
    parser.add_argument("--goal-registry", type=Path)
    parser.add_argument("--goal-timeout", type=float, help="Wall-clock seconds for an explicitly configured numeric goal")
    parser.add_argument("--controller", choices=["reference", "buffer-p"], default="reference")
    parser.add_argument("--process-rules", type=Path, help="Explicit environment-bound R-03 simulation rules")
    parser.add_argument("--allow-experimental-rules", action="store_true")
    args = parser.parse_args(argv)
    if args.offline_preview:
        if args.llm_intent:
            parser.error("--llm-intent requires a live API call; it is not available in offline preview")
        goal = DEFAULT_INSPECT_GOAL if args.scenario == "inspect" else (args.goal if args.goal is not None else DEFAULT_CONTROL_GOAL)
        print(json.dumps(DecisionAgent.task_to_dict(DecisionAgent().create_task(goal)), ensure_ascii=False, indent=2))
        return
    result = run_live(goal=args.goal, source_dir=args.source_dir, seed=args.seed, max_steps=args.max_steps,
                      output_dir=args.output_dir, cycles=args.cycles, scenario=args.scenario,
                      environment=args.environment,
                      goal_spec=json.loads(args.goal_spec.read_text(encoding="utf-8")) if args.goal_spec else None,
                      goal_registry=json.loads(args.goal_registry.read_text(encoding="utf-8")) if args.goal_registry else None,
                      timeout_seconds=args.goal_timeout, controller=args.controller,
                      process_rules=args.process_rules,
                      allow_experimental_rules=args.allow_experimental_rules,
                      llm_intent=args.llm_intent, transport_backend=args.transport)
    summary = result["summary"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.goal_spec:
        if summary["status"] != "succeeded":
            raise SystemExit(1)
        return
    expected_reject = (args.scenario == "reject" and summary["failure_reason"] == "safety_rejected"
                       and summary["total_step_calls"] == 0)
    completed = (summary["run_status"] == "completed" and summary["finished_cycles"] == args.cycles)
    if not summary["all_C_locks_released"] or not (expected_reject or completed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
