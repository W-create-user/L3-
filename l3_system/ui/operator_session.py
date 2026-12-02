"""A's local operator workflow around the existing simulation runtime."""
from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4

from l3_system.planning.goal_runtime import run_numeric_goal
from l3_system.planning.goals import validate_goal_spec, validate_registry
from l3_system.planning.llm_goal_parser import LLMClarificationRequired, LLMRequestError


class OperatorSession:
    def __init__(self, system, environment, goal=None, registry=None, *, separate_confirmation=False,
                 controller='reference', llm_parser=None):
        if (goal is None) != (registry is None):
            raise ValueError("Supply both a GoalSpec and its registry")
        self.system = system
        self.separate_confirmation = separate_confirmation
        self.environment = environment
        self.registry = validate_registry(registry) if registry is not None else None
        self.goal = validate_goal_spec(goal, self.registry) if goal is not None else None
        self.controller = controller
        self.llm_parser = llm_parser
        self.proposal = None
        from l3_system.integration import build_goal_policy
        build_goal_policy(system.executor.adapter, self.goal, self.registry, controller)
        if self.goal is not None and self.goal["environment_id"] != environment:
            raise ValueError("GoalSpec does not belong to this environment")
        self.acknowledged = None
        self.last_goal_result = None
        self.episode_history_start = 0
        self.updated_at = datetime.now(timezone.utc).isoformat()

    @property
    def adapter(self):
        return self.system.executor.adapter

    def context(self):
        last = self.system.transitions[-1] if self.system.transitions else {}
        task_id = last.get("task_id")
        if task_id is None and self.system.history:
            task_id = self.system.history[-1]["summary"]["task_id"]
        return {"task_id": task_id, "state_version": self.adapter.state_version}

    def record(self, reason, operator, note, **extra):
        self.system._transition(self.system.state, reason, operator=operator, note=note,
                                **self.context(), **extra)

    @staticmethod
    def require_operator(operator, reason):
        if any(not isinstance(value, str) or not value.strip() for value in (operator, reason)):
            raise ValueError("Operator and reason are required")

    def pause(self, operator, reason):
        self.require_operator(operator, reason)
        if self.system.state != "autonomous":
            raise RuntimeError("Session is already restricted")
        self.acknowledged = None
        self.system._transition("takeover_requested", "operator_requested_pause",
                                operator=operator, note=reason, **self.context())

    def require_takeover(self):
        if self.system.state != "takeover_requested":
            raise RuntimeError("Takeover has not been requested")

    def confirmation_key(self):
        return (len(self.system.transitions), self.adapter.state_version)

    def confirm(self, operator, reason):
        self.require_operator(operator, reason)
        self.require_takeover()
        self.record("operator_confirmed_takeover", operator, reason)
        self.acknowledged = self.confirmation_key()

    def revise_goal(self, operator, reason, *, lower, upper):
        self.require_operator(operator, reason)
        self.require_takeover()
        if self.goal is None:
            raise RuntimeError("Start the console with a GoalSpec to revise its target")
        candidate = deepcopy(self.goal)
        candidate["goal_id"] = str(uuid4())
        candidate["target_range"] = {"lower": float(lower), "upper": float(upper)}
        candidate = validate_goal_spec(candidate, self.registry)
        from l3_system.integration import build_goal_policy
        build_goal_policy(self.adapter, candidate, self.registry, self.controller)
        self.record("operator_revised_goal", operator, reason,
                    previous_goal_id=self.goal["goal_id"], revised_goal=candidate)
        self.goal = candidate
        self.last_goal_result = None
        self.acknowledged = None

    def resume(self, operator, reason, *, reset=False):
        self.require_operator(operator, reason)
        self.require_takeover()
        if self.separate_confirmation and self.acknowledged != self.confirmation_key():
            raise RuntimeError("Confirm takeover against the current simulation state")
        if self.goal is not None and self.adapter.step_count != 0 and not reset:
            raise RuntimeError("A numeric goal requires a fresh episode")
        if self.system.history and not reset:
            failure = self.system.history[-1]["summary"].get("failure_classification", {})
            if failure.get("failure_type") == "execution_result_unknown":
                raise RuntimeError("An uncertain execution requires reconciliation or a reviewed new episode")
        context = self.context()
        self.system.resume(operator=operator, reason=reason, reset=reset)
        self.acknowledged = None
        # Record the web operation separately with its original task association.
        self.system._transition(self.system.state, "operator_resumed_console",
                                operator=operator, note=reason, **context,
                                resumed_state_version=self.adapter.state_version)
        if reset:
            self.episode_history_start = len(self.system.history)
            self.last_goal_result = None
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def begin_plan(self, scope):
        if self.llm_parser is None or self.system.state != "autonomous":
            raise RuntimeError("LLM planning is unavailable in this session state")
        self.proposal = None
        if scope not in ("inspect_state", "supervised_control"):
            raise ValueError("请选择有效的任务权限")
        control_configured = self.environment != "MAbEnvGym" or self.goal is not None
        allow_control = scope == "supervised_control" and control_configured
        return {
            "binding": self.confirmation_key(), "scope": scope,
            "context": {"environment_id": self.environment, "numeric_goal_configured": self.goal is not None},
            "allowed": ("inspect_state", "control_cycle") if allow_control else ("inspect_state",),
        }

    def resolve_plan(self, description, planning):
        # Provider I/O does not access simulator state.
        try:
            task, receipt = self.system.decision.create_task_from_natural_language(
                description, self.llm_parser, context=planning["context"], allowed_task_types=planning["allowed"],
            )
        except (LLMRequestError, ValueError) as exc:
            return None, getattr(self.llm_parser, "last_receipt", None), exc
        return task, receipt, None

    def finish_plan(self, planning, task, receipt, error):
        scope = planning["scope"]
        if self.system.state != "autonomous" or planning["binding"] != self.confirmation_key():
            acknowledged = self.acknowledged == self.confirmation_key()
            self.system._transition(
                self.system.state, "llm_plan_stale", operator_scope=scope,
                state_version=self.adapter.state_version, requested_state_version=planning["binding"][1],
                reasoning_receipt=receipt,
            )
            if acknowledged:
                self.acknowledged = self.confirmation_key()
            return "仿真会话在等待模型期间发生变化，请重新预览。"
        if error is None and task.task_type == "control_cycle" and self.goal is not None and self.adapter.step_count != 0:
            error = LLMRequestError("请先启用新仿真回合，再运行数值目标。")
        if error is not None:
            clarification = isinstance(error, LLMClarificationRequired)
            self.system._transition(
                self.system.state, "llm_plan_clarification" if clarification else "llm_plan_rejected",
                operator_scope=scope, state_version=self.adapter.state_version,
                error_type=type(error).__name__, reasoning_receipt=receipt,
            )
            return error.question if clarification else str(error)
        self.system._transition(self.system.state, "llm_plan_previewed",
                                task_id=task.task_id, task_type=task.task_type, operator_scope=scope,
                                state_version=self.adapter.state_version,
                                goal_id=self.goal["goal_id"] if self.goal is not None else None,
                                reasoning_receipt=receipt)
        self.proposal = {"task": task, "receipt": receipt, "binding": self.confirmation_key()}

    def require_current_plan(self, *, plan_id):
        if (self.proposal is None or self.proposal["binding"] != self.confirmation_key()
                or self.system.state != "autonomous"
                or plan_id != self.proposal["task"].task_id):
            raise RuntimeError("Confirm the current task preview before execution")

    def cycle(self, *, stop_requested=None, plan_id=None):
        task_type = None
        proposal = None
        if self.llm_parser is not None:
            self.require_current_plan(plan_id=plan_id)
            proposal, self.proposal = self.proposal, None
            task = proposal["task"]
            task_type = task.task_type
            self.system._transition(self.system.state, "llm_plan_confirmed",
                                    task_id=task.task_id, reasoning_receipt=proposal["receipt"])
        if self.goal is None or task_type == "inspect_state":
            kwargs = {"stop_requested": stop_requested}
            if task_type is not None:
                kwargs["goal"] = {"task_type": task.task_type, "description": task.description, "priority": task.priority}
            result = self.system.run_cycle(**kwargs)
        else:
            from l3_system.integration import build_goal_policy
            result = run_numeric_goal(self.system, self.goal, self.registry,
                                      environment=self.environment, timeout_seconds=60,
                                      stop_requested=stop_requested,
                                      policy=build_goal_policy(self.adapter, self.goal, self.registry, self.controller))
            result['summary']['controller'] = self.controller
            self.last_goal_result = result
        if proposal is not None:
            summary = result["summary"]
            request_id = proposal["receipt"]["request_id"]
            summary.update(llm_preview_task_id=task.task_id, llm_request_id=request_id)
            cycles = result.get("cycles", [])
            runtime_task_id = cycles[-1]["summary"]["task_id"] if cycles else summary.get("task_id")
            self.system._transition(
                self.system.state, "llm_plan_finished", preview_task_id=task.task_id,
                task_id=runtime_task_id, request_id=request_id,
                run_status=summary.get("run_status", summary.get("status")), state_version=self.adapter.state_version,
            )
        self.updated_at = datetime.now(timezone.utc).isoformat()
        return result
