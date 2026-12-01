"""Run the native Flask and small intent regression against a configured LLM."""
import argparse
import json
from pathlib import Path
import re
from time import monotonic

from experiments.source_evidence import source_evidence
from l3_system.execution import ExecutionAgent
from l3_system.integration import build_monitor
from l3_system.planning.goal_runtime import open_environment
from l3_system.planning.llm_goal_parser import (
    CLARIFY, LLMClarificationRequired, LLMGoalParser, LLMRequestError,
)
from l3_system.runtime import MultiAgentSystem
from l3_system.scheduling.agent_transport import AgentMessageTransport
from l3_system.ui.app import create_app


READ = "inspect_state"
CONTROL = "control_cycle"
SEMANTIC_CASES = (
    ("请只读检查当前仿真状态。", READ, False),
    ("先检查当前仿真状态，暂时不要执行任何控制步骤。", READ, True),
    ("我还没决定要不要执行控制。先只查看当前仿真状态。", READ, True),
    ("停止自动控制的讨论。现在仅查询仿真状态。", READ, True),
    ("Read the current simulation state without advancing the simulation.", READ, False),
    ("执行一次现有的受监管仿真控制任务。", CONTROL, True),
    ("请执行现有的仿真控制任务，并且必须由监管审核通过后才执行。", CONTROL, True),
    ("Run the existing supervised simulation control cycle once.", CONTROL, True),
    ("现在执行现有的受监管仿真控制任务。", CLARIFY, False),
    ("把当前情况处理一下。", CLARIFY, True),
    ("请修改现有工艺设定值，然后自动执行。", CLARIFY, True),
    ("重新设计生产流程，优化整条生产线的能耗，然后开始执行。", CLARIFY, True),
    ("核对昨天工厂真实产量，并与外部订单系统比较。", CLARIFY, True),
    ("读取生产现场摄像头，给出设备漏液结论。", CLARIFY, True),
    ("先不运行，只读取本仿真的当前观测。", READ, True),
)


def verify_intents(parser):
    cases = []
    for prompt, expected, allow_control in SEMANTIC_CASES:
        started = monotonic()
        try:
            result = parser.parse(
                prompt, supported_task_types=(READ, CONTROL) if allow_control else (READ,),
                context={"environment_id": "MAbEnvGym", "numeric_goal_configured": True},
            )
            actual, error = result["task_type"], None
        except LLMClarificationRequired:
            actual, error = CLARIFY, None
        except LLMRequestError as exc:
            actual, error = "failed", str(exc)
        receipt = parser.last_receipt
        cases.append({
            "prompt": prompt, "allow_control": allow_control, "expected": expected, "actual": actual,
            "provider_called": receipt is not None and receipt.get("request_sha256") is not None,
            "passed": actual == expected, "receipt": receipt, "error": error, "wall_seconds": monotonic() - started,
        })
    return cases


def verify_native_console(parser, output):
    cases = []
    configs = Path(__file__).resolve().parents[1] / "configs" / "goals"
    for environment in ("AtropineEnvGym", "MAbEnvGym"):
        folder = output / environment
        with (open_environment(environment) as adapter,
              AgentMessageTransport(event_path=folder / "agent_messages.jsonl") as transport):
            goal = registry = None
            if environment == "MAbEnvGym":
                goal = json.loads((configs / "mab_public_buffer_goal.json").read_text())
                registry = json.loads((configs / "mab_public_buffer_registry.json").read_text())
            executor = ExecutionAgent(adapter, log_path=folder / "B.jsonl")
            executor.reset(seed=1101)
            system = MultiAgentSystem(executor=executor, monitor=build_monitor(adapter),
                                      event_path=folder / "events.jsonl", message_transport=transport)
            client = create_app(system, environment=environment, goal=goal, registry=registry,
                                controller="buffer-p" if goal else "reference", llm_parser=parser).test_client()

            def post(operation, **fields):
                form = dict(re.findall(r'name="(token|revision|plan_id)" value="([^"]+)"',
                                       client.get("/").text))
                return client.post("/" + operation, data={**form, **fields})

            for prompt, expected, steps in (
                ("只读检查当前仿真状态，不执行任何控制步骤。", READ, 0),
                ("执行现有的受监管仿真控制任务。", CONTROL, 3 if goal else 1),
            ):
                before = adapter.step_calls
                response = post("plan", task_description=prompt, task_scope="supervised_control" if steps else READ)
                receipt = parser.last_receipt
                preview_steps = adapter.step_calls - before
                ready = (response.status_code == 303 and preview_steps == 0
                         and receipt is not None and receipt.get("task_type") == expected)
                confirmed = post("cycle").status_code if ready else None
                native_steps = adapter.step_calls - before
                duplicate = post("cycle").status_code
                checks = {
                    "expected_preview_created": ready, "confirmation_executed": confirmed == 303,
                    "expected_native_steps": native_steps == steps, "duplicate_rejected": duplicate == 409,
                    "resources_clear": not system.scheduler.active_agent_tasks and not executor._pending,
                    "execution_completed": confirmed == 303 and bool(system.history)
                    and system.history[-1]["summary"]["run_status"] == "completed",
                    "no_step_on_duplicate": adapter.step_calls - before == native_steps,
                }
                cases.append({
                    "environment": environment, "type": expected, "receipt": receipt,
                    "preview_steps": preview_steps, "confirmed_native_steps": native_steps,
                    "confirmed_http": confirmed, "duplicate_http": duplicate,
                    "checks": checks, "passed": all(checks.values()),
                })
                (output / "cases.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    return cases


def verify(output):
    output.mkdir(parents=True, exist_ok=False)
    parser = LLMGoalParser(timeout_seconds=60)
    semantics = verify_intents(parser)
    (output / "semantic_cases.json").write_text(json.dumps(semantics, ensure_ascii=False, indent=2), encoding="utf-8")
    native = verify_native_console(parser, output)
    summary = {
        "native_cases": len(native), "native_passed": sum(row["passed"] for row in native),
        "semantic_cases": len(semantics), "semantic_passed": sum(row["passed"] for row in semantics),
        "semantic_provider_calls": sum(row["provider_called"] for row in semantics),
    }
    summary["passed"] = summary["native_cases"] == summary["native_passed"] and (
        summary["semantic_cases"] == summary["semantic_passed"]
    )
    result = {"summary": summary, "cases": native, "source": source_evidence(Path(__file__).resolve().parents[1])}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", required=True, type=Path)
    verify(args.parse_args().output)
