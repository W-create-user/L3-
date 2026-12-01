import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution.execution_agent import ExecutionAgent
from l3_system.runtime import MultiAgentSystem
from l3_system.tests.test_live_orchestration_contracts import FakeAdapter


class FakeIntentParser:
    last_receipt = {
        "schema_version": "LLMPlanningReceipt/1.0",
        "provider": "offline-test-double",
        "model": "fixture",
        "request_id": "test-request",
        "request_sha256": "a" * 64,
        "response_sha256": "b" * 64,
        "status": "ready",
        "task_type": "inspect_state",
    }

    def parse(self, description, *, supported_task_types, context=None):
        if "inspect_state" not in supported_task_types:
            raise AssertionError("DecisionAgent did not provide its allowed templates")
        if not isinstance(context, dict):
            raise AssertionError("bounded planning context is required")
        return {
            "task_type": "inspect_state",
            "description": description,
            "priority": 3,
            "preconditions": [],
            "dependencies": [],
            "completion_criteria": ["all_subtasks_completed"],
            "constraints": {},
        }


class LLMOrchestrationTests(unittest.TestCase):
    def test_llm_intent_is_structured_logged_and_does_not_execute_control(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = FakeAdapter()
            monitor = MonitoringAgent(action_space=adapter.action_space)
            executor = ExecutionAgent(adapter, log_path=Path(directory) / "B.jsonl")
            executor.reset(seed=1101)
            system = MultiAgentSystem(executor=executor, monitor=monitor)
            result = system.run_cycle(
                goal="检查当前仿真状态",
                llm_parser=FakeIntentParser(),
            )
            self.assertEqual(result["summary"]["run_status"], "completed")
            self.assertEqual(result["parent_task"]["source"], "llm_structured")
            self.assertEqual(adapter.step_calls, 0)
            events = [event for event in result["events"] if event["event"] == "llm_intent_structured"]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["reasoning_receipt"]["request_id"], "test-request")

    def test_native_inspect_cannot_dispatch_model_control_task(self):
        from l3_system.main import run_live

        class WrongTask(FakeIntentParser):
            def parse(self, *args, **kwargs):
                task = super().parse(*args, **kwargs)
                return {**task, 'task_type': 'control_cycle'}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'inspect'
            with patch('l3_system.planning.llm_goal_parser.LLMGoalParser', return_value=WrongTask()):
                with self.assertRaisesRegex(ValueError, 'permitted'):
                    run_live(scenario='inspect', llm_intent=True, output_dir=path)
            self.assertNotIn('"event": "execution_result"', (path / 'B_events.jsonl').read_text())

    def test_native_cli_inspect_passes_the_operators_text(self):
        from l3_system.main import run_live

        expected = "先只读检查仿真状态，不执行控制。"

        class VerifyText(FakeIntentParser):
            def parse(self, description, **kwargs):
                if description != expected or kwargs['supported_task_types'] != ('inspect_state',):
                    raise AssertionError("CLI did not preserve the operator text and read-only scope")
                return super().parse(description, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            with patch('l3_system.planning.llm_goal_parser.LLMGoalParser', return_value=VerifyText()):
                result = run_live(goal=expected, scenario='inspect', llm_intent=True,
                                  output_dir=Path(directory) / 'inspect')
        self.assertEqual(result['summary']['total_step_calls'], 0)


if __name__ == "__main__":
    unittest.main()
