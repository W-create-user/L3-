"""A07 frozen integration invariants: request identity, state version and step count."""
import json
import tempfile
import unittest
from pathlib import Path

from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent
from l3_system.runtime import MultiAgentSystem
from l3_system.scheduling.agent_transport import AgentMessageTransport
from l3_system.tests.test_live_orchestration_contracts import FakeAdapter


class A07IntegrationFreezeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.adapter = FakeAdapter()
        self.adapter.metadata = {
            "environment_id": "AtropineEnvGym",
            "episode_id": "a07-fixture-episode",
        }
        self.executor = ExecutionAgent(
            self.adapter, log_path=self.root / "B_events.jsonl"
        )
        self.executor.reset(seed=1101)
        self.monitor = MonitoringAgent(
            action_space=self.adapter.action_space,
            observation_space=self.adapter.observation_space,
        )
        self.transport = AgentMessageTransport(
            backend="local",
            event_path=self.root / "agent_messages.jsonl",
        )
        self.addCleanup(self.transport.close)
        self.system = MultiAgentSystem(
            executor=self.executor,
            monitor=self.monitor,
            event_path=self.root / "events.jsonl",
            message_transport=self.transport,
        )

    def message_records(self):
        return [row["message"] for row in self.transport.core.messages.values()]

    def test_normal_cycle_cross_checks_request_state_and_single_step(self):
        result = self.system.run_cycle()
        summary = result["summary"]
        self.assertEqual(summary["run_status"], "completed")
        self.assertEqual(summary["step_delta"], 1)
        self.assertEqual(self.adapter.step_calls, 1)
        self.assertEqual(self.adapter.step_count, 1)
        self.assertEqual(self.adapter.state_version, 1)
        self.assertTrue(summary["all_C_locks_released"])
        self.assertFalse(self.executor._pending)

        prepared_stage = next(
            stage for stage in result["stage_results"]
            if stage["task_type"] == "generate_action_intent"
        )
        execution_stage = next(
            stage for stage in result["stage_results"]
            if stage["task_type"] == "execute_approved_action"
        )
        request = prepared_stage["request"]
        execution = execution_stage["execution_result"]
        request_id = request["request_id"]

        self.assertTrue(request_id)
        self.assertEqual(request["state_version"], 0)
        self.assertEqual(request["step_count"], 0)
        self.assertEqual(execution["request_id"], request_id)
        self.assertEqual(execution["state_version"], 1)
        self.assertEqual(execution["step_count"], 1)
        self.assertEqual(execution["step_calls"], 1)
        self.assertTrue(execution["executed"])
        self.assertTrue(execution["success"])

        b_events = [
            json.loads(line)
            for line in (self.root / "B_events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertTrue(any(
            event.get("event") == "action_prepared"
            and event.get("action_request", {}).get("request_id") == request_id
            for event in b_events
        ))
        self.assertTrue(any(
            event.get("event") == "review_received"
            and event.get("request_id") == request_id
            for event in b_events
        ))

        execution_feedback = next(
            message for message in self.message_records()
            if message["kind"] == "execution_feedback"
        )
        body = execution_feedback["payload"]["data"]
        self.assertEqual(body["request_id"], request_id)
        self.assertEqual(body["state_version"], 1)
        self.assertEqual(body["step_count"], 1)
        self.assertEqual(execution_feedback["task_id"], summary["task_id"])
        self.assertEqual(execution_feedback["subtask_id"], execution_stage["subtask_id"])

    def test_d_rejection_cross_checks_request_and_zero_step(self):
        result = self.system.run_cycle(
            action_generator=lambda _obs, space, _attempt: space.high + 1.0
        )
        summary = result["summary"]
        self.assertEqual(summary["run_status"], "incomplete_or_failed")
        self.assertEqual(summary["failure_reason"], "safety_rejected")
        self.assertEqual(summary["step_delta"], 0)
        self.assertEqual(self.adapter.step_calls, 0)
        self.assertEqual(self.adapter.step_count, 0)
        self.assertEqual(self.adapter.state_version, 0)
        self.assertTrue(summary["all_C_locks_released"])
        self.assertFalse(self.executor._pending)

        prepared_stage = next(
            stage for stage in result["stage_results"]
            if stage["task_type"] == "generate_action_intent"
        )
        request_id = prepared_stage["request"]["request_id"]
        decision_message = next(
            message for message in self.message_records()
            if message["kind"] == "safety_decision"
            and message["sender"] == "D"
            and message["recipient"] == "B"
        )
        decision = decision_message["payload"]["data"]["decision"]
        self.assertEqual(decision_message["payload"]["data"]["request_id"], request_id)
        self.assertEqual(decision["decision"], "reject")
        self.assertEqual(decision_message["state_version"], 0)


if __name__ == "__main__":
    unittest.main()
