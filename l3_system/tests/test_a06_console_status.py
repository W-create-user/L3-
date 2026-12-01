"""A06 read-only console status and A05 message-transport integration tests."""
import re
import tempfile
import unittest
from pathlib import Path

from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent
from l3_system.runtime import MultiAgentSystem
from l3_system.scheduling.agent_transport import AgentMessageTransport
from l3_system.tests.test_live_orchestration_contracts import FakeAdapter
from l3_system.ui.app import create_app


class A06ConsoleStatusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.adapter = FakeAdapter()
        self.executor = ExecutionAgent(
            self.adapter, log_path=self.root / "B_events.jsonl"
        )
        self.executor.reset(seed=1101)
        self.monitor = MonitoringAgent(action_space=self.adapter.action_space)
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
        self.app = create_app(
            self.system,
            environment="AtropineEnvGym",
            separate_confirmation=True,
        )
        self.client = self.app.test_client()

    def form(self):
        page = self.client.get("/").get_data(as_text=True)
        return {
            "token": re.search(r'name="token" value="([^"]+)"', page)[1],
            "revision": re.search(r'name="revision" value="([^"]+)"', page)[1],
        }

    def test_console_cycle_routes_messages_and_exposes_read_only_evidence(self):
        before = self.client.get("/status")
        self.assertEqual(before.status_code, 200)
        self.assertEqual(before.get_json()["transport_backend"], "local")
        self.assertEqual(
            before.get_json()["transport"]["active_roles"], ["A", "B", "C", "D"]
        )

        response = self.client.post("/cycle", data=self.form())
        self.assertEqual(response.status_code, 303)
        self.assertEqual(self.adapter.step_calls, 1)

        status = self.client.get("/status").get_json()
        self.assertFalse(status["running"])
        self.assertEqual(status["system_state"], "autonomous")
        self.assertEqual(status["step_count"], 1)
        self.assertEqual(status["transport_backend"], "local")
        self.assertGreater(status["transport"]["acked_messages"], 0)
        self.assertTrue(status["messages"])
        self.assertTrue(any(
            event.get("event") == "agent_message_routed"
            for event in status["events"]
        ))

        dashboard = self.client.get("/").get_data(as_text=True)
        self.assertIn("任务计划与子任务", dashboard)
        self.assertIn("CNP 资源授予记录", dashboard)
        self.assertIn("A/B/C/D 消息路由", dashboard)
        self.assertIn("AtropineEnvGym", dashboard)

    def test_stale_form_revision_is_rejected_without_second_step(self):
        form = self.form()
        self.assertEqual(self.client.post("/cycle", data=form).status_code, 303)
        self.assertEqual(self.client.post("/cycle", data=form).status_code, 409)
        self.assertEqual(self.adapter.step_calls, 1)

    def test_running_status_does_not_read_busy_simulator_step_counter(self):
        self.app.extensions["l3_background"]["running"] = True
        status = self.client.get("/status").get_json()
        self.assertTrue(status["running"])
        self.assertIsNone(status["step_count"])


if __name__ == "__main__":
    unittest.main()
