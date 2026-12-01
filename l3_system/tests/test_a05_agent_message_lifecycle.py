"""A05 tests for the complete acknowledged A/C/B/D message lifecycle."""
import importlib.util
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent
from l3_system.runtime import MultiAgentSystem
from l3_system.scheduling.agent_transport import AgentMessageTransport
from l3_system.tests.test_live_orchestration_contracts import FakeAdapter


class A05AgentMessageLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.adapter = FakeAdapter()
        self.adapter.metadata = {
            "environment_id": "A05TestFixtureEnv",
            "episode_id": "a05-test-episode",
        }
        self.executor = ExecutionAgent(
            self.adapter, log_path=self.root / "B_events.jsonl"
        )
        self.executor.reset(seed=1101)
        self.monitor = MonitoringAgent(action_space=self.adapter.action_space)

    def run_with_transport(self, backend):
        transport = AgentMessageTransport(
            backend=backend,
            timeout_ms=3000,
            event_path=self.root / f"{backend}_messages.jsonl",
        )
        self.addCleanup(transport.close)
        system = MultiAgentSystem(
            executor=self.executor,
            monitor=self.monitor,
            event_path=self.root / f"{backend}_events.jsonl",
            message_transport=transport,
        )
        result = system.run_cycle()
        return transport, system, result

    def assert_complete_lifecycle(self, transport, result, backend):
        summary = result["summary"]
        self.assertEqual(summary["run_status"], "completed")
        self.assertEqual(summary["step_delta"], 1)
        self.assertEqual(summary["transport_backend"], backend)
        self.assertEqual(summary["transport_message_count"], len(transport.trace))
        self.assertTrue(summary["all_C_locks_released"])
        self.assertEqual(self.adapter.step_calls, 1)
        self.assertEqual(transport.core.snapshot()["inflight_messages"], 0)
        self.assertEqual(transport.core.snapshot()["acked_messages"], len(transport.trace))
        self.assertTrue(all(item["ack_status"] == "acked" for item in transport.trace))

        required = {
            ("A", "C", "task_announcement"),
            ("C", "A", "assignment_awarded"),
            ("C", "B", "task_dispatch"),
            ("B", "D", "action_candidate"),
            ("D", "B", "safety_decision"),
            ("B", "C", "execution_feedback"),
            ("C", "A", "subtask_feedback"),
        }
        observed = {
            (item["sender"], item["recipient"], item["kind"])
            for item in transport.trace
        }
        self.assertTrue(required.issubset(observed), required - observed)
        self.assertEqual(len({item["correlation_id"] for item in transport.trace}), 1)
        self.assertEqual(
            {item["task_id"] for item in transport.trace},
            {summary["task_id"]},
        )
        self.assertTrue(all(item["message_id"] for item in transport.trace))
        self.assertTrue(all(
            item["schema_version"] == "L3-AgentMessage/1.0"
            and item["environment_id"] == "A05TestFixtureEnv"
            and item["episode_id"] == "a05-test-episode"
            for item in transport.trace
        ))

        saved = [
            json.loads(line)
            for line in (self.root / f"{backend}_messages.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(saved), len(transport.trace))
        self.assertEqual(
            [item["message_id"] for item in saved],
            [item["message_id"] for item in transport.trace],
        )

    def test_local_backend_routes_complete_lifecycle_and_steps_once(self):
        transport, _, result = self.run_with_transport("local")
        self.assert_complete_lifecycle(transport, result, "local")

    @unittest.skipUnless(importlib.util.find_spec("zmq"), "pyzmq is not installed")
    def test_zmq_backend_routes_complete_lifecycle_and_steps_once(self):
        transport, _, result = self.run_with_transport("zmq")
        self.assert_complete_lifecycle(transport, result, "zmq")
        self.assertTrue(transport.broker.address.startswith("inproc://"))

    def test_wide_observation_uses_bounded_provenance_and_keeps_full_execution_data(self):
        raw = np.linspace(0.0, 1.0, 1970)
        self.adapter.observation_space = SimpleNamespace(shape=raw.shape)
        self.adapter._obs = raw.copy()
        transport, _, result = self.run_with_transport("local")
        self.assert_complete_lifecycle(transport, result, "local")
        candidate = next(row["message"] for row in transport.core.messages.values()
                         if row["message"]["kind"] == "action_candidate")
        data = candidate["payload"]["data"]
        digest = hashlib.sha256(json.dumps(raw.tolist(), separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(data["observation_ref"]["shape"], [1970])
        self.assertEqual(data["observation_ref"]["sha256"], digest)
        self.assertNotIn("observation", data["request"])
        execution = next(row["execution_result"] for row in result["stage_results"]
                         if row["task_type"] == "execute_approved_action")
        self.assertEqual(len(execution["observation"]), 1970)

    def test_pause_during_final_message_exchange_prevents_native_dispatch(self):
        transport = AgentMessageTransport()
        self.addCleanup(transport.close)
        paused = False
        exchange = transport.exchange

        def pause_on_final_review(sender, recipient, payload, **kwargs):
            nonlocal paused
            result = exchange(sender, recipient, payload, **kwargs)
            if payload['data'].get('review_stage') == 'pre_dispatch':
                paused = True
            return result

        transport.exchange = pause_on_final_review
        system = MultiAgentSystem(executor=self.executor, monitor=self.monitor, message_transport=transport)
        result = system.run_cycle(stop_requested=lambda: paused)
        self.assertTrue(paused)
        self.assertEqual(result['summary']['failure_reason'], 'operator_requested_pause')
        self.assertEqual(self.adapter.step_calls, 0)
        self.assertTrue(result['summary']['all_C_locks_released'])
        self.assertFalse(self.executor._pending)

    def test_transport_rejection_fails_closed_before_any_environment_step(self):
        transport = AgentMessageTransport(backend="local")
        self.addCleanup(transport.close)
        original_send = transport.clients["C"].send

        def reject_b_dispatch(recipient, payload, **kwargs):
            if recipient == "B" and kwargs.get("kind") == "task_dispatch":
                return {"status": "recipient_unavailable"}
            return original_send(recipient, payload, **kwargs)

        transport.clients["C"].send = reject_b_dispatch
        system = MultiAgentSystem(
            executor=self.executor,
            monitor=self.monitor,
            message_transport=transport,
        )
        result = system.run_cycle()
        self.assertEqual(result["summary"]["run_status"], "incomplete_or_failed")
        self.assertEqual(result["summary"]["failure_reason"], "message_timeout")
        self.assertEqual(self.adapter.step_calls, 0)
        self.assertTrue(result["summary"]["all_C_locks_released"])
        self.assertEqual(system.state, "takeover_requested")

    def test_d_rejection_is_routed_to_b_and_never_reaches_step(self):
        transport = AgentMessageTransport(backend="local")
        self.addCleanup(transport.close)
        system = MultiAgentSystem(
            executor=self.executor,
            monitor=self.monitor,
            message_transport=transport,
        )
        result = system.run_cycle(
            action_generator=lambda _obs, space, _attempt: space.high + 1.0
        )
        self.assertEqual(result["summary"]["run_status"], "incomplete_or_failed")
        self.assertEqual(result["summary"]["failure_reason"], "safety_rejected")
        self.assertEqual(self.adapter.step_calls, 0)
        decisions = [
            item for item in transport.trace
            if item["sender"] == "D" and item["recipient"] == "B"
            and item["kind"] == "safety_decision"
        ]
        self.assertTrue(decisions)
        self.assertTrue(result["summary"]["all_C_locks_released"])


if __name__ == "__main__":
    unittest.main()
