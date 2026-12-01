import tempfile
import time
import unittest
from pathlib import Path

from l3_system.config import EXECUTOR_ID
from l3_system.main import (
    build_installed_role_registry,
    registry_bid_provider,
)
from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent
from l3_system.runtime import MultiAgentSystem
from l3_system.tests.test_live_orchestration_contracts import FakeAdapter


class A05WorkerRegistryRoutingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.adapter = FakeAdapter()
        self.monitor = MonitoringAgent(
            self.adapter.action_space, self.adapter.observation_space
        )
        self.executor = ExecutionAgent(
            self.adapter, log_path=Path(self.temp.name) / "B.jsonl"
        )
        self.executor.reset(seed=1101)

    def test_default_runtime_uses_environment_bound_registry_and_one_step(self):
        system = MultiAgentSystem(
            executor=self.executor,
            monitor=self.monitor,
            event_path=Path(self.temp.name) / "events.jsonl",
        )
        result = system.run_cycle()
        self.assertEqual(result["summary"]["run_status"], "completed")
        self.assertEqual(result["summary"]["bids_source"], "WorkerRegistry")
        self.assertFalse(result["summary"]["bids_are_live"])
        self.assertEqual(self.adapter.step_calls, 1)
        self.assertTrue(result["summary"]["all_C_locks_released"])

    def test_unavailable_installed_executor_has_no_bid_and_cannot_step(self):
        environment = getattr(self.adapter, "metadata", {}).get("environment_id", "AtropineEnvGym")
        registry = build_installed_role_registry(environment)
        worker = registry.workers[EXECUTOR_ID]
        registry.update(
            worker, heartbeat=time.monotonic(), load=worker.load, available=False
        )
        system = MultiAgentSystem(
            executor=self.executor,
            monitor=self.monitor,
            event_path=Path(self.temp.name) / "events.jsonl",
            worker_registry=registry,
        )
        result = system.run_cycle()
        self.assertEqual(result["summary"]["run_status"], "incomplete_or_failed")
        self.assertEqual(result["summary"]["failure_reason"], "no_resource")
        self.assertEqual(self.adapter.step_calls, 0)
        self.assertTrue(result["summary"]["all_C_locks_released"])

    def test_registry_filters_wrong_environment_and_stale_heartbeat(self):
        registry = build_installed_role_registry("MAbEnvGym", now=100.0, heartbeat_timeout=5.0)
        provider = registry_bid_provider(registry, "AtropineEnvGym", clock=lambda: 101.0)
        task = {
            "task_id": "task-a05",
            "subtask_id": "task-a05:execute",
            "task_type": "execute_approved_action",
        }
        self.assertEqual(provider(task), [])
        provider = registry_bid_provider(registry, "MAbEnvGym", clock=lambda: 106.0)
        self.assertEqual(provider(task), [])

    def test_registry_returns_only_capable_installed_role(self):
        registry = build_installed_role_registry(
            getattr(self.adapter, "metadata", {}).get("environment_id", "AtropineEnvGym"), now=100.0
        )
        provider = registry_bid_provider(
            registry, getattr(self.adapter, "metadata", {}).get("environment_id", "AtropineEnvGym"), clock=lambda: 101.0
        )
        task = {
            "task_id": "task-a05",
            "subtask_id": "task-a05:execute",
            "task_type": "execute_approved_action",
        }
        bids = provider(task)
        self.assertEqual(len(bids), 1)
        self.assertEqual(bids[0]["agent_id"], EXECUTOR_ID)
        self.assertEqual(bids[0]["subtask_id"], task["subtask_id"])
        self.assertNotIn("DecisionAgent-01", [bid["agent_id"] for bid in bids])


if __name__ == "__main__":
    unittest.main()
