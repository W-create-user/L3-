import unittest

from l3_system.runtime import MultiAgentSystem
from l3_system.scheduling.message_bus import MessageRouterCore


class ManualClock:
    def __init__(self):
        self.mono = 1.0
        self.wall = 1_800_000_000.0
    def monotonic(self):
        return self.mono
    def time(self):
        return self.wall
    def advance(self, seconds):
        self.mono += seconds
        self.wall += seconds


class FakeAdapter:
    def __init__(self):
        self.done = False
        self.metadata = {"episode_id": "fake-episode-0"}
    def require_ready(self):
        return True
    def reset(self, seed=1101):
        self.metadata["episode_id"] = f"fake-episode-{seed}"
        self.done = False
        return [0.0]


class FakeExecutor:
    def __init__(self):
        self.adapter = FakeAdapter()
        self._pending = None
    def get_observation(self):
        return [0.0]
    def reset(self, seed=1101):
        return [0.0]


class FakeMonitor:
    demo_mode = False
    def check_observation(self, observation):
        return {"approved": True}


class TransportTakeoverBridgeTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock()
        self.router = MessageRouterCore(
            roles=("A", "B"),
            heartbeat_timeout_seconds=2.0,
            clock=self.clock.monotonic,
            wall_clock=self.clock.time,
        )
        self.client_session = self.router.handle({
            "request_id": "register-B",
            "operation": "register",
            "role": "B",
            "session_id": None,
        })
        self.assertEqual(self.client_session["status"], "registered")
        self.a_session = self.router.handle({
            "request_id": "register-A",
            "operation": "register",
            "role": "A",
            "session_id": None,
        })
        self.assertEqual(self.a_session["status"], "registered")
        self.system = MultiAgentSystem(
            executor=FakeExecutor(),
            monitor=FakeMonitor(),
        )

    def test_agent_loss_latches_runtime_and_blocks_next_cycle(self):
        self.clock.advance(1.5)
        self.router.handle({
            "request_id": "heartbeat-A",
            "operation": "heartbeat",
            "role": "A",
            "session_id": self.a_session["session_id"],
        })
        self.clock.advance(0.6)
        self.router.sweep()
        # A separate observer may drain the transient queue; the runtime must
        # still recover the unacknowledged supervision event from its history.
        self.assertEqual(len(self.router.drain_role_loss_events()), 1)
        result = self.system.consume_transport_events(self.router)
        self.assertEqual(result["events_consumed"], 1)
        self.assertEqual(result["system_state"], "takeover_requested")
        self.assertEqual(self.system.transitions[-1]["reason"], "agent_transport_lost")
        with self.assertRaisesRegex(RuntimeError, "Human confirmation"):
            self.system.run_cycle()

        # Re-registering the process does not silently clear the takeover latch.
        restarted = self.router.handle({
            "request_id": "register-B-restart",
            "operation": "register",
            "role": "B",
            "session_id": None,
        })
        self.assertEqual(restarted["status"], "registered")
        self.assertTrue(self.router.takeover_required)
        self.assertEqual(self.system.state, "takeover_requested")

    def test_unknown_execution_requires_reconciliation_or_new_episode(self):
        from l3_system.scheduling.message_bus import LocalMessageClient, MessageBusError

        clock = ManualClock()
        router = MessageRouterCore(
            roles=("A", "B"),
            heartbeat_timeout_seconds=2.0,
            clock=clock.monotonic,
            wall_clock=clock.time,
        )
        a = LocalMessageClient(router, "A")
        b = LocalMessageClient(router, "B")
        self.assertEqual(a.register()["status"], "registered")
        self.assertEqual(b.register()["status"], "registered")
        sent = a.send(
            "B", {"action": [0.1]}, kind="joint_action", task_id="unknown-task",
            subtask_id="unknown-subtask", attempt=1, episode_id="fake-episode-0",
            state_version=0, execution_intent=True, correlation_id="unknown-correlation",
            message_id="unknown-execution-message",
        )
        self.assertEqual(sent["status"], "accepted")
        self.assertEqual(b.receive()["status"], "message")

        clock.advance(1.5)
        a.heartbeat()
        b.close(unregister=False)
        clock.advance(0.6)
        router.sweep()

        system = MultiAgentSystem(executor=FakeExecutor(), monitor=FakeMonitor())
        system.consume_transport_events(router)
        with self.assertRaises(MessageBusError):
            system.resume(
                operator="operator",
                reason="cannot clear takeover with unknown execution",
                reset=False,
            )

        replacement_b = LocalMessageClient(router, "B")
        self.assertEqual(replacement_b.register()["status"], "registered")
        result = system.resume(
            operator="operator",
            reason="start a new episode after reconciling the unknown prior action",
            reset=True,
            seed=991,
        )
        self.assertEqual(result["system_state"], "autonomous")
        self.assertEqual(
            router.takeover_acknowledgements[-1]["operator"], "operator"
        )
        self.assertEqual(
            router.messages["unknown-execution-message"]["reconciliation"]["resolution"],
            "new_episode",
        )
        a.close()
        replacement_b.close()

    def test_human_resume_clears_router_latch_only_after_runtime_checks(self):
        self.clock.advance(1.5)
        self.router.handle({
            "request_id": "heartbeat-A",
            "operation": "heartbeat",
            "role": "A",
            "session_id": self.a_session["session_id"],
        })
        self.clock.advance(0.6)
        self.router.sweep()
        self.system.consume_transport_events(self.router)
        restarted = self.router.handle({
            "request_id": "register-B-restart",
            "operation": "register",
            "role": "B",
            "session_id": None,
        })
        self.assertEqual(restarted["status"], "registered")
        result = self.system.resume(
            operator="test-operator",
            reason="verified process restart and reconciled outstanding work",
        )
        self.assertEqual(result["system_state"], "autonomous")
        self.assertFalse(self.router.takeover_required)
        self.assertEqual(self.router.takeover_acknowledgements[-1]["operator"], "test-operator")
        follow_up = self.system.consume_transport_events(self.router)
        self.assertEqual(follow_up["events_consumed"], 0)
        self.assertEqual(follow_up["system_state"], "autonomous")


if __name__ == "__main__":
    unittest.main()
