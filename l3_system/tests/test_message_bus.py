import time
import unittest

from l3_system.scheduling.message_bus import LocalMessageClient, MessageBusError, MessageRouterCore


class ManualClock:
    def __init__(self):
        self.mono = 10.0
        self.wall = time.time()
    def monotonic(self):
        return self.mono
    def time(self):
        return self.wall
    def advance(self, seconds):
        self.mono += seconds
        self.wall += seconds


def send_task(client, *, message_id="m-1", payload=None, ttl=10.0, execution_intent=False):
    return client.send(
        "B",
        payload if payload is not None else {"command": "inspect"},
        kind="task",
        task_id="task-1",
        subtask_id="task-1:buffer",
        attempt=1,
        episode_id="episode-1",
        state_version=3,
        execution_intent=execution_intent,
        correlation_id="corr-1",
        message_id=message_id,
        ttl_seconds=ttl,
    )


class LocalMessageBusTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock()
        self.core = MessageRouterCore(
            roles=("A", "B"),
            heartbeat_timeout_seconds=2.0,
            delivery_lease_seconds=0.5,
            max_message_ttl_seconds=30.0,
            clock=self.clock.monotonic,
            wall_clock=self.clock.time,
        )
        self.a = LocalMessageClient(self.core, "A")
        self.b = LocalMessageClient(self.core, "B")
        self.assertEqual(self.a.register()["status"], "registered")
        self.assertEqual(self.b.register()["status"], "registered")

    def tearDown(self):
        self.a.close()
        self.b.close()

    def test_send_deduplicates_and_ack_is_idempotent(self):
        first = send_task(self.a)
        duplicate = send_task(self.a)
        conflicting = send_task(self.a, payload={"command": "shutdown"})
        self.assertEqual(first["status"], "accepted")
        self.assertEqual(duplicate["status"], "duplicate")
        self.assertEqual(conflicting["status"], "conflicting_duplicate")

        delivery = self.b.receive()
        self.assertEqual(delivery["status"], "message")
        message = delivery["message"]
        self.assertEqual(message["message_id"], "m-1")
        self.assertEqual(message["correlation_id"], "corr-1")
        self.assertEqual(message["task_id"], "task-1")
        self.assertEqual(message["subtask_id"], "task-1:buffer")
        self.assertEqual(message["attempt"], 1)
        self.assertEqual(message["episode_id"], "episode-1")
        self.assertEqual(message["state_version"], 3)
        self.assertEqual(message["delivery_attempt"], 1)

        ack = self.b.ack(message["message_id"], message["delivery_id"])
        duplicate_ack = self.b.ack(message["message_id"], message["delivery_id"])
        self.assertEqual(ack["status"], "acked")
        self.assertEqual(duplicate_ack["status"], "duplicate_ack")
        self.assertEqual(self.b.receive()["status"], "empty")
        stats = self.core.snapshot()
        self.assertEqual(stats["acked_messages"], 1)
        self.assertEqual(stats["duplicate_sends"], 1)
        self.assertEqual(stats["duplicate_acks"], 1)

    def test_reconnect_redelivers_unacked_message_with_new_delivery_attempt(self):
        self.assertEqual(send_task(self.a)["status"], "accepted")
        first = self.b.receive()["message"]
        self.b.close(unregister=False)
        replacement = LocalMessageClient(self.core, "B")
        self.assertEqual(replacement.register()["status"], "identity_in_use")
        self.clock.advance(2.1)
        self.assertEqual(replacement.register()["status"], "registered")
        second = replacement.receive()["message"]
        self.assertEqual(second["message_id"], first["message_id"])
        self.assertNotEqual(second["delivery_id"], first["delivery_id"])
        self.assertEqual(second["delivery_attempt"], 2)
        self.assertEqual(replacement.ack(second["message_id"], second["delivery_id"])["status"], "acked")
        replacement.close()

    def test_inactive_recipient_is_not_given_new_work(self):
        self.b.close(unregister=False)
        self.clock.advance(1.5)
        self.a.heartbeat()
        self.clock.advance(0.6)
        result = send_task(self.a, message_id="offline")
        self.assertEqual(result["status"], "recipient_unavailable")

    def test_expired_message_is_not_delivered(self):
        self.assertEqual(send_task(self.a, message_id="short", ttl=0.01)["status"], "accepted")
        self.clock.advance(0.02)
        self.assertEqual(self.b.receive()["status"], "empty")
        self.assertEqual(self.core.snapshot()["expired_messages"], 1)

    def test_heartbeat_pump_keeps_idle_role_alive(self):
        started = self.a.start_heartbeat_pump(0.01)
        self.assertEqual(started["status"], "started")
        self.clock.advance(1.5)
        time.sleep(0.04)
        self.clock.advance(0.6)
        self.core.sweep()
        self.assertIn("A", self.core.active_roles())
        self.assertNotIn("B", self.core.active_roles())
        self.assertGreater(self.a.heartbeat_success_count, 0)
        self.a.stop_heartbeat_pump()

    def test_non_execution_delivery_lease_redelivers_with_new_attempt(self):
        self.assertEqual(send_task(self.a, message_id="lease-notice")["status"], "accepted")
        first = self.b.receive()["message"]
        # Polling again before ACK must not surface the same in-flight delivery.
        self.assertEqual(self.b.receive()["status"], "empty")
        self.clock.advance(0.6)
        second = self.b.receive()["message"]
        self.assertEqual(second["message_id"], first["message_id"])
        self.assertNotEqual(second["delivery_id"], first["delivery_id"])
        self.assertEqual(second["delivery_attempt"], 2)
        self.assertEqual(
            self.b.ack(second["message_id"], second["delivery_id"])["status"], "acked"
        )

    def test_execution_intent_lease_expiry_is_quarantined_not_redelivered(self):
        self.assertEqual(
            send_task(self.a, message_id="lease-action", execution_intent=True)["status"],
            "accepted",
        )
        first = self.b.receive()["message"]
        self.assertEqual(self.b.receive()["status"], "empty")
        self.clock.advance(0.6)
        self.assertEqual(self.b.receive()["status"], "empty")
        self.assertEqual(self.core.messages[first["message_id"]]["status"], "outcome_unknown")
        self.assertTrue(self.core.takeover_required)
        events = self.core.drain_role_loss_events()
        self.assertTrue(any(
            event["event"] == "execution_outcome_unknown"
            and event["message_id"] == first["message_id"]
            for event in events
        ))

    def test_execution_intent_becomes_unknown_on_role_loss_and_requires_human_ack(self):
        self.assertEqual(send_task(self.a, execution_intent=True)["status"], "accepted")
        delivered = self.b.receive()["message"]
        self.assertTrue(delivered["execution_intent"])

        # B exits after delivery but before its durable execution receipt/ack.
        self.clock.advance(1.5)
        self.a.heartbeat()
        self.b.close(unregister=False)
        self.clock.advance(0.6)
        self.core.sweep()
        record = self.core.messages[delivered["message_id"]]
        self.assertEqual(record["status"], "outcome_unknown")
        self.assertTrue(self.core.takeover_required)
        events = self.core.drain_role_loss_events()
        self.assertEqual(len(events), 2)
        self.assertTrue(any(
            event["event"] == "execution_outcome_unknown"
            and event["message_id"] == delivered["message_id"]
            for event in events
        ))
        self.assertTrue(any(
            event["event"] == "agent_lost"
            and event["role"] == "B"
            and event["execution_outcome_unknown_ids"] == [delivered["message_id"]]
            for event in events
        ))

        replacement_b = LocalMessageClient(self.core, "B")
        self.assertEqual(replacement_b.register()["status"], "registered")
        self.assertEqual(replacement_b.receive()["status"], "empty")

        blocked = send_task(self.a, message_id="blocked-action", execution_intent=True)
        self.assertEqual(blocked["status"], "takeover_required")

        with self.assertRaisesRegex(MessageBusError, "must be reconciled"):
            self.core.acknowledge_takeover(
                operator="human-operator", reason="attempted resume before execution reconciliation"
            )
        with self.assertRaisesRegex(ValueError, "evidence_ref"):
            self.core.reconcile_unknown_executions(
                operator="human-operator",
                reason="missing source reference",
                resolution="confirmed_not_executed",
                message_ids=[delivered["message_id"]],
            )
        reconciliation = self.core.reconcile_unknown_executions(
            operator="human-operator",
            reason="independent state ledger confirmed no environment step occurred",
            resolution="confirmed_not_executed",
            message_ids=[delivered["message_id"]],
            evidence_ref="test-fixture:environment_step_calls=0",
        )
        self.assertEqual(reconciliation["message_ids"], [delivered["message_id"]])
        audit = self.core.acknowledge_takeover(
            operator="human-operator", reason="reconciled B process loss and unknown execution"
        )
        self.assertEqual(audit["events"], [event["event_id"] for event in events])
        self.assertFalse(self.core.takeover_required)
        self.assertEqual(
            send_task(self.a, message_id="new-action", execution_intent=True)["status"],
            "accepted",
        )
        new_delivery = replacement_b.receive()
        self.assertEqual(new_delivery["status"], "message")
        self.assertEqual(
            replacement_b.ack(
                new_delivery["message"]["message_id"], new_delivery["message"]["delivery_id"]
            )["status"],
            "acked",
        )
        replacement_b.close()

    def test_malformed_role_recipient_and_ack_ids_fail_closed(self):
        invalid_recipient = self.a.send(
            ["B"],
            {"command": "inspect"},
            kind="task",
            task_id="task-invalid",
            correlation_id="corr-invalid",
        )
        self.assertEqual(invalid_recipient["status"], "invalid_message")
        self.assertEqual(self.b.ack(["m-1"], "delivery")["status"], "invalid_ack")
        bad_role = self.core.handle({
            "request_id": "bad-role-register",
            "operation": "register",
            "role": ["A"],
            "session_id": None,
        })
        self.assertEqual(bad_role["status"], "unknown_role")

    def test_request_id_replay_returns_cached_result_and_conflicting_reuse_is_rejected(self):
        request = {
            "request_id": "fixed-request",
            "operation": "heartbeat",
            "role": "A",
            "session_id": self.a.session_id,
        }
        first = self.core.handle(request)
        replay = self.core.handle(request)
        conflict = self.core.handle({**request, "operation": "unregister"})
        self.assertEqual(first, replay)
        self.assertEqual(conflict["status"], "conflicting_request_id")

    def test_heartbeat_and_role_identity_are_enforced(self):
        other = LocalMessageClient(self.core, "A")
        self.assertEqual(other.register()["status"], "identity_in_use")
        other.close(unregister=False)
        self.clock.advance(2.1)
        self.assertEqual(self.a.heartbeat()["status"], "session_expired_or_invalid")
        replacement = LocalMessageClient(self.core, "A")
        self.assertEqual(replacement.register()["status"], "registered")
        replacement.close()


if __name__ == "__main__":
    unittest.main()
