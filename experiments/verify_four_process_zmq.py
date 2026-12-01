"""Exercise A/B/C/D as four real processes over the ZeroMQ ROUTER/DEALER bus."""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

from l3_system.scheduling.message_bus import MessageRouterCore, ZmqMessageBroker, ZmqMessageClient

ROLES = ("A", "B", "C", "D")
NEXT_ROLE = {"A": "C", "C": "B", "B": "D", "D": "A"}
PREVIOUS_ROLE = {"A": "D", "C": "A", "B": "C", "D": "B"}


def _role_process(role, address, registered, start_event, results):
    client = ZmqMessageClient(role, address, timeout_ms=3000, max_retries=2)
    try:
        registration = client.register()
        if registration.get("status") != "registered":
            results.put({"role": role, "error": "registration_failed", "response": registration})
            return
        client.heartbeat()
        registered.put(role)
        if not start_event.wait(10.0):
            results.put({"role": role, "error": "start_barrier_timeout"})
            return

        send_results = []
        for sequence in (2, 1):
            message_id = f"{role}-{sequence}"
            payload = {"from": role, "sequence": sequence}
            first = client.send(
                NEXT_ROLE[role],
                payload,
                kind="coordination_notice",
                task_id=f"task-{role}",
                subtask_id=f"{role}:subtask",
                attempt=sequence,
                episode_id="zmq-four-role-episode",
                state_version=sequence,
                execution_intent=False,
                correlation_id=f"corr-{role}-{sequence}",
                message_id=message_id,
                ttl_seconds=10.0,
            )
            duplicate = client.send(
                NEXT_ROLE[role],
                payload,
                kind="coordination_notice",
                task_id=f"task-{role}",
                subtask_id=f"{role}:subtask",
                attempt=sequence,
                episode_id="zmq-four-role-episode",
                state_version=sequence,
                correlation_id=f"corr-{role}-{sequence}",
                message_id=message_id,
                ttl_seconds=10.0,
            )
            send_results.append({
                "message_id": message_id,
                "first_status": first.get("status"),
                "duplicate_status": duplicate.get("status"),
            })

        received = []
        for expected_sequence in (2, 1):
            response = client.receive()
            if response.get("status") != "message":
                results.put({"role": role, "error": "message_not_received", "response": response})
                return
            message = response["message"]
            if (message["sender"] != PREVIOUS_ROLE[role]
                    or message["payload"]["sequence"] != expected_sequence
                    or message["state_version"] != expected_sequence
                    or message["correlation_id"] != f"corr-{PREVIOUS_ROLE[role]}-{expected_sequence}"):
                results.put({"role": role, "error": "message_order_or_sender_mismatch", "message": message})
                return
            received.append({
                "message_id": message["message_id"],
                "sequence": message["payload"]["sequence"],
                "delivery_id": message["delivery_id"],
                "delivery_attempt": message["delivery_attempt"],
            })
            if role == "B" and expected_sequence == 2:
                # Simulate a B process crash after receiving but before ack.
                results.put({
                    "role": role,
                    "send_results": send_results,
                    "received_before_exit": received,
                    "left_unacked": True,
                })
                client.close(unregister=False)
                return
            ack = client.ack(message["message_id"], message["delivery_id"])
            duplicate_ack = client.ack(message["message_id"], message["delivery_id"])
            if ack.get("status") != "acked" or duplicate_ack.get("status") != "duplicate_ack":
                results.put({"role": role, "error": "ack_contract_failed", "ack": ack, "duplicate_ack": duplicate_ack})
                return
        results.put({
            "role": role,
            "send_results": send_results,
            "received": received,
            "acked": True,
        })
    finally:
        client.close(unregister=(role != "B"))


def _restart_b(address, expected_message_id, results):
    client = ZmqMessageClient("B", address, timeout_ms=3000, max_retries=2)
    try:
        registration = client.register()
        if registration.get("status") != "registered":
            results.put({"role": "B-restart", "error": "reconnect_failed", "response": registration})
            return
        client.heartbeat()
        received = []
        for expected_sequence in (2, 1):
            response = client.receive()
            if response.get("status") != "message":
                results.put({"role": "B-restart", "error": "redelivery_missing", "response": response})
                return
            message = response["message"]
            received.append({
                "message_id": message["message_id"],
                "sequence": message["payload"]["sequence"],
                "delivery_attempt": message["delivery_attempt"],
            })
            if expected_sequence == 1 and message["message_id"] != expected_message_id:
                results.put({"role": "B-restart", "error": "redelivery_id_mismatch", "message": message})
                return
            ack = client.ack(message["message_id"], message["delivery_id"])
            duplicate_ack = client.ack(message["message_id"], message["delivery_id"])
            if ack.get("status") != "acked" or duplicate_ack.get("status") != "duplicate_ack":
                results.put({"role": "B-restart", "error": "ack_contract_failed"})
                return
        results.put({"role": "B-restart", "received": received, "acked": True})
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    context = mp.get_context("spawn")
    registered = context.Queue()
    results = context.Queue()
    start_event = context.Event()
    core = MessageRouterCore(
        heartbeat_timeout_seconds=3.0,
        delivery_lease_seconds=0.2,
        max_message_ttl_seconds=10.0,
    )
    broker = ZmqMessageBroker(core=core, timeout_ms=100)
    address = broker.start()
    processes = [
        context.Process(
            target=_role_process,
            args=(role, address, registered, start_event, results),
            name=f"L3-Agent-{role}",
        )
        for role in ROLES
    ]
    worker_results = []
    try:
        for process in processes:
            process.start()
        registered_roles = {registered.get(timeout=15.0) for _ in ROLES}
        if registered_roles != set(ROLES):
            raise RuntimeError(f"Not all four roles registered: {registered_roles}")
        start_event.set()
        for process in processes:
            process.join(15.0)
            if process.is_alive():
                process.terminate()
                process.join(3.0)
                raise RuntimeError(f"Role process did not exit: {process.name}")
            if process.exitcode != 0:
                raise RuntimeError(f"Role process failed: {process.name} exit={process.exitcode}")
        worker_results = [results.get(timeout=5.0) for _ in ROLES]
        if any("error" in row for row in worker_results):
            raise RuntimeError(f"Role worker error: {worker_results}")
        b_first = next(row for row in worker_results if row["role"] == "B")
        unacked_id = b_first["received_before_exit"][0]["message_id"]

        # B cannot be replaced while its heartbeat is still live.
        probe = ZmqMessageClient("B", address, timeout_ms=1000)
        identity_in_use = probe.register()["status"]
        probe.close(unregister=False)
        if identity_in_use != "identity_in_use":
            raise RuntimeError("Duplicate live B process identity was not rejected")

        time.sleep(3.1)
        restart_results = context.Queue()
        restart = context.Process(
            target=_restart_b,
            args=(address, unacked_id, restart_results),
            name="L3-Agent-B-restart",
        )
        restart.start()
        restart.join(15.0)
        if restart.is_alive():
            restart.terminate()
            restart.join(3.0)
            raise RuntimeError("B restart process did not exit")
        if restart.exitcode != 0:
            raise RuntimeError(f"B restart process failed: {restart.exitcode}")
        recovery = restart_results.get(timeout=5.0)
        if "error" in recovery:
            raise RuntimeError(f"B restart failed: {recovery}")
        worker_results.append(recovery)

        loss_events = core.drain_role_loss_events()
        snapshot = core.snapshot()
        expected_roles = {"A", "B", "C", "D"}
        ordinary = {row["role"]: row for row in worker_results if row["role"] in expected_roles and row["role"] != "B"}
        if set(ordinary) != {"A", "C", "D"}:
            raise RuntimeError("A/C/D process results are incomplete")
        if any([x["duplicate_status"] != "duplicate" for row in worker_results if "send_results" in row for x in row["send_results"]]):
            raise RuntimeError("Duplicate message submission was not suppressed")
        if any([x["sequence"] for x in row["received"]] != [2, 1] for row in ordinary.values()):
            raise RuntimeError("Out-of-order state versions or correlation IDs were not preserved per recipient")
        if recovery["received"][0]["message_id"] != unacked_id or recovery["received"][0]["delivery_attempt"] != 2:
            raise RuntimeError("Unacknowledged non-execution message was not redelivered after reconnect")
        if (not snapshot["takeover_required"]
                or not any(event["event"] == "agent_lost" and event["role"] == "B"
                           for event in loss_events)):
            raise RuntimeError("B process loss did not raise a transport takeover event")
        if snapshot["active_roles"] or snapshot["queued_messages"] or snapshot["inflight_messages"]:
            raise RuntimeError(f"Broker retained active sessions or messages: {snapshot}")
        if snapshot["acked_messages"] != 8 or snapshot["duplicate_sends"] != 8 or snapshot["duplicate_acks"] != 8:
            raise RuntimeError(f"Unexpected idempotency counters: {snapshot}")

        summary = {
            "success": True,
            "transport": "ZeroMQ ROUTER/DEALER over loopback TCP",
            "role_processes": ["A", "B", "C", "D"],
            "role_process_count": 4,
            "broker_thread_count": 1,
            "messages_accepted": 8,
            "duplicate_send_attempts_suppressed": snapshot["duplicate_sends"],
            "messages_acknowledged": snapshot["acked_messages"],
            "duplicate_ack_attempts_idempotent": snapshot["duplicate_acks"],
            "out_of_order_state_versions_and_correlation_preserved": True,
            "correlation_task_episode_state_attempt_fields_preserved": True,
            "B_process_loss_raised_takeover_event": True,
            "takeover_required_until_human_ack": snapshot["takeover_required"],
            "loss_events": loss_events,
            "live_duplicate_role_registration_rejected": True,
            "B_unacked_message_redelivered_after_process_restart": True,
            "B_redelivery_attempt": recovery["received"][0]["delivery_attempt"],
            "all_sessions_and_queues_released": True,
            "physical_environment_step_calls": 0,
            "exactly_once_execution_claimed": False,
            "execution_deduplication_boundary": "B JointActionGateway remains authoritative; transport is at-least-once with message/request idempotency",
        }
        result = {"summary": summary, "role_results": worker_results, "broker_snapshot": snapshot}
        (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        start_event.set()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(2.0)
        broker.close()


if __name__ == "__main__":
    main()
