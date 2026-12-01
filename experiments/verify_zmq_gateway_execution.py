"""Cross-process B gateway + remote D review over ZeroMQ.

Uses a test-only fake adapter (not SMPL) to prove that duplicate execution
messages do not create a second gateway step and that a B process exit after
step/before ack becomes outcome-unknown and cannot be automatically replayed.
"""
import argparse
import json
import multiprocessing as mp
import queue
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent
from l3_system.execution.joint_action_gateway import JointActionGateway
from l3_system.scheduling.message_bus import (
    MessageRouterCore,
    ZmqMessageBroker,
    ZmqMessageClient,
)


class FakeBox:
    def __init__(self, low, high):
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        self.shape = self.low.shape
        self.dtype = np.dtype("float64")

    def contains(self, value):
        array = np.asarray(value)
        return (
            array.shape == self.shape
            and np.isfinite(array).all()
            and np.all(array >= self.low)
            and np.all(array <= self.high)
        )


class FakeAdapter:
    """Deterministic integration fixture; explicitly not an industrial model."""
    source_dir = "TEST_FAKE_ADAPTER_NOT_SMPL"

    def __init__(self):
        self.action_space = FakeBox([-1.0] * 4, [1.0] * 4)
        self.observation_space = SimpleNamespace(shape=(39,))
        self.metadata = {
            "environment_id": "TEST_COUPLED",
            "action_coordinate": "test_model",
            "episode_id": "unreset",
        }
        self.state_version = 0
        self.step_count = 0
        self.step_calls = 0
        self.done = False
        self._ready = True
        self._obs = np.zeros(39, dtype=float)

    def reset(self, seed=1101):
        self._obs = np.zeros(39, dtype=float)
        self._ready = True
        self.done = False
        self.state_version += 1
        self.step_count = 0
        self.metadata["episode_id"] = f"fake-episode-{seed}"
        return self.get_observation()

    def require_ready(self):
        if not self._ready:
            raise RuntimeError("fake adapter is not ready")

    def get_observation(self):
        return self._obs.copy().tolist()

    def coerce_candidate(self, action):
        value = np.asarray(action, dtype=float)
        if value.shape != self.action_space.shape or not np.isfinite(value).all():
            raise ValueError("invalid fake candidate")
        return value

    def validate_action(self, action):
        value = self.coerce_candidate(action)
        if not self.action_space.contains(value):
            raise ValueError("fake action outside configured bounds")
        return value

    def step(self, action):
        self.require_ready()
        value = self.validate_action(action)
        self.step_calls += 1
        self.step_count += 1
        self.state_version += 1
        self._obs += 0.01
        return {
            "success": True,
            "observation": self.get_observation(),
            "action": value.tolist(),
            "reward": 0.25,
            "done": False,
            "terminated": False,
            "truncated": False,
            "info": {},
            "step_count": self.step_count,
            "step_calls": self.step_calls,
            "state_version": self.state_version,
            "failure_reason": None,
        }


CONFIG = {
    "environment_id": "TEST_COUPLED",
    "action_coordinate": "test_model",
    "action_size": 4,
    "observation_size": 39,
    "partitions": [
        {"actor_id": "left", "action_indices": [0, 1], "observation_indices": [0, 1]},
        {"actor_id": "right", "action_indices": [2, 3], "observation_indices": [2, 3]},
    ],
}


class RemoteDMonitor:
    """B-side proxy; D's actual MonitoringAgent lives in a separate process."""
    demo_mode = False

    def __init__(self, client, episode_id, state_version):
        self.client = client
        self.episode_id = episode_id
        self.state_version = state_version

    def check_request(self, action_request, observation):
        correlation_id = "remote-review-" + action_request["request_id"]
        sent = self.client.send(
            "D",
            {"action_request": action_request, "observation": observation},
            kind="safety_review_request",
            task_id=action_request["task_id"],
            subtask_id=action_request.get("subtask_id"),
            attempt=1,
            episode_id=self.episode_id,
            state_version=self.state_version,
            correlation_id=correlation_id,
            ttl_seconds=10.0,
        )
        if sent.get("status") not in {"accepted", "duplicate"}:
            raise RuntimeError("D review request was not accepted: " + str(sent))
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            response = self.client.receive()
            if response.get("status") != "message":
                time.sleep(0.01)
                continue
            message = response["message"]
            if (message.get("sender") != "D"
                    or message.get("correlation_id") != correlation_id
                    or message.get("kind") != "safety_review_response"):
                raise RuntimeError("Unexpected message while awaiting D review")
            decision = message["payload"]["decision"]
            ack = self.client.ack(message["message_id"], message["delivery_id"])
            if ack.get("status") != "acked":
                raise RuntimeError("B could not acknowledge D review response")
            return decision
        raise TimeoutError("D process did not return a safety decision")


def _register(client, registered):
    response = client.register()
    if response.get("status") != "registered":
        raise RuntimeError("registration_failed: " + repr(response))
    client.heartbeat()
    registered.put(client.role)
    return True


def _a_process(address, barrier, registered, results, message_id):
    client = ZmqMessageClient("A", address, timeout_ms=3000, max_retries=2)
    try:
        if not _register(client, registered):
            return
        if not barrier.wait(10.0):
            raise TimeoutError("A start barrier timeout")
        fields = dict(
            kind="component_action",
            task_id="transport-cycle-1",
            subtask_id="transport-cycle-1:left",
            attempt=1,
            episode_id="fake-episode-1101",
            state_version=1,
            execution_intent=True,
            correlation_id="transport-cycle-1:left",
            message_id=message_id,
            ttl_seconds=10.0,
        )
        first = client.send("B", {"actor_id": "left", "action": [0.1, 0.2]}, **fields)
        duplicate = client.send("B", {"actor_id": "left", "action": [0.1, 0.2]}, **fields)
        results.put({
            "role": "A",
            "first_status": first.get("status"),
            "duplicate_status": duplicate.get("status"),
            "message_id": message_id,
        })
    finally:
        client.close()


def _c_process(address, barrier, registered, results):
    client = ZmqMessageClient("C", address, timeout_ms=3000, max_retries=2)
    try:
        if not _register(client, registered):
            return
        if not barrier.wait(10.0):
            raise TimeoutError("C start barrier timeout")
        sent = client.send(
            "B",
            {"actor_id": "right", "action": [0.3, 0.4]},
            kind="component_action",
            task_id="transport-cycle-1",
            subtask_id="transport-cycle-1:right",
            attempt=1,
            episode_id="fake-episode-1101",
            state_version=1,
            execution_intent=False,
            correlation_id="transport-cycle-1:right",
            message_id="C-right-component",
            ttl_seconds=10.0,
        )
        results.put({"role": "C", "send_status": sent.get("status")})
    finally:
        client.close()


def _d_process(address, barrier, registered, results):
    client = ZmqMessageClient("D", address, timeout_ms=3000, max_retries=2)
    try:
        if not _register(client, registered):
            return
        if not barrier.wait(10.0):
            raise TimeoutError("D start barrier timeout")
        response = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            item = client.receive()
            if item.get("status") != "message":
                time.sleep(0.01)
                continue
            message = item["message"]
            if message.get("kind") != "safety_review_request":
                raise RuntimeError("D received an unexpected message kind")
            payload = message["payload"]
            adapter = FakeAdapter()
            monitor = MonitoringAgent(adapter.action_space, adapter.observation_space)
            decision = monitor.check_request(payload["action_request"], payload["observation"])
            sent = client.send(
                "B",
                {"decision": decision},
                kind="safety_review_response",
                task_id=message["task_id"],
                subtask_id=message.get("subtask_id"),
                attempt=message["attempt"],
                episode_id=message["episode_id"],
                state_version=message["state_version"],
                correlation_id=message["correlation_id"],
                ttl_seconds=10.0,
            )
            if sent.get("status") not in {"accepted", "duplicate"}:
                raise RuntimeError("D response was not accepted by B")
            ack = client.ack(message["message_id"], message["delivery_id"])
            if ack.get("status") != "acked":
                raise RuntimeError("D could not acknowledge review request")
            response = {"role": "D", "decision": decision, "response_status": sent["status"]}
            break
        if response is None:
            raise TimeoutError("D did not receive a review request")
        results.put(response)
    except Exception as error:
        results.put({"role": "D", "error": type(error).__name__ + ": " + str(error)})
        raise
    finally:
        client.close()


def _b_process(address, barrier, registered, results, gateway_log):
    client = ZmqMessageClient("B", address, timeout_ms=3000, max_retries=2)
    try:
        if not _register(client, registered):
            return
        if not barrier.wait(10.0):
            raise TimeoutError("B start barrier timeout")
        adapter = FakeAdapter()
        executor = ExecutionAgent(adapter, log_path=Path(gateway_log))
        executor.reset(seed=1101)
        remote_monitor = RemoteDMonitor(
            client, adapter.metadata["episode_id"], adapter.state_version
        )
        gateway = JointActionGateway(executor, remote_monitor, CONFIG)
        context = gateway.begin("transport-cycle-1")
        received = {}
        deadline = time.monotonic() + 8.0
        while len(received) < 2 and time.monotonic() < deadline:
            item = client.receive()
            if item.get("status") != "message":
                time.sleep(0.01)
                continue
            message = item["message"]
            if message.get("kind") != "component_action":
                raise RuntimeError("B received an unexpected message kind")
            actor = message["payload"]["actor_id"]
            if actor in received:
                raise RuntimeError("B received a duplicate component delivery")
            received[actor] = message
        if set(received) != {"left", "right"}:
            raise TimeoutError("B did not receive both A/C component messages")
        for actor in ("left", "right"):
            message = received[actor]
            if (message["episode_id"] != context["episode_id"]
                    or message["state_version"] != context["state_version"]):
                raise RuntimeError("B received a stale component context")
            gateway.submit(
                context["cycle_id"],
                actor,
                message["payload"]["action"],
                state_version=message["state_version"],
                episode_id=message["episode_id"],
                coordinate=context["coordinate"],
            )
            if message["sender"] == "C":
                ack = client.ack(message["message_id"], message["delivery_id"])
                if ack.get("status") != "acked":
                    raise RuntimeError("B could not acknowledge C component")
        record = gateway.finish(context["cycle_id"])
        if not record["success"] or adapter.step_calls != 1:
            raise RuntimeError("B gateway failed or executed an unexpected number of steps")
        results.put({
            "role": "B",
            "gateway_success": record["success"],
            "gateway_status": record["status"],
            "step_calls": adapter.step_calls,
            "step_delta": record["step_delta"],
            "D_decision": record["execution_result"]["safety_decision"]["decision"],
            "unacked_execution_message_id": received["left"]["message_id"],
            "unacked_execution_delivery_id": received["left"]["delivery_id"],
            "crash_point": "after_gateway_step_before_execution_message_ack",
        })
        # Deliberately simulate B process loss after the one physical step but
        # before acknowledging A's execution-intent message.
        client.close(unregister=False)
    except Exception as error:
        results.put({"role": "B", "error": type(error).__name__ + ": " + str(error)})
        client.close(unregister=False)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    context = mp.get_context("spawn")
    registered = context.Queue()
    results = context.Queue()
    barrier = context.Event()
    message_id = "A-left-execution-intent-1"
    core = MessageRouterCore(
        heartbeat_timeout_seconds=3.0,
        delivery_lease_seconds=0.2,
        max_message_ttl_seconds=10.0,
    )
    broker = ZmqMessageBroker(core=core, timeout_ms=100)
    address = broker.start()
    processes = [
        context.Process(target=_a_process, args=(address, barrier, registered, results, message_id), name="L3-Agent-A"),
        context.Process(target=_c_process, args=(address, barrier, registered, results), name="L3-Agent-C"),
        context.Process(target=_d_process, args=(address, barrier, registered, results), name="L3-Agent-D"),
        context.Process(target=_b_process, args=(address, barrier, registered, results, output / "B_gateway.jsonl"), name="L3-Agent-B"),
    ]
    clients = []
    try:
        for process in processes:
            process.start()
        registered_roles = {registered.get(timeout=15.0) for _ in processes}
        if registered_roles != {"A", "B", "C", "D"}:
            raise RuntimeError(f"Not all roles registered: {registered_roles}")
        barrier.set()
        for process in processes:
            process.join(18.0)
            if process.is_alive():
                process.terminate()
                process.join(3.0)
        process_results = []
        for _ in processes:
            try:
                process_results.append(results.get(timeout=5.0))
            except queue.Empty:
                break
        failed_processes = [
            {"name": process.name, "exitcode": process.exitcode}
            for process in processes if process.exitcode != 0
        ]
        errors = [row for row in process_results if "error" in row]
        if failed_processes or errors or len(process_results) != len(processes):
            raise RuntimeError(
                "Cross-process gateway integration failed; "
                f"processes={failed_processes}; results={process_results}"
            )
        b_result = next(row for row in process_results if row["role"] == "B")
        a_result = next(row for row in process_results if row["role"] == "A")
        if (a_result["first_status"] != "accepted"
                or a_result["duplicate_status"] != "duplicate"
                or b_result["step_calls"] != 1
                or b_result["step_delta"] != 1
                or b_result["D_decision"] != "pass"):
            raise RuntimeError("Duplicate message did not remain a single D-reviewed B gateway step")

        # Let the broker detect B's loss while its execution-intent delivery is
        # still unacknowledged. The uncertain result must never be redelivered.
        time.sleep(3.1)
        core.sweep()
        loss_events = core.drain_role_loss_events()
        message_record = core.messages[message_id]
        pre_reconciliation_status = message_record["status"]
        if (message_record["status"] != "outcome_unknown"
                or not core.takeover_required
                or message_id not in [
                    item for event in loss_events for item in event.get("execution_outcome_unknown_ids", [])
                ]):
            raise RuntimeError("B loss did not latch the uncertain execution outcome")

        replacement_b = ZmqMessageClient("B", address, timeout_ms=3000, max_retries=1)
        clients.append(replacement_b)
        if replacement_b.register().get("status") != "registered":
            raise RuntimeError("Replacement B could not register after the heartbeat timeout")
        if replacement_b.receive().get("status") != "empty":
            raise RuntimeError("Uncertain execution-intent message was automatically replayed")

        sender_a = ZmqMessageClient("A", address, timeout_ms=3000, max_retries=1)
        clients.append(sender_a)
        if sender_a.register().get("status") != "registered":
            raise RuntimeError("A could not re-register for the takeover gate test")
        blocked = sender_a.send(
            "B",
            {"actor_id": "left", "action": [0.0, 0.0]},
            kind="component_action",
            task_id="transport-cycle-2",
            subtask_id="transport-cycle-2:left",
            attempt=1,
            episode_id="fake-episode-1101",
            state_version=1,
            execution_intent=True,
            correlation_id="transport-cycle-2:left",
            message_id="A-left-execution-intent-2",
            ttl_seconds=10.0,
        )
        if blocked.get("status") != "takeover_required":
            raise RuntimeError("New execution intent was not blocked during takeover")

        reconciliation = core.reconcile_unknown_executions(
            operator="test-operator",
            reason="B gateway record confirms one test-adapter step before process loss",
            resolution="confirmed_executed",
            message_ids=[message_id],
            evidence_ref="B_gateway.jsonl:" + message_id,
        )
        for role in ("C", "D"):
            client = ZmqMessageClient(role, address, timeout_ms=3000, max_retries=1)
            clients.append(client)
            if client.register().get("status") != "registered":
                raise RuntimeError(f"{role} could not re-register for controlled resume")
        acknowledgement = core.acknowledge_takeover(
            operator="test-operator",
            reason="reconciled B gateway outcome and re-registered all four roles",
        )
        if core.takeover_required:
            raise RuntimeError("Human acknowledgement did not clear the reconciled takeover latch")
        if replacement_b.receive().get("status") != "empty":
            raise RuntimeError("A reconciled execution message was replayed after takeover acknowledgement")

        summary = {
            "success": True,
            "transport": "ZeroMQ ROUTER/DEALER four-process bus",
            "process_roles": ["A", "B", "C", "D"],
            "independent_process_count": 4,
            "A_duplicate_execution_message_suppressed": True,
            "B_joint_gateway_steps": b_result["step_calls"],
            "D_separate_process_review": b_result["D_decision"],
            "B_exit_point": b_result["crash_point"],
            "pre_reconciliation_execution_status": pre_reconciliation_status,
            "execution_outcome_reconciled_after_operator_review": message_record["status"] == "reconciled",
            "execution_intent_not_redelivered": True,
            "new_execution_blocked_until_human_reconciliation": blocked["status"] == "takeover_required",
            "operator_reconciliation": reconciliation,
            "operator_takeover_acknowledgement": acknowledgement,
            "takeover_cleared_only_after_reconciliation": not core.takeover_required,
            "no_second_gateway_step": b_result["step_calls"] == 1,
            "test_adapter_only": True,
            "smpl_step_calls": 0,
            "exactly_once_network_delivery_claimed": False,
            "execution_semantics": "at-least-once coordination; uncertain execution is fail-closed and reconciled before resumption",
        }
        result = {
            "summary": summary,
            "process_results": process_results,
            "loss_events": loss_events,
            "message_reconciliation": message_record.get("reconciliation"),
            "broker_snapshot": core.snapshot(),
        }
        (output / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        barrier.set()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(2.0)
        for client in clients:
            client.close()
        broker.close()


if __name__ == "__main__":
    main()
