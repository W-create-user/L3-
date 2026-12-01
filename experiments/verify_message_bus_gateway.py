"""Verify local message-bus delivery cannot duplicate a real B-owned SMPL step."""
import argparse
import json
from pathlib import Path

import numpy as np

from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent, MAbAdapter
from l3_system.execution.joint_action_gateway import JointActionGateway
from l3_system.scheduling.message_bus import LocalMessageClient, MessageRouterCore

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads(
        (ROOT / "configs/training/mab_action_partitions.draft.json").read_text(encoding="utf-8")
    )
    result = {}
    with MAbAdapter(max_steps=3) as adapter:
        executor = ExecutionAgent(adapter, log_path=output / "B_events.jsonl")
        executor.reset(seed=26031)
        monitor = MonitoringAgent(adapter.action_space, adapter.observation_space)
        gateway = JointActionGateway(executor, monitor, config)

        core = MessageRouterCore(
            roles=("A", "B"),
            heartbeat_timeout_seconds=30.0,
            delivery_lease_seconds=10.0,
            max_message_ttl_seconds=60.0,
        )
        a = LocalMessageClient(core, "A")
        b = LocalMessageClient(core, "B")
        try:
            if a.register()["status"] != "registered" or b.register()["status"] != "registered":
                raise RuntimeError("A/B local transport registration failed")

            episode_id = adapter.metadata["episode_id"]
            state_version = adapter.state_version
            cycle_id = "c04-bus-gateway-cycle-001"
            component_actions = {
                actor: adapter._env.steady_actions[spec["action_indices"]].astype(float).tolist()
                for actor, spec in gateway.partitions.items()
            }
            payload = {
                "cycle_id": cycle_id,
                "component_actions": component_actions,
                "action_coordinate": config["action_coordinate"],
            }
            first_send = a.send(
                "B",
                payload,
                kind="joint_action",
                task_id="c04-mab-joint-task",
                subtask_id="c04-mab-joint-cycle",
                attempt=1,
                episode_id=episode_id,
                state_version=state_version,
                execution_intent=True,
                correlation_id="c04-mab-correlation-001",
                message_id=cycle_id,
                ttl_seconds=60.0,
            )
            duplicate_send_before_receive = a.send(
                "B",
                payload,
                kind="joint_action",
                task_id="c04-mab-joint-task",
                subtask_id="c04-mab-joint-cycle",
                attempt=1,
                episode_id=episode_id,
                state_version=state_version,
                execution_intent=True,
                correlation_id="c04-mab-correlation-001",
                message_id=cycle_id,
                ttl_seconds=60.0,
            )
            if first_send["status"] != "accepted" or duplicate_send_before_receive["status"] != "duplicate":
                raise RuntimeError("Duplicate action message was not suppressed before B receive")

            delivery = b.receive()
            if delivery["status"] != "message":
                raise RuntimeError(f"B did not receive the joint action message: {delivery}")
            message = delivery["message"]
            if (message["message_id"] != cycle_id or message["episode_id"] != episode_id
                    or message["state_version"] != state_version
                    or message["correlation_id"] != "c04-mab-correlation-001"
                    or message["execution_intent"] is not True):
                raise RuntimeError("A-to-B execution message correlation was corrupted")

            context = gateway.begin(cycle_id)
            if (context["episode_id"], context["state_version"]) != (episode_id, state_version):
                raise RuntimeError("Gateway and message-bus state contexts differ")
            for actor, action in message["payload"]["component_actions"].items():
                gateway.submit(
                    cycle_id,
                    actor,
                    np.asarray(action, dtype=float),
                    state_version=message["state_version"],
                    episode_id=message["episode_id"],
                    coordinate=message["payload"]["action_coordinate"],
                )
            gateway_result = gateway.finish(cycle_id)
            if not gateway_result["success"] or adapter.step_calls != 1:
                raise RuntimeError("B gateway did not perform exactly one reviewed SMPL step")

            # ACK is sent only after B has a complete gateway result and step-count evidence.
            ack = b.ack(message["message_id"], message["delivery_id"])
            duplicate_ack = b.ack(message["message_id"], message["delivery_id"])
            duplicate_send_after_ack = a.send(
                "B",
                payload,
                kind="joint_action",
                task_id="c04-mab-joint-task",
                subtask_id="c04-mab-joint-cycle",
                attempt=1,
                episode_id=episode_id,
                state_version=state_version,
                execution_intent=True,
                correlation_id="c04-mab-correlation-001",
                message_id=cycle_id,
                ttl_seconds=60.0,
            )
            redelivery = b.receive()
            repeated_finish = gateway.finish(cycle_id)
            if (ack["status"] != "acked" or duplicate_ack["status"] != "duplicate_ack"
                    or duplicate_send_after_ack["status"] != "duplicate"
                    or redelivery["status"] != "empty" or repeated_finish != gateway_result
                    or adapter.step_calls != 1):
                raise RuntimeError("Duplicate message/ACK/finish caused or permitted a second SMPL step")

            result = {
                "success": True,
                "transport_backend": "local",
                "environment_id": adapter.metadata["environment_id"],
                "episode_id": episode_id,
                "state_version_before": state_version,
                "state_version_after": adapter.state_version,
                "message_id": cycle_id,
                "correlation_id": message["correlation_id"],
                "first_send_status": first_send["status"],
                "duplicate_send_before_receive_status": duplicate_send_before_receive["status"],
                "ack_status": ack["status"],
                "duplicate_ack_status": duplicate_ack["status"],
                "duplicate_send_after_ack_status": duplicate_send_after_ack["status"],
                "redelivery_status": redelivery["status"],
                "gateway_success": gateway_result["success"],
                "gateway_step_delta": gateway_result["step_delta"],
                "physical_environment_step_calls": adapter.step_calls,
                "repeat_finish_equal": repeated_finish == gateway_result,
                "D_review": gateway_result["execution_result"]["safety_decision"],
                "requested_joint_action": gateway_result["requested_joint_action"],
                "executed_joint_action": gateway_result["executed_joint_action"],
                "execution_result_durability_limit": "gateway ledger is process-local; this probe does not establish cross-process persistence",
                "training_ready": False,
                "C05_contract_confirmed": False,
                "production_acceptance": False,
            }
            (output / "result.json").write_text(
                json.dumps({"summary": result, "gateway_record": gateway_result},
                           ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            (output / "summary.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        finally:
            a.close()
            b.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
