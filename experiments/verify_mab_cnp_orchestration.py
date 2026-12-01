"""One real SMPL mAb A/C/B/D cycle using CNP component leases and B's joint gateway."""
import argparse
import hashlib
import json
from pathlib import Path

from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent, MAbAdapter
from l3_system.execution.controllers import BufferLevelPID
from l3_system.mab_joint_runtime import MAbJointOrchestrator

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    partition_path = ROOT / "configs/training/mab_action_partitions.draft.json"
    controller_path = ROOT / "configs/controllers/mab_buffer_pi.json"
    partition = json.loads(partition_path.read_text(encoding="utf-8"))
    controller = json.loads(controller_path.read_text(encoding="utf-8"))
    result = None
    with MAbAdapter(max_steps=3) as adapter:
        initial = adapter._env.steady_observations.copy()
        initial[17] += 0.3 / adapter._xscale[17]
        adapter.reset(seed=1610, initial_state=initial)
        initial_height = float(adapter.get_observation()[17] * adapter._xscale[17])
        executor = ExecutionAgent(adapter, log_path=output / "B_events.jsonl")
        monitor = MonitoringAgent(adapter.action_space, adapter.observation_space)
        policy = BufferLevelPID(adapter, controller)
        orchestrator = MAbJointOrchestrator(
            executor=executor,
            monitor=monitor,
            partition_config=partition,
            buffer_policy=policy,
        )
        result = orchestrator.run_cycle()
        final_observation = adapter.get_observation()
        final_height = float(final_observation[17] * adapter._xscale[17])
        result["measurements"] = {
            "initial_buffer_height_dm": initial_height,
            "final_buffer_height_dm": final_height,
            "buffer_setpoint_dm": controller["setpoint_dm"],
            "final_buffer_error_dm": final_height - controller["setpoint_dm"],
            "environment_step_calls": adapter.step_calls,
            "environment_state_version": adapter.state_version,
            "episode_id": adapter.metadata["episode_id"],
            "buffer_integral_after_commit": policy.integral,
            "buffer_saturation_count": policy.saturation_count,
        }
        result["source_hashes"] = {
            "partition_config_sha256": hashlib.sha256(partition_path.read_bytes()).hexdigest(),
            "buffer_controller_config_sha256": hashlib.sha256(controller_path.read_bytes()).hexdigest(),
        }
        (output / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (output / "summary.json").write_text(
            json.dumps(result["summary"] | result["measurements"], ensure_ascii=False,
                       indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if not result["summary"]["success"]:
            raise RuntimeError("Integrated A/C/B/D mAb joint cycle did not complete")
        if result["summary"]["C_awards"] != 3 or not result["summary"]["C_locks_released"]:
            raise RuntimeError("CNP did not award and release all three component tasks")
        if (not result["summary"]["A_plan_created"] or not result["summary"]["C_scheduler_called"]
                or result["summary"]["C_feedback_receipts"] != 3):
            raise RuntimeError("A/C planning, award or terminal feedback was not recorded")
        if (not result["summary"]["D_review_completed"]
                or result["summary"]["supervisory_roles_exercised"] != ["A", "C", "B", "D"]):
            raise RuntimeError("The complete A/C/B/D supervisory chain was not exercised")
        if result["summary"]["B_step_delta"] != 1 or adapter.step_calls != 1:
            raise RuntimeError("B gateway did not perform exactly one SMPL step")
        if not result["summary"]["D_joint_review_required"] or result["summary"]["D_rejected"]:
            raise RuntimeError("D did not approve the complete joint action")
        if result["summary"]["training_ready"] or result["summary"]["C05_contract_confirmed"]:
            raise RuntimeError("Research probe incorrectly enabled learning")
        if result["component_actions"]["capture"] != [0.0]:
            raise RuntimeError("Capture component must remain in no-switch hold mode")
    print(json.dumps(result["summary"] | result["measurements"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
