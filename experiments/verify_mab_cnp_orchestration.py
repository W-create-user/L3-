"""Real SMPL mAb three-step hold test through A/C/B/D and CNP component leases."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from l3_system.execution import ExecutionAgent, MAbAdapter
from l3_system.execution.controllers import BufferLevelPID
from l3_system.integration import build_monitor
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
    cycle_results = []
    heights = []
    consecutive_in_range = 0
    started = time.monotonic()
    with MAbAdapter(max_steps=controller["horizon_steps"]) as adapter:
        initial = adapter._env.steady_observations.copy()
        initial[17] += 0.3 / adapter._xscale[17]
        adapter.reset(seed=1610, initial_state=initial)
        initial_height = float(adapter.get_observation()[17] * adapter._xscale[17])
        heights.append(initial_height)
        executor = ExecutionAgent(adapter, log_path=output / "B_events.jsonl")
        monitor = build_monitor(adapter)
        policy = BufferLevelPID(adapter, controller)
        orchestrator = MAbJointOrchestrator(
            executor=executor,
            monitor=monitor,
            partition_config=partition,
            buffer_policy=policy,
        )
        lower = controller["setpoint_dm"] - controller["target_tolerance_dm"]
        upper = controller["setpoint_dm"] + controller["target_tolerance_dm"]
        for _ in range(controller["horizon_steps"]):
            if time.monotonic() - started >= 90.0 or adapter.done:
                break
            cycle = orchestrator.run_cycle()
            cycle_results.append(cycle)
            if not cycle["summary"]["success"]:
                break
            raw = cycle["B_D_gateway_record"]["execution_result"]["raw_preclip_observation"]
            height = float(raw[17] * adapter._xscale[17])
            heights.append(height)
            if lower <= height <= upper:
                consecutive_in_range += 1
            else:
                consecutive_in_range = 0
            if consecutive_in_range >= controller["hold_steps"]:
                break
        elapsed = time.monotonic() - started
        final_height = heights[-1]
        goal_achieved = consecutive_in_range >= controller["hold_steps"]
        all_cycles_successful = bool(cycle_results) and all(
            row["summary"]["success"] for row in cycle_results
        )
        all_roles = bool(cycle_results) and all(
            row["summary"]["supervisory_roles_exercised"] == ["A", "C", "B", "D"]
            and row["summary"]["D_review_completed"]
            and row["D_post_step_review"]["approved"]
            and row["summary"]["C_feedback_receipts"] == 3
            and row["summary"]["C_locks_released"]
            for row in cycle_results
        )
        result = {
            "summary": {
                "success": bool(goal_achieved and all_cycles_successful and all_roles and elapsed <= 90.0
                                and adapter.step_calls == len(cycle_results)),
                "goal_achieved": goal_achieved,
                "goal_range_dm": [lower, upper],
                "hold_steps_required": controller["hold_steps"],
                "hold_steps_observed": consecutive_in_range,
                "cycle_count": len(cycle_results),
                "environment_step_calls": adapter.step_calls,
                "A_plans_created": len(cycle_results),
                "C_component_awards": sum(row["summary"]["C_awards"] for row in cycle_results),
                "C_terminal_feedback_receipts": sum(row["summary"]["C_feedback_receipts"] for row in cycle_results),
                "C_locks_released_each_cycle": all(row["summary"]["C_locks_released"] for row in cycle_results),
                "B_single_step_per_cycle": all(row["summary"]["B_step_delta"] == 1 for row in cycle_results),
                "D_reviews_completed": sum(bool(row["summary"]["D_review_completed"]) for row in cycle_results),
                "all_four_supervisory_roles_exercised_each_cycle": all_roles,
                "initial_buffer_height_dm": initial_height,
                "buffer_heights_dm": heights,
                "final_buffer_height_dm": final_height,
                "final_buffer_error_dm": final_height - controller["setpoint_dm"],
                "wall_clock_seconds": elapsed,
                "buffer_integral_after_commit": policy.integral,
                "buffer_saturation_count": policy.saturation_count,
                "training_ready": False,
                "C05_contract_confirmed": False,
                "formal_holdout": False,
                "production_acceptance": False,
                "R03_runtime_enabled": bool(cycle_results) and all(row["summary"]["R03_runtime_enabled"] for row in cycle_results),
                "takeover_required": bool(orchestrator.takeover_required or orchestrator.gateway.takeover_required),
            },
            "cycles": cycle_results,
            "source_hashes": {
                "partition_config_sha256": hashlib.sha256(partition_path.read_bytes()).hexdigest(),
                "buffer_controller_config_sha256": hashlib.sha256(controller_path.read_bytes()).hexdigest(),
            },
        }
        (output / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (output / "summary.json").write_text(
            json.dumps(result["summary"], ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if not result["summary"]["success"]:
            raise RuntimeError("A/C/B/D mAb three-step hold acceptance was not achieved")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
