"""Validate redundant logical worker failover on the native SMPL mAb simulator."""
import argparse
import json
import time
from pathlib import Path

from experiments.source_evidence import source_evidence
from l3_system.execution import ExecutionAgent, MAbAdapter
from l3_system.execution.controllers import BufferLevelPID
from l3_system.integration import build_monitor
from l3_system.mab_joint_runtime import MAbJointOrchestrator
from l3_system.scheduling.leased_scheduler import LeasedScheduler
from l3_system.scheduling.worker_registry import Worker, WorkerRegistry


ROOT = Path(__file__).resolve().parents[1]
PRIMARY = "buffer-primary"
BACKUP = "buffer-backup"


class DepartureAfterAward(LeasedScheduler):
    """Fault fixture that withdraws simulated workers just after their award."""

    def __init__(self, registry, departed):
        super().__init__()
        self.registry = registry
        self.departed = departed

    def schedule(self, task, bids, *, now, lease_duration):
        award = super().schedule(task, bids, now=now, lease_duration=lease_duration)
        if task["task_type"] == "mab_buffer_action" and award["winner_id"] == PRIMARY:
            for worker_id in self.departed:
                worker = self.registry.workers[worker_id]
                self.registry.update(worker, heartbeat=now, load=worker.load, available=False)
        return award


def worker_registry():
    registry = WorkerRegistry(heartbeat_timeout=60.0)
    now = time.monotonic()
    for actor, worker_id, cost in (
        ("upstream", "upstream-reference", 1.0),
        ("buffer", PRIMARY, 1.0),
        ("buffer", BACKUP, 2.0),
        ("capture", "capture-reference", 1.0),
    ):
        registry.register(Worker(
            worker_id, frozenset({f"mab_{actor}_action"}), frozenset({"MAbEnvGym"}), cost, now,
        ))
    return registry


def run_case(case, *, departed, reject_post_step, partition, controller, output):
    with MAbAdapter(max_steps=10) as adapter:
        adapter.reset(seed=1610)
        registry = worker_registry()
        scheduler = DepartureAfterAward(registry, departed)
        monitor = build_monitor(adapter)
        if reject_post_step:
            def failed_observation(_raw, _task):
                return {"approved": False, "reason": "injected D post-step rejection"}

            monitor.check_observation = failed_observation
        executor = ExecutionAgent(adapter, log_path=output / case / "B_events.jsonl")
        orchestrator = MAbJointOrchestrator(
            executor=executor, monitor=monitor, partition_config=partition,
            buffer_policy=BufferLevelPID(adapter, controller), worker_registry=registry, scheduler=scheduler,
        )

        result = orchestrator.run_cycle()
        summary = result["summary"]
        buffer_awards = [award for award in result["C_awards"]
                         if award["subtask_id"].endswith(":buffer")]
        bids = buffer_awards[0]["ranked_bids"]
        fallback = result["C_assignments"].get("buffer", {}).get("winner_id")
        steps = adapter.step_calls
        replay_blocked = False
        if reject_post_step:
            try:
                orchestrator.run_cycle()
            except RuntimeError:
                replay_blocked = adapter.step_calls == steps
        checks = {
            "both_buffer_workers_initially_bid": len(bids) == 2 and buffer_awards[0]["winner_id"] == PRIMARY,
            "discarded_award_proven_not_executed": (
                len(result["C_discarded_assignments"]) == bool(departed)
                and all(row["feedback"]["outcome"] == "not_executed"
                        for row in result["C_discarded_assignments"])
            ),
            "resource_cleanup": summary["C_locks_released"] and not executor._pending,
            "native_step_count": steps == (0 if len(departed) == 2 else 1),
            "expected_cycle_outcome": summary["success"] is (len(departed) < 2 and not reject_post_step),
            "expected_final_worker": fallback == (None if len(departed) == 2 else BACKUP if departed else PRIMARY),
            "takeover_after_rejected_post_step": not reject_post_step or summary["takeover_required"] and replay_blocked,
        }
        return {
            "case": case, "steps": steps, "initial_buffer_winner": buffer_awards[0]["winner_id"],
            "final_buffer_winner": fallback, "buffer_bid_count": len(bids),
            "discarded_assignment_count": len(result["C_discarded_assignments"]),
            "terminal_ack_count": summary["C_feedback_receipts"],
            "takeover_required": summary["takeover_required"], "checks": checks, "passed": all(checks.values()),
        }



def run_dispatch_case(case, partition, controller, output):
    with MAbAdapter(max_steps=10) as adapter:
        adapter.reset(seed=1610)
        current_time = [time.monotonic()]
        monitor = build_monitor(adapter)
        review = monitor.check_request
        if case in {"shared_worker", "no_feasible_matching"}:
            registry = WorkerRegistry(60.0)
            workers = [
                ("shared", {"mab_upstream_action", "mab_buffer_action"}, 1.0),
                ("capture-only", {"mab_capture_action"}, 1.0),
            ]
            if case == "shared_worker":
                workers.append(("upstream-only", {"mab_upstream_action"}, 2.0))
            for ident, capabilities, cost in workers:
                registry.register(Worker(ident, frozenset(capabilities), frozenset({"MAbEnvGym"}),
                                         cost, current_time[0]))
        else:
            registry = worker_registry()
            current_time[0] = time.monotonic()

            def change_during_review(request, observation):
                result = review(request, observation)
                if case == "worker_departed_during_review":
                    worker = registry.workers[PRIMARY]
                    registry.update(worker, heartbeat=current_time[0], load=worker.load, available=False)
                else:
                    current_time[0] += 2.0
                return result

            monitor.check_request = change_during_review

        executor = ExecutionAgent(adapter, log_path=output / case / "B_events.jsonl")
        orchestrator = MAbJointOrchestrator(
            executor=executor, monitor=monitor, partition_config=partition,
            buffer_policy=BufferLevelPID(adapter, controller), worker_registry=registry,
            clock=lambda: current_time[0], cycle_timeout_seconds=5.0, lease_duration_seconds=1.0,
        )
        result = orchestrator.run_cycle()
        summary = result["summary"]
        assignments = {actor: award["winner_id"] for actor, award in result["C_assignments"].items()}
        receipt = result["B_D_gateway_record"]["execution_result"] or {}
        safety = receipt.get("safety_decision") or {}
        filtered = result["C_workers_reserved_for_other_components"]
        steps = adapter.step_calls
        recovery = None
        checks = {
            "expected_native_calls": adapter.step_calls == int(case == "shared_worker"),
            "expected_outcome": summary["success"] is (case == "shared_worker"),
            "resource_cleanup": summary["C_locks_released"] and not executor._pending,
            "native_d_fence_enabled": summary["R03_runtime_enabled"],
        }
        if case == "shared_worker":
            checks["complete_matching"] = assignments == {
                "upstream": "upstream-only", "buffer": "shared", "capture": "capture-only",
            } and filtered == {"upstream": ["shared"]}
        elif case == "no_feasible_matching":
            checks["no_partial_award"] = not assignments and len(result["C_awards"]) == 1
        else:
            checks["paused_after_reservation_loss"] = (
                summary["takeover_required"] and safety.get("rule_id") == "C-LEASE-INVALID"
                and summary["C_feedback_receipts"] == 3
                and all(row["feedback"]["outcome"] == "not_executed" for row in result["C_feedback"])
            )
            try:
                orchestrator.acknowledge_after_reset(operator="native-check", reason=case)
                checks["same_episode_recovery_blocked"] = False
            except RuntimeError:
                checks["same_episode_recovery_blocked"] = adapter.step_calls == steps
            monitor.check_request = review
            worker = registry.workers[PRIMARY]
            registry.update(worker, heartbeat=current_time[0], load=worker.load, available=True)
            executor.reset(seed=1610)
            recovery = orchestrator.acknowledge_after_reset(operator="native-check", reason=case)
            restarted = orchestrator.run_cycle()
            checks["confirmed_new_episode_steps_once"] = (
                recovery["step_delta"] == 0 and restarted["summary"]["success"]
                and restarted["summary"]["B_step_delta"] == 1 and adapter.step_calls == steps + 1
            )
        return {"case": case, "steps": steps, "assignments": assignments, "recovery": recovery,
                "filtered_workers": filtered, "rule_id": safety.get("rule_id"),
                "takeover_required": summary["takeover_required"], "checks": checks,
                "passed": all(checks.values())}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    partition = json.loads((ROOT / "configs/training/mab_action_partitions.draft.json").read_text())
    controller = json.loads((ROOT / "configs/controllers/mab_buffer_pi.json").read_text())
    cases = []
    for case, departed, reject_post_step in (
        ("two_bids", (), False),
        ("primary_departed", (PRIMARY,), False),
        ("both_departed", (PRIMARY, BACKUP), False),
        ("post_step_d_rejection", (), True),
    ):
        cases.append(run_case(case, departed=departed, reject_post_step=reject_post_step,
                              partition=partition, controller=controller, output=args.output))
    for case in ("shared_worker", "no_feasible_matching", "worker_departed_during_review",
                 "lease_expired_during_review"):
        cases.append(run_dispatch_case(case, partition, controller, args.output))
    report = {"scope": "native mAb simulator, logical resource contention and injected faults",
              "passed": all(row["passed"] for row in cases), "cases": cases, "source": source_evidence(ROOT)}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cases, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
