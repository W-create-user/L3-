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
    report = {"scope": "native mAb simulator, redundant logical workers, injected faults",
              "passed": all(row["passed"] for row in cases), "cases": cases, "source": source_evidence(ROOT)}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cases, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
