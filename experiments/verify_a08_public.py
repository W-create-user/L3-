"""Rehearse A08-MAB-03 on the previously disclosed mAb development conditions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from deliverables.D07.scripts import run_mab_paired as d24
from experiments.run_b08_development import run_one, write
from experiments.source_evidence import source_evidence
from l3_system.execution.controllers.receipt_boundary import ReceiptBoundary
from l3_system.monitoring.mab_acceptance_stats import analyze


ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "configs/research/a08_mab_joint_freeze_candidate_20261126.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public_plan(freeze, pilot):
    source = d24.make_plan()
    specs = [record for record in source["runs"] if record["arm"] == "traditional_controller"]
    if pilot:
        specs = [next(row for row in specs if row["condition"] == name) for name in source["conditions"]]
    profile = freeze["goal_and_budget"]
    goal = source["goal"]
    if (profile["target_interval"] != goal["target_dm"]
            or profile["required_consecutive_valid_post_steps"] != goal["hold_poststeps"]
            or profile["max_steps"] != goal["max_steps"]
            or profile["episode_wall_budget_seconds"] != goal["wall_budget_seconds"]
            or profile["sim_minutes_per_step"] != source["controller"]["sampling_period_min"]
            or profile["learned_gate_enabled"] is not False):
        raise ValueError("The A08 candidate and public fixture have different research scopes")
    runs = []
    for spec in specs:
        for arm in profile["arms"]:
            runs.append({**spec, "arm": arm, "run_id": f"{spec['pair_id']}-{arm}", "group_id": spec["pair_id"]})
    random.Random(261126).shuffle(runs)
    source.update(schema_version="A08PublicFixture/1.0", runs=runs, arms=profile["arms"], pilot=pilot,
                  controller=freeze["controller"]["shared_P_parameters"],
                  innovation_limit_dm=freeze["controller"]["innovation_limit_dm"],
                  receipt_timeout_seconds=0.5, public_development_only=True,
                  formal_launch_authorized=False, holdout_read=False,
                  candidate_config_sha256=digest(FREEZE),
                  dependency_lock_sha256=digest(ROOT / "requirements-lock.txt"),
                  runner_sha256=digest(Path(__file__)), source=source_evidence(ROOT))
    return source


def paired_view(plan, rows, baseline, candidate):
    mapping = {baseline: "baseline", candidate: "candidate"}

    def select(records):
        return [{**row, "arm": mapping[row["arm"]]} for row in records if row["arm"] in mapping]

    report = analyze(select(plan), select(rows))
    return {"compared_arms": {"baseline": baseline, "candidate": candidate}, "statistics": report}


def verify(output, *, pilot):
    output.mkdir(parents=True, exist_ok=False)
    plan = public_plan(json.loads(FREEZE.read_text()), pilot)
    write(output / "frozen_public_plan.json", plan)
    rows = []
    for spec in plan["runs"]:
        row = run_one(spec, plan, output)
        rows.append(row)
        write(output / "run_ledger.json", rows)
        print(row["run_id"], row["status"], row["step_calls"], flush=True)
    gates = Counter(row.get("effective_gate_sha256") for row in rows)
    groups = {}
    for row in rows:
        groups.setdefault(row["pair_id"], set()).add(row.get("initial_internal_state_sha256"))

    def receipts_verified(row):
        path = output / row["run_id"] / "controller_receipts.jsonl"
        if not path.is_file() or row.get("receipt_boundary_latched") is not False:
            return False
        receipts = [json.loads(line) for line in path.read_text().splitlines()]
        return (len(receipts) == row["step_calls"] == row.get("guarded_receipts")
                and all(set(receipt) == ReceiptBoundary.RECEIPT_FIELDS for receipt in receipts)
                and [receipt["step_count"] for receipt in receipts] == list(range(1, len(receipts) + 1)))

    checks = {
        "same_gate_all_arms": len(gates) == 1 and None not in gates,
        "identical_initial_states_within_pairs": all(len(values) == 1 and None not in values for values in groups.values()),
        "public_fixture_convergence": all(row["success"] for row in rows),
        "receipt_allowlist_and_no_latch": all(receipts_verified(row) for row in rows if row["arm"].startswith("observer_")),
        "resources_cleared": all(row.get("pending_requests_clear") and row.get("C_resources_clear", True) for row in rows),
    }
    report = {
        "run_count": len(rows), "pair_count": len(groups),
        "step_calls": sum(row["step_calls"] for row in rows),
        "guarded_receipts": sum(row.get("guarded_receipts", 0) for row in rows),
        "effective_gate_sha256": next(iter(gates)) if checks["same_gate_all_arms"] else None,
        "code_commit": plan["source"]["commit"],
        "source_worktree_clean": not plan["source"]["worktree_status"],
        "runner_sha256": plan["runner_sha256"],
        "dependency_lock_sha256": plan["dependency_lock_sha256"],
        "ledger_sha256": digest(output / "run_ledger.json"),
        "plan_sha256": digest(output / "frozen_public_plan.json"),
        "public_fixture_checks_passed": all(checks.values()), "checks": checks,
        "comparisons": [
            paired_view(plan["runs"], rows, "observer_direct", "observer_four"),
            paired_view(plan["runs"], rows, "baseline_P", "observer_four"),
        ],
        "formal_launch_authorized": False, "holdout_read": False, "holdout_executed": False,
    }
    write(output / "summary.json", report)
    if not report["public_fixture_checks_passed"]:
        raise RuntimeError("Public fixture rehearsal failed; consult the retained ledger and report")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="Use one public pair per stratum")
    args = parser.parse_args()
    verify(args.output, pilot=args.pilot)
