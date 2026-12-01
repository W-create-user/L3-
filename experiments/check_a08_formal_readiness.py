"""Audit A08 prerequisites without opening or executing the private D07 holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_PATH = "configs/research/a08_mab_joint_freeze_candidate_20261126.json"
DECISION_PATH = "configs/research/a08_mab_acceptance_decision_20261126.json"
JOINT_REQUEST_PATH = "evidence/d_b26_review_20261126/joint_freeze_request.json"
D_FREEZE_PATH = "evidence/d_closeout_20261125/freeze_proposal.json"
D07_RUNNER_PATH = "deliverables/D07/scripts/run_mab_paired.py"
B08_RUNNER_PATH = "experiments/run_b08_development.py"


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def commit_exists(sha):
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        return False
    return subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode == 0


def audit():
    candidate = read_json(CANDIDATE_PATH)
    decision = read_json(DECISION_PATH)
    joint = read_json(JOINT_REQUEST_PATH)
    d_freeze = read_json(D_FREEZE_PATH)
    blockers = []
    notes = []

    def block(code, detail):
        blockers.append({"code": code, "detail": detail})

    source_checks = {}
    for owner, key in (
        ("A_C", "A_C_source_sha256"),
        ("B", "B_source_sha256"),
        ("D", "D_source_sha256"),
    ):
        expected = candidate["components"].get(key, {})
        owner_checks = {}
        for relative, expected_sha in expected.items():
            path = ROOT / relative
            actual = sha256_file(path) if path.is_file() else None
            owner_checks[relative] = {
                "expected_sha256": expected_sha,
                "actual_sha256": actual,
                "matches": actual == expected_sha,
            }
            if actual != expected_sha:
                block(
                    f"{owner}_source_hash_mismatch",
                    f"{relative}: expected {expected_sha}, current {actual}",
                )
        source_checks[owner] = owner_checks

    commit_checks = {}
    for owner, key in (
        ("A_C", "A_C_source_commit"),
        ("B", "B_source_commit"),
        ("D_review", "D_review_commit"),
    ):
        sha = candidate["components"].get(key)
        exists = commit_exists(sha)
        commit_checks[owner] = {"sha": sha, "exists_in_repository": exists}
        if not exists:
            block("source_commit_unavailable", f"{owner} source commit is unavailable: {sha}")

    if candidate.get("formal_launch_authorized") is not True:
        block("formal_launch_not_authorized", "A08 joint candidate explicitly sets formal_launch_authorized=false")
    if decision.get("formal_launch_authorized") is not True:
        block("A_decision_not_authorized", "A08 acceptance decision explicitly sets formal_launch_authorized=false")
    if decision.get("joint_freeze_status") != "jointly_frozen":
        block("joint_freeze_pending", f"Acceptance decision status is {decision.get('joint_freeze_status')}")

    signoffs = candidate.get("joint_signoffs", {})
    missing_signoffs = [role for role in ("A", "B", "C", "D") if not signoffs.get(role)]
    if missing_signoffs:
        block("joint_signoffs_missing", "Missing candidate sign-offs: " + ", ".join(missing_signoffs))
    joint_confirmations = [
        role for role in ("A_confirmation", "B_confirmation", "C_confirmation")
        if not joint.get(role)
    ]
    if joint_confirmations or joint.get("jointly_frozen") is not True:
        block("joint_freeze_request_unconfirmed", "Joint freeze request has missing A/B/C confirmations or jointly_frozen=false")
    if joint.get("formal_launch_authorized") is not True:
        block("joint_request_launch_not_authorized", "D joint-freeze request explicitly sets formal_launch_authorized=false")

    holdout = candidate.get("holdout", {})
    if holdout.get("account_isolation_verified") is not True:
        block("holdout_access_isolation_unverified", "Separate custodian/runner account isolation is not verified")
    if holdout.get("executed") is not True:
        block("formal_holdout_not_executed", "The committed new holdout has not been executed")
    if not holdout.get("commitment_sha256") or holdout.get("commitment_sha256") != joint.get("private_list_sha256"):
        block("holdout_commitment_mismatch", "Candidate commitment does not match the D joint-freeze commitment")

    formal_runner = candidate.get("formal_runner", {})
    missing_runner_fields = [
        field for field in (
            "integrated_commit", "runner_sha256", "dependency_lock_sha256",
            "public_fixture_end_to_end_validation",
        ) if not formal_runner.get(field)
    ]
    if missing_runner_fields:
        block("formal_runner_identity_missing", "Missing formal runner fields: " + ", ".join(missing_runner_fields))
    if not candidate.get("gate", {}).get("effective_primary_config_sha256"):
        block("effective_gate_config_hash_missing", "Effective primary D gate configuration hash is null")

    if d_freeze.get("formal_blind_launch_authorized") is not True:
        block("D07_blind_launch_not_authorized", "D closeout states formal_blind_launch_authorized=false")
    if d_freeze.get("new_D07_holdout_seed_group_frozen") is not True:
        block("D07_holdout_group_not_frozen", "D closeout states new_D07_holdout_seed_group_frozen=false")
    if d_freeze.get("B08_full_training_authorized") is not True:
        block("B08_full_training_not_authorized", "D closeout states B08_full_training_authorized=false")

    d07_source = (ROOT / D07_RUNNER_PATH).read_text(encoding="utf-8")
    if "range(26001,26011)" in d07_source and "range(26021,26031)" in d07_source:
        block("D07_runner_uses_disclosed_development_seeds", "Current D07 paired runner enumerates the old disclosed 26001-26030 development seeds; it is not bound to the committed new holdout")
    b08_source = (ROOT / B08_RUNNER_PATH).read_text(encoding="utf-8")
    if "development-only" in b08_source.lower() and "not a blind holdout launch" in b08_source.lower():
        notes.append("B08 runner is explicitly development-only; do not treat its output as formal blind-test evidence")

    tracked_b08_ledgers = [
        str(path.relative_to(ROOT))
        for path in (ROOT / "evidence").glob("**/run_ledger.json")
        if "b08" in str(path).lower()
    ]
    if not tracked_b08_ledgers:
        notes.append("No B08 run_ledger.json is committed under evidence/b08*; development output must be supplied and audited before claiming B08 development closure")

    c08_readme = (ROOT / "deliverables/C08/README.md").read_text(encoding="utf-8")
    if "逻辑资源模型" in c08_readme and "真实工艺产能" in c08_readme:
        notes.append("C08's 90-run/1,260-task result is a logical-resource simulation; it is not evidence of mAb physical-resource capacity or 20% process efficiency")

    current_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    return {
        "schema_version": "A08ReadinessAudit/1.0",
        "candidate_id": candidate.get("protocol"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": current_commit,
        "readiness_status": "blocked" if blockers else "awaiting_joint_signoff",
        "formal_launch_attempted": False,
        "private_holdout_seed_list_accessed": False,
        "blockers": blockers,
        "notes": notes,
        "source_hash_checks": source_checks,
        "source_commit_checks": commit_checks,
        "candidate_signoffs": signoffs,
        "joint_request_signoffs": {
            key: joint.get(key)
            for key in ("A_confirmation", "B_confirmation", "C_confirmation", "jointly_frozen", "formal_launch_authorized")
        },
        "holdout_status": {
            "commitment_sha256": holdout.get("commitment_sha256"),
            "account_isolation_verified": holdout.get("account_isolation_verified"),
            "executed": holdout.get("executed"),
            "custodian_and_runner": holdout.get("custodian_and_runner"),
        },
        "formal_runner": formal_runner,
        "development_only": {
            "D07_runner_path": D07_RUNNER_PATH,
            "B08_runner_path": B08_RUNNER_PATH,
            "tracked_B08_ledgers": tracked_b08_ledgers,
        },
        "launch_guard": "Do not execute deliverables/D07/scripts/run_mab_paired.py or a B08 formal run unless all source hashes, runner/dependency hashes, A/B/C/D sign-offs, holdout isolation, and explicit formal launch authorization have been verified.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-only", action="store_true",
                        help="Write a blocked readiness report without failing CI; does not authorize launch")
    args = parser.parse_args(argv)
    report = audit()
    canonical = json.dumps(
        report, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    report["report_sha256"] = digest
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "readiness.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output / "readiness.sha256").write_text(
        digest + "  readiness.json\n", encoding="utf-8"
    )
    print(json.dumps({
        "candidate_id": report["candidate_id"],
        "readiness_status": report["readiness_status"],
        "blocker_count": len(report["blockers"]),
        "blockers": [item["code"] for item in report["blockers"]],
        "report_sha256": digest,
        "formal_launch_attempted": False,
        "private_holdout_seed_list_accessed": False,
    }, ensure_ascii=False, indent=2))
    return 0 if args.report_only or report["readiness_status"] != "blocked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
