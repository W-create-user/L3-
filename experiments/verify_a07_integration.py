"""Run the A07 cross-module fault matrix and emit machine-readable evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import traceback
import unittest
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEST_CLASSES = (
    ("l3_system.tests.test_live_orchestration_contracts", "LiveOrchestrationContractTests"),
    ("l3_system.tests.test_failure_paths", "FailurePathTests"),
    ("l3_system.tests.test_a23_integration", "LocalFaultMatrix"),
    ("l3_system.tests.test_a_goal_runtime", "NumericGoalRuntimeTests"),
    ("l3_system.tests.test_a05_agent_message_lifecycle", "A05AgentMessageLifecycleTests"),
    ("l3_system.tests.test_a06_console_status", "A06ConsoleStatusTests"),
    ("l3_system.tests.test_a07_integration_freeze", "A07IntegrationFreezeTests"),
)

REQUIRED_CASES = {
    "normal_control_cycle": "A07IntegrationFreezeTests.test_normal_cycle_cross_checks_request_state_and_single_step",
    "dependency_blocked": "LocalFaultMatrix.test_missing_prerequisite_prevents_offer_or_step",
    "D_preflight_rejection": "LiveOrchestrationContractTests.test_real_D_preflight_reject_blocks_before_B_step",
    "late_or_stale_message": "LocalFaultMatrix.test_old_bid_reply_is_not_used_for_the_next_subtask",
    "worker_disconnect": "LocalFaultMatrix.test_worker_disconnect_cancels_prepared_request",
    "environment_exception": "FailurePathTests.test_environment_exception_releases_executor_lock",
    "takeover_recovery": "LocalFaultMatrix.test_pause_and_confirm_resume_are_audited_without_step",
    "unknown_execution_no_retry": "LocalFaultMatrix.test_unknown_dispatch_does_not_retry_even_without_step_counter",
    "request_state_step_cross_check": "A07IntegrationFreezeTests.test_normal_cycle_cross_checks_request_state_and_single_step",
    "D_rejection_zero_step_cross_check": "A07IntegrationFreezeTests.test_d_rejection_cross_checks_request_and_zero_step",
    "A06_console_integration": "A06ConsoleStatusTests.test_console_cycle_routes_messages_and_exposes_read_only_evidence",
}
ZMQ_CASE = "A05AgentMessageLifecycleTests.test_zmq_backend_routes_complete_lifecycle_and_steps_once"


class EvidenceResult(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.records = []
        self.current = None

    def startTest(self, test):
        self.current = test.id()
        super().startTest(test)

    def addSuccess(self, test):
        self.records.append({"test": test.id(), "status": "passed"})
        super().addSuccess(test)

    def addFailure(self, test, err):
        self.records.append({
            "test": test.id(), "status": "failed",
            "detail": "".join(traceback.format_exception(*err)),
        })
        super().addFailure(test, err)

    def addError(self, test, err):
        self.records.append({
            "test": test.id(), "status": "error",
            "detail": "".join(traceback.format_exception(*err)),
        })
        super().addError(test, err)

    def addSkip(self, test, reason):
        self.records.append({"test": test.id(), "status": "skipped", "detail": reason})
        super().addSkip(test, reason)

    def addExpectedFailure(self, test, err):
        self.records.append({"test": test.id(), "status": "expected_failure"})
        super().addExpectedFailure(test, err)

    def addUnexpectedSuccess(self, test):
        self.records.append({"test": test.id(), "status": "unexpected_success"})
        super().addUnexpectedSuccess(test)

    def addSubTest(self, test, subtest, err):
        if err is not None:
            self.records.append({
                "test": test.id(),
                "subtest": str(subtest),
                "status": "subtest_failure",
                "detail": "".join(traceback.format_exception(*err)),
            })
        super().addSubTest(test, subtest, err)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_suite():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for module_name, class_name in TEST_CLASSES:
        module = __import__(module_name, fromlist=[class_name])
        test_case = getattr(module, class_name)
        suite.addTests(loader.loadTestsFromTestCase(test_case))
    return suite


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--require-zmq", action="store_true")
    args = parser.parse_args(argv)

    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("source_commit") != source_commit:
        raise SystemExit("Freeze manifest commit does not match the tested source commit")

    result = EvidenceResult()
    load_suite().run(result)
    records = sorted(result.records, key=lambda item: item["test"])
    by_suffix = {
        record["test"].split(".")[-2] + "." + record["test"].split(".")[-1]: record["status"]
        for record in records
    }
    coverage = {
        scenario: next(
            (record["status"] for record in records if record["test"].endswith(test_suffix)),
            "missing",
        )
        for scenario, test_suffix in REQUIRED_CASES.items()
    }
    zmq_status = next(
        (record["status"] for record in records if record["test"].endswith(ZMQ_CASE)),
        "missing",
    )
    failures = len(result.failures)
    errors = len(result.errors)
    unexpected = len(result.unexpectedSuccesses)
    missing = [name for name, status in coverage.items() if status != "passed"]
    if args.require_zmq and zmq_status != "passed":
        missing.append("ZeroMQ end-to-end message transport")
    passed = failures == 0 and errors == 0 and unexpected == 0 and not missing

    report = {
        "candidate_id": manifest.get("candidate_id"),
        "source_commit": source_commit,
        "source_base_commit": manifest.get("source_base_commit"),
        "source_branch_commit": manifest.get("source_branch_commit"),
        "source_commit_parents": manifest.get("source_commit_parents", []),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "suite_count": result.testsRun,
        "passed": sum(record["status"] == "passed" for record in records),
        "failed": failures,
        "errors": errors,
        "skipped": len(result.skipped),
        "unexpected_successes": unexpected,
        "required_scenario_coverage": coverage,
        "zmq_end_to_end_status": zmq_status,
        "all_required_scenarios_passed": not missing,
        "result": "passed" if passed else "blocked",
        "test_results": records,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    canonical = json.dumps(
        report, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest = sha256(canonical)
    report["report_sha256"] = digest
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output / "report.sha256").write_text(digest + "  report.json\n", encoding="utf-8")
    summary = {
        key: report[key]
        for key in (
            "candidate_id", "source_commit", "suite_count", "passed", "failed",
            "errors", "skipped", "required_scenario_coverage",
            "zmq_end_to_end_status", "result", "report_sha256",
        )
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
