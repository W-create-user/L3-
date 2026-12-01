"""A08 readiness gate tests: report blockers without touching the private holdout."""
import unittest

from experiments.check_a08_formal_readiness import audit


class A08ReadinessGateTests(unittest.TestCase):
    def test_formal_launch_remains_blocked_and_private_holdout_is_not_opened(self):
        report = audit()
        codes = {item["code"] for item in report["blockers"]}
        self.assertEqual(report["readiness_status"], "blocked")
        self.assertFalse(report["formal_launch_attempted"])
        self.assertFalse(report["private_holdout_seed_list_accessed"])
        self.assertIn("formal_launch_not_authorized", codes)
        self.assertIn("joint_request_launch_not_authorized", codes)
        self.assertIn("joint_signoffs_missing", codes)
        self.assertIn("holdout_access_isolation_unverified", codes)
        self.assertIn("formal_holdout_not_executed", codes)
        self.assertIn("formal_runner_identity_missing", codes)
        self.assertIn("D07_runner_uses_disclosed_development_seeds", codes)
        self.assertIn("B08_full_training_not_authorized", codes)

    def test_a05_a06_main_runtime_changes_invalidate_old_joint_freeze_hashes(self):
        report = audit()
        checks = report["source_hash_checks"]["A_C"]
        self.assertFalse(checks["l3_system/main.py"]["matches"])
        self.assertFalse(checks["l3_system/runtime.py"]["matches"])
        self.assertIn(
            "A_C_source_hash_mismatch",
            {item["code"] for item in report["blockers"]},
        )

    def test_readiness_report_does_not_promote_c08_logical_resource_metrics(self):
        report = audit()
        self.assertTrue(any(
            "C08's 90-run/1,260-task result is a logical-resource simulation"
            in note
            for note in report["notes"]
        ))


if __name__ == "__main__":
    unittest.main()
