import unittest

from l3_system.monitoring.energy_metrics import audit_paired_energy


class PairedEnergyTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            {"run_id": "one", "pair_id": "p1", "arm": "single_agent", "step_calls": 2,
             "success": True, "trace_sha256": "c" * 64},
            {"run_id": "four", "pair_id": "p1", "arm": "four_agent", "step_calls": 2,
             "success": True, "trace_sha256": "d" * 64},
            {"run_id": "absent", "pair_id": "p1", "arm": "traditional_controller", "step_calls": 0, "success": False},
        ]
        self.record = {
            "schema_version": "D24IntervalPower/1.1", "plan_sha256": "a" * 64,
            "run_report_sha256": "e" * 64, "power_unit": "kW",
            "trace_sha256_by_run": {"one": "c" * 64, "four": "d" * 64},
            "source": {"kind": "validated_simulation_model", "reference": "test fixture",
                       "scope": "same mocked subsystem for every arm", "sha256": "b" * 64},
            "intervals": [
                {"run_id": run, "step": step, "mean_kw": power}
                for run, step, power in (("one", 1, 10), ("one", 2, 10), ("four", 1, 8), ("four", 2, 6))
            ],
        }

    def audit(self):
        return audit_paired_energy(self.record, self.runs, plan_sha256="a" * 64,
                                   run_report_sha256="e" * 64, sampling_period_min=30)

    def test_energy_uses_native_intervals_and_preserves_pair_coverage(self):
        result = self.audit()
        self.assertEqual(result["by_run_kwh"], {"one": 10, "four": 7, "absent": None})
        paired = result["successful_pairs_vs_baselines"]
        self.assertEqual(paired["traditional_controller"]["paired_successes"], 0)
        self.assertIsNone(paired["traditional_controller"]["relative_reduction"])
        self.assertEqual(paired["single_agent"]["paired_successes"], 1)
        self.assertAlmostEqual(paired["single_agent"]["relative_reduction"], .3)

    def test_wrong_plan_unverified_source_and_incomplete_coverage_fail(self):
        interval = self.record["intervals"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.audit()
        self.record["intervals"].append(interval)
        self.record["intervals"].append(interval.copy())
        with self.assertRaisesRegex(ValueError, "duplicated"):
            self.audit()
        self.record["intervals"].pop()
        self.record["source"]["reference"] = ""
        with self.assertRaisesRegex(ValueError, "source"):
            self.audit()
        self.record["plan_sha256"] = "x" * 64
        with self.assertRaisesRegex(ValueError, "frozen plan"):
            self.audit()


    def test_power_from_another_execution_or_trace_is_rejected(self):
        self.record["run_report_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "exact native run report"):
            self.audit()
        self.record["run_report_sha256"] = "e" * 64
        self.record["trace_sha256_by_run"]["four"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "native trace SHA-256"):
            self.audit()
        self.record["trace_sha256_by_run"]["four"] = "d" * 64
        self.runs[1]["unverified_step_calls"] = 1
        with self.assertRaisesRegex(ValueError, "verified complete"):
            self.audit()
        self.runs[1]["unverified_step_calls"] = 0
        self.runs[1]["complete_power_intervals"] = 1
        with self.assertRaisesRegex(ValueError, "verified complete"):
            self.audit()
