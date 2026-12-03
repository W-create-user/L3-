"""Safety properties of the research-only reconciliation proof."""
from itertools import combinations
import unittest

from experiments.verify_balance_recovery import setup
from l3_system.scheduling.balance_recovery import Snapshot, SettledWindow, reconcile_bounded, verify_witness


class MismatchTests(unittest.TestCase):
    def setUp(self):
        self.scheduler, ids = setup("case")
        self.snapshot = Snapshot(ids, 6, (0, 0, 10, 10, 10))
        self.barrier = SettledWindow(ids, 6, True, True)

    def test_proof_replay_minimum_and_identity(self):
        decision = reconcile_bounded(self.scheduler, "case", self.snapshot, now=6, barrier=self.barrier)
        self.assertTrue(decision["witnesses"])
        for proof in decision["witnesses"]:
            self.assertTrue(verify_witness(self.snapshot, self.barrier, proof))
            for size in range(len(proof["channels"])):
                for subset in combinations(range(5), size):
                    self.assertFalse(verify_witness(self.snapshot, self.barrier, dict(proof, channels=list(subset))))
            for key, replacement in (("leases", []), ("tick", 7), ("layout", "isolated"), ("channels", [1, 1])):
                self.assertFalse(verify_witness(self.snapshot, self.barrier, dict(proof, **{key: replacement})))

    def test_no_barrier_no_release(self):
        for fence, empty in ((False, True), (True, False)):
            barrier = SettledWindow(self.snapshot.leases, 6, fence, empty)
            result = reconcile_bounded(self.scheduler, "case", self.snapshot, now=6, barrier=barrier)
            self.assertEqual(result["status"], "unsettled")
            self.assertEqual(len(self.scheduler.active_agent_tasks), 3)

    def test_full_snapshot_contradiction(self):
        impossible = Snapshot(self.snapshot.leases, 6, (99, 99, 99, 99, 99))
        result = reconcile_bounded(self.scheduler, "case", impossible, now=6, barrier=self.barrier)
        self.assertEqual(result["status"], "contradiction")
        self.assertFalse(result["witnesses"])
        self.assertEqual(len(self.scheduler.active_agent_tasks), 3)
