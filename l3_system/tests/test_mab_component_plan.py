import json
import unittest
from pathlib import Path

from l3_system.decision_agent import DecisionAgent

ROOT = Path(__file__).resolve().parents[2]


class MAbComponentPlanTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(
            (ROOT / "configs/training/mab_action_partitions.draft.json").read_text(encoding="utf-8")
        )

    def test_decision_agent_creates_parent_and_partition_bound_subtasks(self):
        plan = DecisionAgent().create_mab_component_plan(self.config)
        parent = plan["parent_task"]
        tasks = plan["component_tasks"]
        self.assertEqual(parent["task_type"], "mab_joint_cycle")
        self.assertEqual(parent["constraints"]["environment"], "MAbEnvGym")
        self.assertFalse(parent["constraints"]["training_enabled"])
        self.assertEqual(len(parent["subtasks"]), 3)
        self.assertEqual(len(tasks), 3)
        self.assertEqual(
            {row["constraints"]["actor_id"] for row in tasks},
            {"upstream", "buffer", "capture"},
        )
        self.assertEqual({row["task_id"] for row in tasks}, {parent["task_id"]})
        self.assertEqual(
            {row["subtask_id"] for row in tasks},
            {row["subtask_id"] for row in parent["subtasks"]},
        )
        self.assertEqual(
            sorted(i for row in tasks for i in row["constraints"]["action_indices"]),
            list(range(9)),
        )

    def test_invalid_overlapping_or_incomplete_partitions_are_rejected(self):
        decision = DecisionAgent()
        overlapping = json.loads(json.dumps(self.config))
        overlapping["partitions"][1]["action_indices"] = [6, 7]
        with self.assertRaises(ValueError):
            decision.create_mab_component_plan(overlapping)
        incomplete = json.loads(json.dumps(self.config))
        incomplete["partitions"][2]["action_indices"] = []
        with self.assertRaises(ValueError):
            decision.create_mab_component_plan(incomplete)

    def test_unknown_environment_and_duplicate_actor_are_rejected(self):
        decision = DecisionAgent()
        wrong_env = json.loads(json.dumps(self.config))
        wrong_env["environment_id"] = "AtropineEnvGym"
        with self.assertRaises(ValueError):
            decision.create_mab_component_plan(wrong_env)
        duplicate = json.loads(json.dumps(self.config))
        duplicate["partitions"][1]["actor_id"] = "upstream"
        with self.assertRaises(ValueError):
            decision.create_mab_component_plan(duplicate)


if __name__ == "__main__":
    unittest.main()
