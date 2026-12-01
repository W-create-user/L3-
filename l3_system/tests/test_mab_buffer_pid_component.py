import unittest
from types import SimpleNamespace

import numpy as np

from l3_system.execution.base_adapter import ActionCoordinates
from l3_system.execution.controllers.policies import BufferLevelPID


CONFIG = {
    "setpoint_dm": 15.0,
    "kp_L_min_per_dm": 0.2777777777777778,
    "ki_L_min_per_dm_min": 0.0000462962962962963,
    "kd_L_min_min_per_dm": 0.0,
    "sampling_period_min": 60.0,
}


class FakeMAbAdapter:
    def __init__(self):
        scale = np.array([50., 50., 50., 50., 2000., 2000., 50., 50., 1.])
        low = np.zeros(9)
        high = np.ones(9)
        self.action_space = SimpleNamespace(
            shape=(9,), low=low, high=high, dtype=np.dtype(float)
        )
        obs_low = np.zeros(1970)
        obs_high = np.full(1970, 100.0)
        self.observation_space = SimpleNamespace(
            shape=(1970,), low=obs_low, high=obs_high
        )
        self.metadata = {
            "environment_id": "MAbEnvGym",
            "sampling_period": {"value": 60.0, "unit": "min"},
        }
        self._xscale = np.ones(1970)
        self._env = SimpleNamespace(steady_actions=np.full(9, 0.5))
        self.action_coordinates = ActionCoordinates(low, high, scale, np.zeros(9))

    def validate_action(self, action):
        value = np.asarray(action, dtype=float)
        if value.shape != (9,) or not np.isfinite(value).all():
            raise ValueError("invalid action")
        if np.any(value < self.action_space.low) or np.any(value > self.action_space.high):
            raise ValueError("action outside model bounds")
        return value


class BufferLevelPIDComponentTests(unittest.TestCase):
    def test_local_component_proposal_matches_full_policy_action_index(self):
        local_adapter = FakeMAbAdapter()
        local_policy = BufferLevelPID(local_adapter, CONFIG)
        component = local_policy.predict_component(np.array([15.3]))
        self.assertEqual(component.shape, (1,))
        self.assertTrue(np.isfinite(component).all())
        self.assertGreater(component[0], 0.5)
        local_policy.commit(False)

        full_adapter = FakeMAbAdapter()
        full_policy = BufferLevelPID(full_adapter, CONFIG)
        observation = np.zeros(1970)
        observation[17] = 15.3
        full_action = full_policy.predict(observation, full_adapter.action_space)
        self.assertAlmostEqual(float(component[0]), float(full_action[7]), places=12)
        self.assertEqual(full_action.shape, (9,))
        full_policy.commit(False)

    def test_local_policy_rejects_nonlocal_or_invalid_observation(self):
        policy = BufferLevelPID(FakeMAbAdapter(), CONFIG)
        for observation in (np.zeros(1970), np.array([np.nan]), np.array([1.0, 2.0])):
            with self.assertRaises(ValueError):
                policy.predict_component(observation)
        self.assertIsNone(policy._pending)

    def test_commit_changes_integral_only_after_execution(self):
        policy = BufferLevelPID(FakeMAbAdapter(), CONFIG)
        policy.predict_component(np.array([15.3]))
        policy.commit(False)
        self.assertEqual(policy.integral, 0.0)
        self.assertIsNone(policy.previous_error)
        policy.predict_component(np.array([15.3]))
        policy.commit(True)
        self.assertAlmostEqual(policy.integral, 18.0)
        self.assertAlmostEqual(policy.previous_error, 0.3)


if __name__ == "__main__":
    unittest.main()
