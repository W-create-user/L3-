"""Synthetic fault regressions; not production performance evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent
from l3_system.planning.goal_runtime import run_numeric_goal
from l3_system.runtime import MultiAgentSystem
from l3_system.tests.test_live_orchestration_contracts import FakeAdapter, FakeBox


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.adapter = FakeAdapter()
        self.monitor = MonitoringAgent(self.adapter.action_space, self.adapter.observation_space)
        self.executor = ExecutionAgent(self.adapter, log_path=Path(self.temp.name) / 'B.jsonl')
        self.system = MultiAgentSystem(executor=self.executor, monitor=self.monitor, max_action_regenerations=2)

    def test_process_rejection_never_automatically_regenerates(self):
        original = self.monitor.check_request
        def fence(*args):
            return {**original(*args), 'decision': 'reject', 'rule_id': 'R-03-CONTEXT',
                    'reason': 'context missing', 'risk_level': 3}
        with patch.object(self.monitor, 'check_request', side_effect=fence):
            result = self.system.run_cycle(action_generator=lambda *_: [0] * 4)
        self.assertEqual(len(self.system.history), 1)
        self.assertEqual(result['summary']['system_state'], 'takeover_requested')
        self.assertEqual(self.adapter.step_calls, 0)

    def test_final_review_rejection_keeps_its_actual_rule(self):
        original = self.monitor.check_request
        calls = []
        def late(*args):
            review = original(*args); calls.append(review)
            if len(calls) == 2:
                review.update(decision='reject', rule_id='R-03-CONTEXT', reason='stale state')
            return review
        with patch.object(self.monitor, 'check_request', side_effect=late):
            result = self.system.run_cycle(action_generator=lambda *_: [0] * 4)
        self.assertEqual(len(self.system.history), 1)
        self.assertEqual(result['summary']['failure_classification']['rule_id'], 'R-03-CONTEXT')
        self.assertEqual(self.adapter.step_calls, 0)

    def test_unknown_receipt_cannot_resume_via_lower_level_api(self):
        execute = self.executor.execute_action
        def wrong_receipt(*args):
            return {**execute(*args), 'request_id': 'wrong-request'}
        with patch.object(self.executor, 'execute_action', side_effect=wrong_receipt):
            self.system.run_cycle()
        self.assertEqual(self.adapter.step_calls, 1)
        with self.assertRaisesRegex(RuntimeError, 'Uncertain execution'):
            self.system.resume(operator='tester', reason='acknowledgement is not reconciliation')
        self.assertEqual(self.system.state, 'takeover_requested')

    def test_clipped_observation_cannot_falsely_satisfy_goal(self):
        root = Path(__file__).resolve().parents[2] / 'configs/goals'
        goal = json.loads((root / 'atropine_goal_regression.json').read_text())
        registry = json.loads((root / 'atropine_model_registry.json').read_text())
        goal['target_range'] = {'lower': .01, 'upper': .04}
        step = self.adapter.step
        def clipped(action):
            result = step(action); truth = list(result['observation']); truth[6] = 0.
            return {**result, 'raw_preclip_observation': truth}
        with patch.object(self.adapter, 'step', side_effect=clipped):
            result = run_numeric_goal(self.system, goal, registry,
                                      environment='AtropineEnvGym', policy=lambda *_: [0] * 4)
        self.assertEqual(result['summary']['status'], 'failed')
        self.assertTrue(all(s['observation'][6] == 0 for s in result['samples']))

    def test_invalid_preclip_state_blocks_post_execution(self):
        step = self.adapter.step
        def invalid(action):
            return {**step(action), 'raw_preclip_observation': [0.] * 2}
        with patch.object(self.adapter, 'step', side_effect=invalid):
            result = self.system.run_cycle()
        self.assertEqual(result['summary']['failure_reason'], 'invalid_post_execution_observation')
        self.assertEqual(self.system.state, 'takeover_requested')
        self.assertEqual(self.adapter.step_calls, 1)

    def mab_fixture(self):
        self.adapter.metadata = {'environment_id': 'MAbEnvGym', 'episode_id': 'fixture-1',
            'sampling_period': {'value': 60, 'unit': 'min'},
            'observation_coordinate': 'physical_divided_by_xscale',
            'action_coordinate': 'physical_divided_by_uscale'}
        self.adapter.observation_space = FakeBox([0.] * 1970, [20.] * 1970)
        self.adapter.action_space = FakeBox([0.] * 9, [1.] * 9)
        self.adapter._xscale = np.ones(1970) * 3
        self.adapter._obs = np.ones(1970) * 5
        self.adapter._env = SimpleNamespace(steady_actions=np.ones(9) * .5)
        self.adapter.action_coordinates = SimpleNamespace(
            to_physical=lambda x: np.asarray(x), from_physical=lambda x: np.asarray(x))
        root = Path(__file__).resolve().parents[2] / 'configs/goals'
        return (json.loads((root / 'mab_public_buffer_goal.json').read_text()),
                json.loads((root / 'mab_public_buffer_registry.json').read_text()))

    def test_model_fence_is_bound_to_live_episode_and_raw_state(self):
        from l3_system.integration import build_monitor
        self.mab_fixture(); monitor = build_monitor(self.adapter)
        self.assertTrue(monitor.check_observation(self.adapter._obs)['approved'])
        bad = self.adapter._obs.copy(); bad[17] = 21
        self.assertFalse(monitor.check_observation(bad)['approved'])
        self.adapter.metadata['episode_id'] = 'fixture-2'
        self.assertEqual(monitor.process_context_provider()['episode_id'], 'fixture-2')

    def test_wrong_environment_rules_fail_before_any_step(self):
        from l3_system.integration import build_monitor
        self.mab_fixture(); root = Path(__file__).resolve().parents[2]
        with self.assertRaisesRegex(ValueError, 'different environment'):
            build_monitor(self.adapter, rules_path=root / 'configs/safety/atropine.disabled.json')
        self.assertEqual(self.adapter.step_calls, 0)

    def test_buffer_controller_tracks_revised_target(self):
        from l3_system.integration import build_goal_policy
        goal, registry = self.mab_fixture()
        first = build_goal_policy(self.adapter, goal, registry, 'buffer-p')
        action1 = first.predict(self.adapter._obs, self.adapter.action_space); first.commit(False)
        goal['target_range'] = {'lower': 14.85, 'upper': 14.95}
        revised = build_goal_policy(self.adapter, goal, registry, 'buffer-p')
        action2 = revised.predict(self.adapter._obs, self.adapter.action_space)
        self.assertGreater(action2[7], action1[7]); self.assertEqual(self.adapter.step_calls, 0)

    def test_controller_rejects_other_goal_variable(self):
        from l3_system.integration import build_goal_policy
        goal, registry = self.mab_fixture(); registry['variables']['buffer_height']['index'] = 16
        with self.assertRaisesRegex(ValueError, 'index 17'):
            build_goal_policy(self.adapter, goal, registry, 'buffer-p')

    def test_experimental_rule_requires_explicit_opt_in(self):
        from l3_system.integration import build_monitor
        self.adapter.metadata = {'environment_id': 'AtropineEnvGym', 'episode_id': 'test',
            'observation_coordinate': 'model_observation_normalize_false', 'action_coordinate': 'delta_from_USS'}
        path = Path(__file__).resolve().parents[2] / 'configs/safety/atropine_experiment_20261116.json'
        with self.assertRaisesRegex(ValueError, 'allow_experimental'):
            build_monitor(self.adapter, rules_path=path)
        monitor = build_monitor(self.adapter, rules_path=path, allow_experimental=True)
        self.adapter._obs[5:7] = [1., 2.]
        self.assertFalse(monitor.check_observation(self.adapter._obs)['approved'])


if __name__ == '__main__':
    unittest.main()
