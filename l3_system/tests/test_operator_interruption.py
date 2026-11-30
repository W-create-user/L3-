"""Concurrency and cancellation regressions using explicitly synthetic state."""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent
from l3_system.planning.goal_runtime import run_numeric_goal
from l3_system.runtime import MultiAgentSystem
from l3_system.tests.test_live_orchestration_contracts import FakeAdapter
from l3_system.ui.app import create_app


class OperatorInterruptionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.adapter = FakeAdapter()
        self.system = MultiAgentSystem(
            executor=ExecutionAgent(self.adapter, log_path=self.path / 'B.jsonl'),
            monitor=MonitoringAgent(self.adapter.action_space, self.adapter.observation_space),
            event_path=self.path / 'events.jsonl')
        root = Path(__file__).resolve().parents[2] / 'configs/goals'
        self.registry = json.loads((root / 'atropine_model_registry.json').read_text())
        self.goal = json.loads((root / 'atropine_goal_regression.json').read_text())
        self.goal['target_range'] = {'lower': .01, 'upper': .04}

    def test_pause_before_planning_executes_nothing(self):
        result = run_numeric_goal(self.system, self.goal, self.registry,
                                  environment='AtropineEnvGym', stop_requested=lambda: True)
        self.assertEqual(result['summary']['reason'], 'operator_requested_pause')
        self.assertEqual(self.system.state, 'takeover_requested')
        self.assertEqual(self.adapter.step_calls, 0)

    def test_pause_after_candidate_cancels_request_and_policy_proposal(self):
        from unittest.mock import Mock
        stop = Event()
        policy = Mock()
        def predict(*_):
            stop.set()
            return [0] * 4
        policy.predict.side_effect = predict
        result = run_numeric_goal(self.system, self.goal, self.registry,
                                  environment='AtropineEnvGym', stop_requested=stop.is_set,
                                  policy=policy)
        self.assertEqual(result['summary']['reason'], 'operator_requested_pause')
        self.assertEqual(self.adapter.step_calls, 0)
        self.assertFalse(self.system.executor._pending)
        self.assertFalse(self.system.scheduler.active_agent_tasks)
        policy.commit.assert_called_once_with(False)

    def test_http_pause_while_step_is_inflight_and_no_second_dispatch(self):
        app = create_app(self.system, environment='AtropineEnvGym', goal=self.goal,
                         registry=self.registry, background=True, separate_confirmation=True)
        client = app.test_client()
        entered, release = Event(), Event()
        original = self.adapter.step
        def step(action):
            entered.set()
            if not release.wait(5):
                raise RuntimeError('test synchronization timeout')
            return original(action)
        def form():
            page = client.get('/')
            self.assertEqual(page.status_code, 200)
            return dict(re.findall(r'name="(token|revision)" value="([^"]+)"', page.get_data(as_text=True)))
        def post(operation, **kwargs):
            return client.post('/' + operation, data={**form(), 'operator': 'test',
                'reason': 'synthetic concurrent pause', **kwargs})
        with patch.object(self.adapter, 'step', side_effect=step):
            self.assertEqual(post('cycle').status_code, 303)
            thread = app.extensions['l3_background']['thread']
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(post('cycle').status_code, 409)
                self.assertEqual(post('resume', reset='yes').status_code, 409)
                self.assertEqual(post('pause', token='invalid').status_code, 403)
                self.assertEqual(post('pause', operator='').status_code, 400)
                old_form = form()
                self.assertEqual(post('pause').status_code, 303)
                self.assertEqual(client.post('/pause', data={**old_form, 'operator': 'test',
                    'reason': 'duplicate'}).status_code, 409)
                self.assertTrue((self.path / 'operator_commands.jsonl').exists())
                self.assertTrue(thread.is_alive())
            finally:
                release.set()
                thread.join(5)
            self.assertFalse(thread.is_alive())
        self.assertEqual(self.adapter.step_calls, 1)
        self.assertEqual(self.system.state, 'takeover_requested')
        self.assertFalse(self.system.executor._pending)
        self.assertFalse(self.system.scheduler.active_agent_tasks)
        self.assertEqual(self.system.transitions[-1]['reason'], 'operator_pause_applied')
        records = list((self.path / 'console_runs').glob('*.json'))
        self.assertEqual(len(records), 1)
        receipt = json.loads(records[0].read_text())
        self.assertEqual(receipt['result']['summary']['reason'], 'operator_requested_pause')
        self.assertEqual(receipt['system_state'], 'takeover_requested')
        self.assertEqual(post('resume', reset='yes').status_code, 409)
        self.assertEqual(post('confirm').status_code, 303)

    def test_background_error_is_visible_and_requests_takeover(self):
        app = create_app(self.system, environment='AtropineEnvGym', background=True)
        client = app.test_client()
        form = dict(re.findall(r'name="(token|revision)" value="([^"]+)"', client.get('/').text))
        with patch.object(self.system, 'run_cycle', side_effect=RuntimeError('test failure')):
            self.assertEqual(client.post('/cycle', data=form).status_code, 303)
            app.extensions['l3_background']['thread'].join(5)
        self.assertEqual(self.system.state, 'takeover_requested')
        self.assertIn('RuntimeError', client.get('/').text)

    def test_dispatcher_preserves_main_thread_and_completes_receipt(self):
        from threading import Thread, current_thread, main_thread
        from l3_system.ui.dispatch import MainThreadDispatcher
        dispatcher = MainThreadDispatcher()
        called, errors = [], []
        receipt = dispatcher.submit(lambda: called.append(current_thread() is main_thread()))
        def wrong_thread():
            try:
                dispatcher.run_once()
            except RuntimeError as exc:
                errors.append(str(exc))
        thread = Thread(target=wrong_thread)
        thread.start(); thread.join(5)
        self.assertTrue(errors)
        self.assertTrue(receipt.is_alive())
        self.assertTrue(dispatcher.run_once())
        self.assertEqual(called, [True])
        self.assertFalse(receipt.is_alive())

    def test_mab_rejects_background_thread_before_touching_native_state(self):
        from threading import Thread
        from l3_system.execution.mab_adapter import MAbAdapter
        # Deliberately unconstructed: thread guard must precede any state access.
        adapter = MAbAdapter.__new__(MAbAdapter)
        errors = []
        def attempt():
            try:
                adapter.step([0] * 9)
            except RuntimeError as exc:
                errors.append(str(exc))
        thread = Thread(target=attempt)
        thread.start(); thread.join(5)
        self.assertEqual(len(errors), 1)
        self.assertIn('main thread', errors[0])


if __name__ == '__main__':
    unittest.main()
