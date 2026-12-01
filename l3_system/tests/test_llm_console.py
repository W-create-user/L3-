from pathlib import Path
from http.client import IncompleteRead
import json
import re
from tempfile import TemporaryDirectory
import unittest

from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent
from l3_system.runtime import MultiAgentSystem
from l3_system.planning.llm_goal_parser import LLMGoalParser
from l3_system.tests.test_llm_goal_parser import FakeResponse
from l3_system.tests.test_live_orchestration_contracts import FakeAdapter
from l3_system.tests.test_llm_orchestration import FakeIntentParser
from l3_system.ui.app import create_app


class LLMConsoleTests(unittest.TestCase):
    def test_preview_is_read_only_and_confirmation_is_single_use(self):
        class SelectableParser(FakeIntentParser):
            returned_type = "inspect_state"

            def parse(self, *args, **kwargs):
                task = super().parse(*args, **kwargs)
                return {**task, "task_type": self.returned_type}

        parser = SelectableParser()
        with TemporaryDirectory() as directory:
            path = Path(directory)
            adapter = FakeAdapter()
            executor = ExecutionAgent(adapter, log_path=path / 'B.jsonl')
            system = MultiAgentSystem(executor=executor,
                monitor=MonitoringAgent(adapter.action_space), event_path=path / 'events.jsonl')
            client = create_app(system, environment='AtropineEnvGym',
                                llm_parser=parser).test_client()

            def post(operation, **fields):
                form = dict(re.findall(r'name="(token|revision|plan_id)" value="([^"]+)"',
                                       client.get('/').text))
                return client.post('/' + operation, data={**form, **fields})

            self.assertEqual(post('cycle').status_code, 409)
            self.assertEqual(post('plan', task_description='只读检查').status_code, 303)
            self.assertEqual(adapter.step_calls, 0)
            self.assertEqual(len(system.history), 0)
            self.assertIn('确认并运行预览任务', client.get('/').text)
            self.assertEqual(post('cycle', plan_id='different-preview').status_code, 409)
            self.assertEqual(post('cycle').status_code, 303)
            self.assertEqual(system.history[-1]['summary']['run_status'], 'completed')
            self.assertEqual(adapter.step_calls, 0)
            self.assertEqual(post('cycle').status_code, 409)
            self.assertEqual([x['reason'] for x in system.transitions],
                             ['llm_plan_previewed', 'llm_plan_confirmed', 'llm_plan_finished'])
            parser.returned_type = "control_cycle"
            self.assertEqual(post('plan', task_description='检查状态').status_code, 303)
            self.assertIn('not permitted', client.get('/').text)
            self.assertEqual(post('cycle').status_code, 409)
            self.assertEqual(adapter.step_calls, 0)
            self.assertEqual(post('plan', task_description='执行控制',
                                  task_scope='supervised_control').status_code, 303)
            self.assertEqual(adapter.step_calls, 0)
            self.assertEqual(post('cycle').status_code, 303)
            self.assertEqual(adapter.step_calls, 1)

    def test_incomplete_model_response_is_visible_and_clears_previous_preview(self):
        response = json.dumps({"choices": [{"message": {"content": '{"intent":"inspect_state"}'}}]}).encode()
        responses = iter((FakeResponse(response), FakeResponse(IncompleteRead(b"{}", 90))))
        parser = LLMGoalParser(base_url="http://127.0.0.1:1/v1", model="fixture", api_key="fixture",
                               opener=lambda *_args, **_kwargs: next(responses))
        adapter = FakeAdapter()
        executor = ExecutionAgent(adapter)
        executor.reset(seed=1101)
        system = MultiAgentSystem(executor=executor, monitor=MonitoringAgent(adapter.action_space))
        client = create_app(system, environment="AtropineEnvGym", llm_parser=parser).test_client()

        def fields():
            return dict(re.findall(r'name="(token|revision|plan_id)" value="([^"]+)"', client.get('/').text))

        self.assertEqual(client.post('/plan', data={**fields(), 'task_description': '检查状态'}).status_code, 303)
        previous_plan = fields()['plan_id']
        self.assertEqual(client.post('/plan', data={**fields(), 'task_description': '检查状态'}).status_code, 303)
        self.assertNotIn('plan_id', fields())
        self.assertIn('模型服务连接中断', client.get('/').text)
        self.assertEqual(client.post('/cycle', data={**fields(), 'plan_id': previous_plan}).status_code, 409)
        self.assertEqual(adapter.step_calls, 0)
        self.assertEqual(system.transitions[-1]['reasoning_receipt']['transport_error'], 'IncompleteRead')

    def test_running_status_distinguishes_active_preview_from_previous_task(self):
        adapter = FakeAdapter()
        executor = ExecutionAgent(adapter)
        executor.reset(seed=1101)
        system = MultiAgentSystem(executor=executor, monitor=MonitoringAgent(adapter.action_space))
        previous = system.run_cycle(goal="检查状态")['summary']['task_id']
        scheduled = []
        app = create_app(system, environment="AtropineEnvGym", llm_parser=FakeIntentParser(),
                         background=True, background_submit=scheduled.append)
        client = app.test_client()

        def fields():
            return dict(re.findall(r'name="(token|revision|plan_id)" value="([^"]+)"', client.get('/').text))

        self.assertEqual(client.post('/plan', data={**fields(), 'task_description': '检查状态'}).status_code, 303)
        current = fields()['plan_id']
        self.assertEqual(client.post('/cycle', data=fields()).status_code, 303)
        status = client.get('/status').get_json()
        self.assertEqual(status['active_task_id'], current)
        self.assertEqual(status['latest_task_id'], current)
        self.assertEqual(status['last_completed_task_id'], previous)
        self.assertIsNone(status['step_count'])
        scheduled[0]()
        status = client.get('/status').get_json()
        self.assertIsNone(status['active_task_id'])
        self.assertNotEqual(status['last_completed_task_id'], previous)


if __name__ == '__main__':
    unittest.main()
