from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent
from l3_system.runtime import MultiAgentSystem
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
                             ['llm_plan_previewed', 'llm_plan_confirmed'])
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


if __name__ == '__main__':
    unittest.main()
