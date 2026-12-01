"""Exercise real provider inference and native SMPL via the Flask console."""
import argparse
import json
from pathlib import Path
import re

from experiments.source_evidence import source_evidence
from l3_system.execution import ExecutionAgent
from l3_system.integration import build_monitor
from l3_system.planning.goal_runtime import open_environment
from l3_system.planning.llm_goal_parser import LLMGoalParser
from l3_system.runtime import MultiAgentSystem
from l3_system.ui.app import create_app


def verify(output):
    output.mkdir(parents=True, exist_ok=False)
    parser = LLMGoalParser(timeout_seconds=60)
    cases = []
    configs = Path(__file__).resolve().parents[1] / 'configs' / 'goals'
    for environment in ('AtropineEnvGym', 'MAbEnvGym'):
        folder = output / environment
        with open_environment(environment) as adapter:
            goal = registry = None
            if environment == 'MAbEnvGym':
                goal = json.loads((configs / 'mab_public_buffer_goal.json').read_text())
                registry = json.loads((configs / 'mab_public_buffer_registry.json').read_text())
            executor = ExecutionAgent(adapter, log_path=folder / 'B.jsonl')
            executor.reset(seed=1101)
            system = MultiAgentSystem(executor=executor, monitor=build_monitor(adapter),
                                      event_path=folder / 'events.jsonl')
            client = create_app(system, environment=environment, goal=goal, registry=registry,
                                controller='buffer-p' if goal else 'reference',
                                llm_parser=parser).test_client()

            def post(operation, **fields):
                form = dict(re.findall(r'name="(token|revision|plan_id)" value="([^"]+)"',
                                       client.get('/').text))
                return client.post('/' + operation, data={**form, **fields})

            for prompt, expected_type, expected_steps in (
                ('只读检查当前仿真状态，不执行任何控制步骤。', 'inspect_state', 0),
                ('执行现有的受监管仿真控制任务。', 'control_cycle', 3 if goal else 1),
            ):
                before = adapter.step_calls
                assert post('plan', task_description=prompt,
                            task_scope='supervised_control' if expected_steps else 'inspect_state').status_code == 303
                receipt = parser.last_receipt
                assert receipt and receipt.get('task_type') == expected_type, receipt
                assert adapter.step_calls == before
                assert post('cycle').status_code == 303
                assert adapter.step_calls - before == expected_steps
                assert system.history[-1]['summary']['run_status'] == 'completed'
                assert not system.scheduler.active_agent_tasks and not executor._pending
                assert post('cycle').status_code == 409
                cases.append(dict(environment=environment, type=expected_type, receipt=receipt,
                                  preview_steps=0, confirmed_native_steps=expected_steps))
                (output / 'cases.json').write_text(json.dumps(cases, indent=2) + '\n')
    result = {'cases': cases, 'source': source_evidence(Path(__file__).resolve().parents[1])}
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(cases, indent=2))


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--output', required=True, type=Path)
    verify(args.parse_args().output)
