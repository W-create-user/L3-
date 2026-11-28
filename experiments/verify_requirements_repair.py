"""Public native mAb goal revision through Flask; no private holdout access."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from experiments.source_evidence import source_evidence
from l3_system.execution import ExecutionAgent, MAbAdapter
from l3_system.integration import build_monitor
from l3_system.main import _plain
from l3_system.runtime import MultiAgentSystem
from l3_system.ui.app import create_app

ROOT = Path(__file__).resolve().parents[1]


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    report = {'source_evidence': source_evidence(ROOT), 'python': sys.version,
              'public_simulation_only': True, 'formal_holdout_executed': False,
              'overall_project_accepted': False, 'passed': False, 'operations': []}
    try:
        goal = json.loads((ROOT / 'configs/goals/mab_public_buffer_goal.json').read_text())
        registry = json.loads((ROOT / 'configs/goals/mab_public_buffer_registry.json').read_text())
        with MAbAdapter(max_steps=10) as adapter:
            executor = ExecutionAgent(adapter, log_path=output / 'B_events.jsonl')
            executor.reset(seed=26001)
            monitor = build_monitor(adapter)
            system = MultiAgentSystem(executor=executor, monitor=monitor, event_path=output / 'A_C_events.jsonl')
            client = create_app(system, environment='MAbEnvGym', goal=goal, registry=registry,
                                separate_confirmation=True, controller='buffer-p').test_client()
            def post(operation, expected=303, **fields):
                page = client.get('/')
                assert page.status_code == 200
                form = dict(re.findall(r'name="(token|revision)" value="([^"]+)"', page.get_data(as_text=True)))
                response = client.post('/' + operation, data={**form, 'operator': 'automated-public-fixture',
                    'reason': 'native mAb target revision verification', **fields})
                report['operations'].append({'operation': operation, 'http_status': response.status_code,
                    'step_calls': adapter.step_calls, 'state': system.state})
                assert response.status_code == expected, response.get_data(as_text=True)
            post('cycle')
            assert adapter.step_count == 3
            initial_actions = [s['execution_result']['action'][7] for c in system.history
                               for s in c['stage_results'] if s.get('execution_result', {}).get('executed')]
            post('pause')
            post('revise', lower='14.85', upper='14.95')
            post('resume', expected=409, reset='yes')
            post('confirm')
            post('resume', reset='yes')
            history_start = len(system.history)
            post('cycle')
            cycles = system.history[history_start:]
            assert adapter.step_count == 3
            assert all(c['summary']['run_status'] == 'completed' for c in cycles)
            assert cycles[-1]['summary']['htn_method'] == 'report_achieved'
            executions = [s['execution_result'] for c in cycles for s in c['stage_results']
                          if s.get('execution_result', {}).get('executed')]
            levels = [float(r['raw_preclip_observation'][17] * adapter._xscale[17]) for r in executions]
            assert len(levels) == 3 and all(14.85 <= h <= 14.95 for h in levels)
            assert executions[0]['action'][7] > initial_actions[0]
            assert not executor._pending and not system.scheduler.active_agent_tasks
            page = client.get('/').get_data(as_text=True)
            assert '过程围栏：已启用' in page and '缓冲罐液位比例控制' in page
            (output / 'dashboard.html').write_text(page, encoding='utf-8')
            (output / 'cycles.json').write_text(json.dumps(_plain(system.history), ensure_ascii=False, indent=2), encoding='utf-8')
            monitor.export_logs(output / 'D_reviews.jsonl')
            report.update(passed=True, environment='MAbEnvGym', seed=26001,
                actual_steps=adapter.step_calls, revised_goal={'lower': 14.85, 'upper': 14.95, 'unit': 'dm'},
                revised_preclip_levels_dm=levels, r03_enabled=True,
                controller_changed_action=True, independent_human_signoff=False)
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        (output / 'dependencies.txt').write_text(subprocess.check_output(
            [sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    result = run(parser.parse_args().output)
    print(json.dumps({k: v for k, v in result.items() if k != 'source_evidence'}, ensure_ascii=False, indent=2))
