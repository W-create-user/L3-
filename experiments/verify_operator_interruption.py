"""Public SMPL mAb execution with a deliberately synchronized HTTP pause.

The barrier controls request timing, not simulator state, actions or receipts.
This is a concurrency acceptance test, not a response-time benchmark.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import requests
from werkzeug.serving import make_server
from threading import Event, Thread
from unittest.mock import patch

from experiments.source_evidence import source_evidence
from l3_system.execution import ExecutionAgent, MAbAdapter
from l3_system.integration import build_monitor
from l3_system.main import _plain
from l3_system.runtime import MultiAgentSystem
from l3_system.ui.app import create_app
from l3_system.ui.dispatch import MainThreadDispatcher

ROOT = Path(__file__).resolve().parents[1]


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    report = {'passed': False, 'public_simulation_only': True,
              'native_environment': 'MAbEnvGym', 'seed': 26002,
              'source_evidence': source_evidence(ROOT),
              'transport': 'real_loopback_http', 'synchronized_dispatch_boundary': True, 'timing_benchmark': False,
              'physical_emergency_stop_verified': False,
              'independent_human_signoff': False, 'operations': []}
    system = monitor = None
    try:
        goal = json.loads((ROOT / 'configs/goals/mab_public_buffer_goal.json').read_text())
        registry = json.loads((ROOT / 'configs/goals/mab_public_buffer_registry.json').read_text())
        with MAbAdapter(max_steps=10) as adapter:
            executor = ExecutionAgent(adapter, log_path=output / 'B_events.jsonl')
            executor.reset(seed=26002)
            monitor = build_monitor(adapter)
            system = MultiAgentSystem(executor=executor, monitor=monitor,
                                      event_path=output / 'A_C_events.jsonl')
            dispatcher = MainThreadDispatcher()
            app = create_app(system, environment='MAbEnvGym', goal=goal, registry=registry,
                             separate_confirmation=True, controller='buffer-p', background=True,
                             background_submit=dispatcher.submit)
            server = make_server('127.0.0.1', 0, app, threaded=True)
            http_server = Thread(target=server.serve_forever, name='acceptance-http-server', daemon=True)
            http_server.start()
            base = f'http://127.0.0.1:{server.server_port}/'
            failures = []
            def exercise_http():
                try:
                    client = requests.Session()

                    def post(operation, expected=303, **fields):
                        page = client.get(base, timeout=5)
                        assert page.status_code == 200
                        form = dict(re.findall(r'name="(token|revision)" value="([^"]+)"', page.text))
                        response = client.post(base + operation, timeout=5, allow_redirects=False, data={**form,
                            'operator': 'automated-public-fixture',
                            'reason': 'verify native SMPL operator intervention', **fields})
                        report['operations'].append({'operation': operation, 'status': response.status_code})
                        assert response.status_code == expected, response.text

                    entered, release = Event(), Event()
                    native_step = adapter.step

                    def synchronized_step(action):
                        entered.set()
                        if not release.wait(20):
                            raise RuntimeError('HTTP synchronization deadline exceeded')
                        return native_step(action)

                    with patch.object(adapter, 'step', side_effect=synchronized_step):
                        post('cycle')
                        thread = app.extensions['l3_background']['thread']
                        try:
                            assert entered.wait(20), 'native dispatch not reached'
                            post('cycle', expected=409)
                            post('resume', expected=409, reset='yes')
                            post('pause')
                            assert thread.is_alive(), 'pause must return before the blocked step finishes'
                            assert '暂停请求已收到' in client.get(base, timeout=5).text
                        finally:
                            release.set()
                            thread.join(60)
                            if thread.is_alive():
                                # Keep native adapter alive until worker releases it.
                                thread.join()
                                raise RuntimeError('native worker exceeded acceptance deadline')
                    assert app.extensions['l3_background']['error'] is None
                    assert adapter.step_count == 1, 'must stop after the in-flight step'
                    assert system.state == 'takeover_requested'
                    assert not executor._pending and not system.scheduler.active_agent_tasks
                    paused_history = len(system.history)
                    report['steps_before_recovery'] = adapter.step_count
                    report['pause_receipt'] = system.transitions[-1]
                    assert report['pause_receipt']['reason'] == 'operator_pause_applied'
                    post('resume', expected=409, reset='yes')
                    post('revise', lower='14.85', upper='14.95')
                    post('confirm')
                    post('resume', reset='yes')
                    post('cycle')
                    thread = app.extensions['l3_background']['thread']
                    thread.join(60)
                    if thread.is_alive():
                        thread.join()
                        raise RuntimeError('resumed goal exceeded acceptance deadline')
                    assert app.extensions['l3_background']['error'] is None
                    assert adapter.step_count == 3
                    assert system.history[-1]['summary']['htn_method'] == 'report_achieved'
                    executions = [s['execution_result'] for c in system.history[paused_history:]
                                  for s in c['stage_results'] if s.get('execution_result', {}).get('executed')]
                    levels = [float(r['raw_preclip_observation'][17] * adapter._xscale[17]) for r in executions]
                    assert len(levels) == 3 and all(14.85 <= h <= 14.95 for h in levels)
                    assert not executor._pending and not system.scheduler.active_agent_tasks
                    report.update(passed=True, resumed_steps=adapter.step_count,
                                  resumed_preclip_levels_dm=levels, r03_enabled=True,
                                  all_assignments_released=True, all_action_requests_resolved=True)
                except BaseException as exc:
                    failures.append(exc)
            http_actor = Thread(target=exercise_http, name='acceptance-http-client')
            http_actor.start()
            try:
                while http_actor.is_alive():
                    dispatcher.run_once()
                http_actor.join()
            finally:
                server.shutdown()
                server.server_close()
                http_server.join(5)
            if failures:
                raise failures[0]

    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        if system is not None:
            (output / 'cycles.json').write_text(json.dumps(_plain(system.history), ensure_ascii=False,
                                                         indent=2) + '\n', encoding='utf-8')
        if monitor is not None:
            monitor.export_logs(output / 'D_reviews.jsonl')
        (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        (output / 'dependencies.txt').write_text(subprocess.check_output(
            [sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    result = run(parser.parse_args().output)
    print(json.dumps({k: v for k, v in result.items() if k != 'source_evidence'}, ensure_ascii=False, indent=2))
