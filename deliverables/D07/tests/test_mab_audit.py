"""Fixture-only audit corruption checks; never counted as actual mAb runs."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from l3_system.monitoring.mab_comparison_audit import audit,ARMS

def write(path,obj):path.write_text(json.dumps(obj)+'\n')

class MAbAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        rows=[];specs=[]
        for condition in ('nominal','sensor_fault','process_disturbance'):
            for seed in range(10):
                pair=f'{condition}-{seed}'
                for arm in ARMS:
                    ident=f'{pair}-{arm}';folder=self.root/ident;folder.mkdir()
                    spec=dict(run_id=ident,pair_id=pair,condition=condition,seed=seed,arm=arm,initial_buffer_offset_dm=0.)
                    specs.append(spec);rows.append({**spec,'started':True,'success':True,'step_calls':3,
                        'initial_internal_state_sha256':hashlib.sha256(pair.encode()).hexdigest(),
                        'pending_requests_clear':True,'C_resources_clear':True,'wall_seconds':.1,'simulated_makespan_min':180.})
                    raw=[0.]*1970;raw[17]=5.
                    write(folder/'steps.json',[dict(raw_preclip_observation=raw,action=[0.]*9,step_count=i,
                        state_version=i+1,success=True,info={'clipped_indices':[19]}) for i in range(1,4)])
                    if arm=='four_agent':write(folder/'A_goal_result.json',{'goal_spec':{'allowed_actions':
                        {f'model_action_{i}':{'range':{'lower':-1.,'upper':1.}} for i in range(9)}}})
        write(self.root/'frozen_plan.json',{'schema_version':'D07MAbPaired/1.0','runs':specs,'source_sha256':{},
            'goal':{'variable':'buffer_height','target_dm':[14.95,15.05],
                    'hold_poststeps':3,'max_steps':10,'wall_budget_seconds':90},
            'controller':{'sampling_period_min':60.}})
        self.report={'schema_version':'D24MAbSystemComparison/1.0','pilot':False,
            'plan_sha256':hashlib.sha256((self.root/'frozen_plan.json').read_bytes()).hexdigest(),'runs':rows}
        write(self.root/'summary.json',self.report)
    def test_exact_counts_and_zero_improvement_without_production_claim(self):
        r=audit(self.root);self.assertEqual(r['successful_runs'],90);self.assertEqual(r['raw_step_calls'],270)
        self.assertEqual(r['mean_simulated_makespan_reduction'],0)
        self.assertEqual(r['records_with_any_model_clipping'],270)
        self.assertFalse(r['whole_project_90_percent_claim']);self.assertFalse(r['physical_safety_certified'])
    def test_failure_remains_in_started_denominator(self):
        r=self.report['runs'][2];r['success']=False;r['simulated_makespan_min']=None
        write(self.root/'summary.json',self.report);result=audit(self.root)
        self.assertEqual(result['started_runs'],90);self.assertEqual(result['successful_runs'],89)
        self.assertEqual(result['complete_successful_makespan_pairs'],29)
    def test_missing_run_is_rejected(self):
        self.report['runs'].pop();write(self.root/'summary.json',self.report)
        with self.assertRaises(ValueError):audit(self.root)
    def test_raw_state_violation_cannot_be_hidden_by_success_label(self):
        folder=self.root/self.report['runs'][0]['run_id'];steps=json.loads((folder/'steps.json').read_text())
        steps[0]['raw_preclip_observation'][17]=100.;write(folder/'steps.json',steps)
        with self.assertRaises(ValueError):audit(self.root)
    def test_out_of_bounds_action_and_version_gap_are_rejected(self):
        folder=self.root/self.report['runs'][0]['run_id'];steps=json.loads((folder/'steps.json').read_text())
        steps[0]['action'][0]=2.;write(folder/'steps.json',steps)
        with self.assertRaises(ValueError):audit(self.root)
        steps[0]['action'][0]=0.;steps[1]['state_version']+=2;write(folder/'steps.json',steps)
        with self.assertRaises(ValueError):audit(self.root)
    def test_incorrect_simulated_time_and_over_budget_success_are_rejected(self):
        row=self.report['runs'][0]
        for field,value in [('simulated_makespan_min',60.), ('wall_seconds',90.001),
                            ('wall_seconds',-1.), ('started',False)]:
            original=row[field]
            row[field]=value;write(self.root/'summary.json',self.report)
            with self.subTest(field=field,value=value),self.assertRaises(ValueError):
                audit(self.root)
            row[field]=original
    def test_initial_state_mismatch_is_rejected(self):
        self.report['runs'][0]['initial_internal_state_sha256']='0'*64;write(self.root/'summary.json',self.report)
        with self.assertRaises(ValueError):audit(self.root)

    def test_mismatched_frozen_pair_lineage_is_rejected(self):
        plan_file = self.root / 'frozen_plan.json'
        plan = json.loads(plan_file.read_text())
        plan['runs'][0]['seed'] = 50000
        self.report['runs'][0]['seed'] = 50000
        write(plan_file, plan)
        self.report['plan_sha256'] = hashlib.sha256(plan_file.read_bytes()).hexdigest()
        write(self.root / 'summary.json', self.report)
        with self.assertRaisesRegex(ValueError, 'frozen pair members differ'):
            audit(self.root)

    def test_failed_initialization_and_missing_native_result_are_retained(self):
        unstarted = self.report['runs'][2]
        unstarted.update(started=False, success=False, step_calls=0, simulated_makespan_min=None)
        unstarted.pop('initial_internal_state_sha256')
        (self.root / unstarted['run_id'] / 'steps.json').unlink()
        (self.root / unstarted['run_id'] / 'A_goal_result.json').unlink()
        interrupted = self.report['runs'][3]
        interrupted.update(success=False, simulated_makespan_min=None, unverified_step_calls=1)
        trace = self.root / interrupted['run_id'] / 'steps.json'
        write(trace, json.loads(trace.read_text())[:2])
        write(self.root / 'summary.json', self.report)
        result = audit(self.root)
        self.assertEqual((result['planned_runs'], result['started_runs'], result['successful_runs']), (90, 89, 88))
        self.assertEqual(result['initial_state_unverified_pairs'], 1)
        self.assertEqual(result['unverified_native_step_calls'], 1)
        self.assertEqual(result['raw_step_calls'], 267)
        self.assertEqual(result['by_condition']['nominal']['four_agent']['not_started'], 1)

    def test_power_is_bound_to_exact_report_and_raw_step_bytes(self):
        result = audit(self.root)
        runs = self.report['runs']
        power = {
            'schema_version': 'D24IntervalPower/1.1', 'power_unit': 'kW',
            'plan_sha256': result['plan_sha256'], 'run_report_sha256': result['run_report_sha256'],
            'trace_sha256_by_run': result['trace_sha256_by_run'],
            'source': {'kind': 'validated_simulation_model', 'reference': 'test fixture',
                       'scope': 'mock subsystem', 'sha256': 'b' * 64},
            'intervals': [{'run_id': r['run_id'], 'step': step, 'mean_kw': 1.0}
                          for r in runs for step in range(1, r['step_calls'] + 1)]
        }
        power_file = self.root / 'power.json'
        write(power_file, power)
        self.assertEqual(audit(self.root, power_records=power_file)['energy_metric']['covered_intervals'], 270)
        step_file = self.root / runs[0]['run_id'] / 'steps.json'
        new_steps = json.loads(step_file.read_text())
        new_steps[0]['raw_preclip_observation'][1] = .25  # model output changes even though the goal doesn't
        write(step_file, new_steps)
        with self.assertRaisesRegex(ValueError, 'native trace SHA-256'):
            audit(self.root, power_records=power_file)
        self.report['execution_id'] = 'another run with the same frozen plan'
        write(self.root / 'summary.json', self.report)
        with self.assertRaisesRegex(ValueError, 'exact native run report'):
            audit(self.root, power_records=power_file)


class MAbRunnerTests(unittest.TestCase):
    def test_failed_planned_initialization_does_not_abort_comparison(self):
        from deliverables.D07.scripts import run_mab_paired

        def initialization_failure(*_args, **_kwargs):
            raise RuntimeError('test: native model failed to initialize')

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'output'
            with patch('sys.argv', ['run_mab_paired', '--pilot', '--output', str(output)]), patch.object(
                    run_mab_paired, 'MAbAdapter', side_effect=initialization_failure), patch('builtins.print'):
                run_mab_paired.main()
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(len(summary['runs']), 3)
            self.assertFalse(summary['all_initial_states_paired'])
            self.assertTrue(all(not row['started'] and row['step_calls'] == 0
                                and row['status'] == 'exception' for row in summary['runs']))


if __name__=='__main__':unittest.main()
