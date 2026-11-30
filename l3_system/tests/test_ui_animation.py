"""Animation endpoints preserve the real orchestration and replay boundaries."""
import json,re,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent
from l3_system.runtime import MultiAgentSystem
from l3_system.tests.test_live_orchestration_contracts import FakeAdapter
from l3_system.ui.app import create_app

class AnimationTests(unittest.TestCase):
 def setUp(self):
  tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup)
  self.adapter=FakeAdapter();self.executor=ExecutionAgent(self.adapter,log_path=Path(tmp.name)/'B.jsonl')
  self.system=MultiAgentSystem(executor=self.executor,monitor=MonitoringAgent(self.adapter.action_space,self.adapter.observation_space))
  self.client=create_app(self.system,environment='AtropineEnvGym',separate_confirmation=True).test_client()
 def payload(self):
  page=self.client.get('/animation');self.assertEqual(page.status_code,200)
  return json.loads(re.search(r'<script id="record" type="application/json">(.*?)</script>',page.get_data(as_text=True),re.S).group(1))
 def test_empty_page_does_not_invent_task(self):
  self.assertEqual(self.payload()['stages'],[]);self.assertEqual(self.adapter.step_calls,0)
 def test_cycle_records_six_stages_and_replay_is_readonly(self):
  page=self.client.get('/animation').get_data(as_text=True)
  form=dict(re.findall(r'name="(token|revision)" value="([^"]+)"',page));form['next']='/animation'
  result=self.client.post('/cycle',data=form)
  self.assertEqual(result.status_code,303);self.assertEqual(result.headers['Location'],'/animation')
  data=self.payload();self.assertEqual(len(data['stages']),6);self.assertEqual(data['summary']['step_delta'],1)
  self.assertEqual(len([e for e in data['events'] if e['event']=='assignment_awarded']),6)
  self.payload();self.assertEqual(self.adapter.step_calls,1)
  self.assertEqual(self.client.post('/cycle',data=form).status_code,409)
 def test_rejected_candidate_has_no_executed_stage(self):
  self.system.run_cycle(action_generator=lambda obs,space,attempt:(space.high.astype(float)+1).tolist())
  data=self.payload();self.assertEqual(data['summary']['step_delta'],0)
  self.assertNotEqual(data['summary']['run_status'],'completed')
  self.assertFalse(any(s.get('execution_result',{}).get('executed') for s in data['stages']))
  self.assertTrue(any(s['status']=='blocked' for s in data['parent']['subtasks']))
 def test_next_is_not_an_open_redirect(self):
  page=self.client.get('/').get_data(as_text=True)
  form=dict(re.findall(r'name="(token|revision)" value="([^"]+)"',page));form['next']='https://example.invalid'
  self.assertEqual(self.client.post('/cycle',data=form).headers['Location'],'/')
if __name__=='__main__':unittest.main()
