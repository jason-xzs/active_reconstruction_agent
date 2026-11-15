import json,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from runtime.request_budget import RequestReservation,BudgetExceeded,payload_size,request_json,budget_path,external_reserve,external_complete


def reserve_worker(directory):
    try:
        with RequestReservation(Path(directory),'worker',{'input':[]}):pass
        return True
    except BudgetExceeded:return False


class RequestBudgetTests(unittest.TestCase):
    def authorize_sol(self, root):
        from runtime.request_budget import ledger
        with ledger(root) as state:
            state['model_policies']={'gpt-5.6-sol':{'attempts':None,'reported_tokens':None,'output_tokens':None}}

    def test_model_exemption_preserves_legacy_charges_and_exact_identity(self):
        from runtime.request_budget import check_available,budget_view
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_REPORTED_TOKENS':'10','AGENT_BUDGET_ATTEMPTS':'1'},clear=True):
            root=Path(d)
            with RequestReservation(root,'generator',{'model':'gpt-5.6-sol'}) as r:r.record({'usage':{'total_tokens':12}})
            self.authorize_sol(root)
            for model in ('gpt-6-astra',None,'gpt-5.6-sol-unknown'):
                with self.assertRaises(BudgetExceeded):check_available(root,model)
            for _ in range(3):
                check_available(root,'gpt-5.6-sol')
                body={'model':'gpt-5.6-sol','max_output_tokens':32000}
                with RequestReservation(root,'generator',body) as r:r.record({'usage':{'total_tokens':100}})
                self.assertEqual(body['max_output_tokens'],32000)
            state=json.loads((root/'api_budget.json').read_text())
            self.assertEqual((state['attempts'],state['reported_tokens']),(4,312))
            self.assertEqual(budget_view(state,'gpt-6-astra')[2]['reported_tokens'],12)
            self.assertEqual(budget_view(state,'gpt-5.6-sol')[2]['reported_tokens'],300)

    def test_isolated_external_and_inflight_requests_do_not_spend_astra(self):
        from runtime.request_budget import budget_view
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_REPORTED_TOKENS':'70'},clear=True):
            root=Path(d);self.authorize_sol(root)
            with RequestReservation(root,'generator',{'model':'gpt-6-astra'}) as r:r.record({'usage':{'total_tokens':25}})
            sol=external_reserve(root,'generator',{'model':'gpt-5.6-sol','messages':[],'max_completion_tokens':32000})
            self.assertEqual(sol['body']['max_completion_tokens'],32000)
            self.assertNotIn('max_tokens',sol['body'])
            pending=RequestReservation(root,'generator',{'model':'gpt-6-astra'});pending.__enter__()
            with self.assertRaisesRegex(BudgetExceeded,'forecast_token_limit'):
                external_reserve(root,'generator',{'model':'gpt-6-astra'})
            external_complete(root,sol['index'],received=True,usage={'total_tokens':1000000})
            pending.record({'usage':{'total_tokens':25}});pending.__exit__(None,None,None)
            state=json.loads((root/'api_budget.json').read_text())
            self.assertEqual(budget_view(state,'gpt-6-astra')[2]['reported_tokens'],50)
            self.assertEqual(state['reported_tokens'],1000050)

    def test_exemption_keeps_transport_guards_and_does_not_inject_output_cap(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_UNKNOWN_RESPONSES':'1','AGENT_BUDGET_IMAGES':'1'},clear=True):
            root=Path(d);self.authorize_sol(root)
            with self.assertRaisesRegex(BudgetExceeded,'image_limit'):
                external_reserve(root,'generator',{'model':'gpt-5.6-sol','input':[{'type':'input_image'}]*2})
            body={'model':'gpt-5.6-sol'}
            with RequestReservation(root,'generator',body):pass
            self.assertNotIn('max_output_tokens',body)
            with self.assertRaisesRegex(BudgetExceeded,'unknown_responses'):
                external_reserve(root,'generator',body)
            with RequestReservation(root,'generator',{'model':'gpt-6-astra'}) as r:r.record({'usage':{'total_tokens':1}})

    def test_experiment_output_cannot_create_a_fresh_project_budget(self):
        project=Path(__file__).resolve().parents[1]
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(budget_path(project/'experiments/procedura/stage'),project/'outputs/_control/api_budget.json')

    def test_first_pass_floor_includes_perception_and_review(self):
        from runtime.request_budget import pregrasp_request_floor
        self.assertEqual(pregrasp_request_floor(numeric_model=True),7)
        self.assertEqual(pregrasp_request_floor(),9)
        self.assertEqual(pregrasp_request_floor(('bootstrap','park_observer','grasp'),True,True),1)

    def test_planning_precheck_stops_without_reserving_an_attempt(self):
        from runtime.request_budget import check_available
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_ATTEMPTS':'1'},clear=True):
            check_available(Path(d))
            path=Path(d)/'api_budget.json'
            self.assertEqual(json.loads(path.read_text())['attempts'],0)
            with RequestReservation(Path(d),'policy',{'input':[]}) as request:request.record({'usage':{'total_tokens':5}})
            with self.assertRaisesRegex(BudgetExceeded,'attempts'):check_available(Path(d))
            self.assertEqual(json.loads(path.read_text())['attempts'],1)

    def test_offline_replay_never_opens_transport_or_charges_ledger(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_OFFLINE_ONLY':'1'},clear=True),patch('urllib.request.urlopen') as transport:
            with self.assertRaisesRegex(BudgetExceeded,'offline_reconstruction_mode'):
                request_json(Path(d),'generator','https://fixture.invalid',{'input':[]},{},10)
            with self.assertRaises(BudgetExceeded):external_reserve(Path(d),'procedura',{'input':[]})
            transport.assert_not_called()
            self.assertFalse((Path(d)/'api_budget.json').exists())

    def test_http_rejection_records_safe_reason_without_refunding_unknown_usage(self):
        import io,urllib.error
        from runtime.response_protocol import http_error_diagnostic
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True):
            error=urllib.error.HTTPError('https://fixture.invalid',429,'private message',{},io.BytesIO(b'{"error":"insufficient_quota private-key"}'))
            with self.assertRaises(urllib.error.HTTPError):
                with RequestReservation(Path(d),'probe',{'input':[]}):raise error
            text=(Path(d)/'api_budget.json').read_text();state=json.loads(text)
            self.assertEqual(state['unknown_responses'],1)
            self.assertEqual(state['requests'][0]['diagnostic'],{'http_status':429,'quota':True})
            self.assertNotIn('private',text)
            self.assertEqual(http_error_diagnostic(error),{'http_status':429,'quota':True})

    def test_external_transport_cannot_refund_duplicate_or_foreign_completion(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True):
            root=Path(d)
            reserved=external_reserve(root,'procedura',{'input':[],'max_output_tokens':100000})
            self.assertEqual(reserved['body']['max_output_tokens'],8192)
            with patch.dict(os.environ,{'AGENT_BUDGET_FILE':reserved['ledger']}):
                with self.assertRaises(ValueError):external_complete(root/'another_run',reserved['index'],received=True,usage={'total_tokens':5})
            external_complete(root,reserved['index'],received=True,usage={'input_tokens':10,'output_tokens':5})
            with self.assertRaises(ValueError):external_complete(root,reserved['index'],received=True,usage={'total_tokens':5})
            state=json.loads((root/'api_budget.json').read_text())
            self.assertEqual(state['attempts'],1);self.assertEqual(state['reported_tokens'],15)

    def test_shape_hypothesis_cannot_bypass_spent_budget(self):
        import numpy as np
        from PIL import Image
        from policy.agent_gateway import AgentConfig,AgentAPIError
        from geometry.rgb_shape_hypothesis import assess_cuboid
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_ATTEMPTS':'1'},clear=True):
            root=Path(d);(root/'vision').mkdir();Image.new('RGB',(40,40)).save(root/'rgb.png')
            with RequestReservation(root,'previous',{}) as r:r.record({'usage':{'total_tokens':1}})
            cfg=AgentConfig(api_key='fixture',base_url='https://fixture.invalid')
            with patch('geometry.rgb_shape_hypothesis.AgentConfig.from_env',return_value=cfg),patch('urllib.request.urlopen') as network:
                with self.assertRaisesRegex(AgentAPIError,'BudgetExceeded'):
                    assess_cuboid([{'step':1,'camera':'wrist','rgb':str(root/'rgb.png')}],[np.ones((40,40),bool)],root,1)
                network.assert_not_called()

    def test_named_runs_and_nested_part_tools_share_project_default(self):
        root=Path(__file__).resolve().parents[1]/'outputs'
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(budget_path(root/'new_run_a'),budget_path(root/'new_run_b/models/round_00/part_repairs/request_00'))
            self.assertEqual(budget_path(root/'new_run_a'),root/'_control/api_budget.json')

    def test_interrupted_inflight_reservation_cannot_be_reset_by_restart(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_UNKNOWN_RESPONSES':'1'},clear=True):
            reservation=RequestReservation(Path(d),'generator',{});reservation.__enter__()
            with self.assertRaises(BudgetExceeded):
                with RequestReservation(Path(d),'new_process',{}):pass
            reservation.__exit__(TimeoutError,None,None)

    def test_retry_attempts_are_shared_across_roles_and_processes(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_ATTEMPTS':'2','AGENT_BUDGET_UNKNOWN_RESPONSES':'20'},clear=True):
            with ProcessPoolExecutor(max_workers=4) as pool:
                answers=list(pool.map(reserve_worker,[d]*8))
            self.assertEqual(sum(answers),2)
            self.assertEqual(json.loads((Path(d)/'api_budget.json').read_text())['attempts'],2)

    def test_reported_limit_blocks_next_send_and_preserves_overshoot(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_REPORTED_TOKENS':'10'},clear=True):
            body={'input':[],'max_output_tokens':99999}
            with RequestReservation(Path(d),'generator',body) as r:r.record({'usage':{'total_tokens':12}})
            self.assertEqual(body['max_output_tokens'],8192)
            with self.assertRaisesRegex(BudgetExceeded,'reported_tokens'):
                with RequestReservation(Path(d),'perception',{}):self.fail('Must block before send')
            self.assertEqual(json.loads((Path(d)/'api_budget.json').read_text())['reported_tokens'],12)

    def test_unknown_usage_is_not_zero_cost(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_UNKNOWN_RESPONSES':'1'},clear=True):
            with RequestReservation(Path(d),'verifier',{}) as r:r.record({'output':[]})
            with self.assertRaisesRegex(BudgetExceeded,'unknown_responses'):
                with RequestReservation(Path(d),'generator',{}):pass

    def test_known_request_cost_blocks_unaffordable_next_send(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_REPORTED_TOKENS':'60'},clear=True):
            body={'model':'fixture','input':['same context']}
            for role in ('generator','verifier'):
                with RequestReservation(Path(d),role,dict(body)) as r:r.record({'usage':{'total_tokens':26}})
            with self.assertRaisesRegex(BudgetExceeded,'forecast_token_limit'):
                with RequestReservation(Path(d),'generator',dict(body)):self.fail('Must block before send')
            state=json.loads((Path(d)/'api_budget.json').read_text())
            self.assertEqual(state['attempts'],2);self.assertEqual(state['reported_tokens'],52)
            self.assertEqual(state['last_forecast']['request_forecast_tokens'],26)

    def test_pending_forecasts_reserve_remaining_budget(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_REPORTED_TOKENS':'70'},clear=True):
            body={'model':'fixture','input':['same context']}
            with RequestReservation(Path(d),'generator',dict(body)) as r:r.record({'usage':{'total_tokens':25}})
            pending=RequestReservation(Path(d),'generator',dict(body));pending.__enter__()
            try:
                with self.assertRaisesRegex(BudgetExceeded,'forecast_token_limit'):
                    with RequestReservation(Path(d),'generator',dict(body)):self.fail('Pending cost must count')
            finally:pending.__exit__(TimeoutError,None,None)

    def test_overlarge_context_is_blocked_without_network_or_attempt(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_IMAGES':'1'},clear=True),patch('urllib.request.urlopen') as network:
            body={'input':[{'type':'input_image','image_url':'data:image/png;base64,private'}]*2}
            with self.assertRaisesRegex(BudgetExceeded,'image_limit'):
                request_json(Path(d),'policy','https://fixture.invalid',body,{},1)
            network.assert_not_called()
            text=(Path(d)/'api_budget.json').read_text()
            self.assertNotIn('private',text);self.assertEqual(json.loads(text)['attempts'],0)

    def test_failed_attempt_persists_and_explicit_ledger_spans_outputs(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'AGENT_BUDGET_FILE':str(Path(d)/'shared.json')},clear=True):
            with self.assertRaises(TimeoutError):
                with RequestReservation(Path(d)/'perception','perception',{}):raise TimeoutError('private')
            with RequestReservation(Path(d)/'model','generator',{}) as r:r.record({'usage':{'total_tokens':3}})
            state=json.loads((Path(d)/'shared.json').read_text())
            self.assertEqual(state['attempts'],2);self.assertEqual(state['unknown_responses'],1)
            self.assertNotIn('private',json.dumps(state))
