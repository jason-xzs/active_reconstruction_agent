import json
from pathlib import Path
import pytest
from harness.memory import TaskMemory,freeze_memory
from harness.programs import control_action


def test_motion_binds_both_current_state_and_calibration(tmp_path):
    memory=TaskMemory(tmp_path,{'robot':'test','camera_mount_revision':1})
    first=memory.publish({'joints':[0]*7},'manipulation')
    memory.publish({'joints':[.1]*7},'manipulation')
    with pytest.raises(ValueError,match='Stale'):memory.check(first['state_version'],first['configuration_sha256'])
    with pytest.raises(ValueError,match='configuration'):memory.check(2,'old_calibration')
    memory.check(2,memory.configuration_hash)


def test_unverified_diagnosis_cannot_become_frozen_experience(tmp_path):
    memory=TaskMemory(tmp_path/'episode',{'robot':'test'})
    memory.publish({'step':1},'reconstruction')
    with pytest.raises(ValueError,match='recorded'):memory.save_lesson('occlusion','unverified',1)
    memory.record('motion_failed',{'reason':'registration lost'})
    result=memory.save_lesson('occlusion','May be due to the gripper',1)
    assert result['status']=='hypothesis'
    frozen=freeze_memory(memory.directory,tmp_path/'frozen')
    assert frozen['files']=={}


def test_episode_lesson_survives_recent_window_but_not_camera_purpose(tmp_path):
    memory=TaskMemory(tmp_path,{'robot':'test'})
    memory.publish({},'reconstruction')
    memory.record('motion_failed',{'reason':'lost registration'})
    memory.save_lesson('overlap','Need overlap with the previous measured surface',1)
    for i in range(8):memory.record('tool_result',{'tool':'inspect_asset','status':'completed'})
    assert memory.context()['episode_lessons'][0]['name']=='overlap'
    assert memory.context()['episode_lessons'][0]['status']=='hypothesis'
    memory.publish({},'manipulation')
    assert memory.episode_lessons()==[]
    memory.publish({},'reconstruction')
    memory.events[0]['reason']='tampered'
    assert memory.episode_lessons()==[]


def test_local_texture_feedback_reports_partial_support_without_quality_claim(tmp_path):
    from harness.asset_tools import texture_edit_feedback
    assert texture_edit_feedback(tmp_path) is None
    (tmp_path/'observed_texture_refresh.json').write_text(json.dumps(dict(selection='native_photo_patch',
        geometry_unchanged=True,texture_report={'patches':[{'observation_index':10,'selected_faces':162,
        'support_diagnostics':{'disjoint_face_counts':{'depth_or_mask_support':976},'self_visibility_rejected':1}}]})))
    report=texture_edit_feedback(tmp_path)
    assert report['patches'][0]['selected_faces']==162
    assert report['patches'][0]['support_rejection_counts']['depth_or_mask_support']==976
    assert 'quality_accepted' not in report


def test_codex_control_uses_robot_validation_without_cap_generator():
    observation={'phase':'grasp','rgb_localization':{'center_xyz':[0,0,.79]}}
    action=control_action("grasp_object([0,0],.09,'central narrow region',yaw_deg=30)",observation)
    assert action['policy_source']=='codex_harness_control_program'
    assert action['yaw_deg']==30
    from motion.grasping import GraspAttempts
    attempts=GraspAttempts(max_attempts=1)
    attempts.begin(action)
    assert attempts.selected['grasp_offset_xy']==[0.,0.]
    attempts.observe_hold(True)
    assert attempts.finish(80,.1)=='failed'  # Submitted control never invents a verified hold.
    with pytest.raises(ValueError,match='table'):
        control_action("grasp_object([0,0],.05,'too low')",observation)
    with pytest.raises(ValueError):control_action("import os",observation)
    with pytest.raises(ValueError,match='exactly one'):
        control_action("grasp_object([0,0],.09,'one')\ngrasp_object([0,0],.09,'two')",observation)


def test_control_program_iteration_is_bounded():
    with pytest.raises(ValueError,match='instruction budget'):
        control_action('for i in range(100000):\n    x=i+1',{'phase':'grasp'})


def test_rejected_control_can_be_revised_without_fabricating_a_handoff(tmp_path):
    from types import SimpleNamespace
    from harness.codex_agent import CodexHarnessAgent
    agent=CodexHarnessAgent.__new__(CodexHarnessAgent)
    agent.memory=TaskMemory(tmp_path/'memory',{'robot':'test'})
    snapshot=agent.memory.publish({},'reconstruction')
    agent.observation={'phase':'inspect_grasp','focus_xyz':[0,0,1.02]}
    agent.submitted=None;agent.proxy=SimpleNamespace(handoff=False);agent.turn=tmp_path
    args={k:snapshot[k] for k in ('state_version','configuration_sha256')}
    bad="observe_object(38,-80,.42,'unreachable')"
    with pytest.raises(ValueError):agent._tool('execute_control',{**args,'code':bad})
    assert agent.submitted is None and not agent.proxy.handoff
    with pytest.raises(ValueError,match='Identical rejected'):agent._tool('execute_control',{**args,'code':bad})
    result=agent._tool('execute_control',{**args,'code':"observe_object(50,20,.4,'revised feasible camera pose')"})
    assert result['end_turn_now'] and agent.proxy.handoff
    assert result['status']=='submitted_not_executed'


def test_control_validation_repair_has_a_finite_limit(tmp_path):
    from types import SimpleNamespace
    from harness.codex_agent import CodexHarnessAgent
    agent=CodexHarnessAgent.__new__(CodexHarnessAgent)
    agent.memory=TaskMemory(tmp_path/'memory',{'robot':'test'})
    snapshot=agent.memory.publish({},'reconstruction')
    agent.observation={'phase':'inspect_grasp','focus_xyz':[0,0,1.02]}
    agent.submitted=None;agent.proxy=SimpleNamespace(handoff=False);agent.turn=tmp_path
    args={k:snapshot[k] for k in ('state_version','configuration_sha256')}
    for angle in (-80,-81,-82):
        with pytest.raises(ValueError):agent._tool('execute_control',{**args,'code':f"observe_object(38,{angle},.42,'unreachable')"})
    with pytest.raises(ValueError,match='repair limit'):agent._tool('execute_control',{**args,'code':"observe_object(50,20,.4,'fourth attempt')"})
    assert not agent.proxy.handoff


@pytest.mark.parametrize('corrected',[True,False])
def test_early_cli_exit_gets_one_feedback_continuation_only(tmp_path,monkeypatch,corrected):
    from harness.codex_agent import CodexHarnessAgent
    from policy.agent_gateway import AgentAPIError
    monkeypatch.setenv('AGENT_MODEL','gpt-6-sol')
    monkeypatch.setenv('AGENT_BUDGET_FILE',str(tmp_path/'budget.json'))
    agent=CodexHarnessAgent(tmp_path,{'robot':'test'})
    calls=[]
    class FakeProcess:
        def __init__(self,command,**kwargs):
            self.returncode=None;self.stdin=self;self.turn=agent.turn
            self.stdout=kwargs['stdout'];calls.append(self)
        def write(self,prompt):
            code="observe_object(50,20,.4,'corrected')" if len(calls)==2 and corrected else "observe_object(38,-80,.42,'unreachable')"
            packet={'name':'execute_control','arguments':{'code':code,**{k:agent.snapshot[k] for k in ('state_version','configuration_sha256')}}}
            (self.turn/'requests/mock.json').write_text(json.dumps(packet))
        def close(self):pass
        def poll(self):
            if self.returncode is None and (self.turn/'responses/mock.json').exists():
                self.returncode=0
            return self.returncode
        def terminate(self):self.returncode=-15
        def wait(self,**kwargs):return self.returncode
    monkeypatch.setattr('harness.codex_agent.shutil.which',lambda name:'/fake/codex')
    monkeypatch.setattr('harness.codex_agent.subprocess.Popen',FakeProcess)
    try:
        obs={'phase':'inspect_grasp','focus_xyz':[0,0,1.02]}
        if corrected:
            action=agent.act(obs,[])
            assert action['tool']=='observe_object' and action['azimuth_deg']==50
        else:
            with pytest.raises(AgentAPIError) as failure:agent.act(obs,[])
            assert failure.value.stop_reason=='control_validation_repair_exhausted'
            assert agent.submitted is None
        assert len(calls)==2
        second=json.loads((tmp_path/'harness/turn_02/input.json').read_text())
        assert second['observation']['decision_correction']['robot_motion_executed'] is False
        assert second['observation']['decision_correction']['rejected_controls'][0]['reason']
        assert agent.proxy.requests==0
    finally:agent.close()


def test_inspection_keeps_newest_acquired_view():
    from harness.codex_agent import review_indices
    assert review_indices(8)==[0,1,3,4,6,7]
    assert review_indices(4)==[0,1,2,3]
    assert review_indices(0)==[]


def test_budget_stopped_cli_is_not_mislabeled_as_bad_agent_action(tmp_path,monkeypatch):
    from harness.codex_agent import CodexHarnessAgent
    from runtime.request_budget import BudgetExceeded
    monkeypatch.setenv('AGENT_MODEL','gpt-6-sol')
    monkeypatch.setenv('AGENT_BUDGET_FILE',str(tmp_path/'budget.json'))
    agent=CodexHarnessAgent(tmp_path,{'robot':'test'})
    class EndedProcess:
        def __init__(self,*a,**k):self.returncode=1;self.stdin=self
        def write(self,prompt):agent.proxy.budget_stop_reason='Paid request blocked: forecast_token_limit'
        def close(self):pass
        def poll(self):return self.returncode
    monkeypatch.setattr('harness.codex_agent.shutil.which',lambda name:'/fake/codex')
    monkeypatch.setattr('harness.codex_agent.subprocess.Popen',EndedProcess)
    try:
        with pytest.raises(BudgetExceeded,match='forecast_token_limit'):
            agent.act({'phase':'inspect_grasp','focus_xyz':[0,0,1.02]},[])
        assert agent.calls==1 and agent.proxy.requests==0 and agent.submitted is None
    finally:agent.close()


def test_proxy_keeps_budget_stop_reason_without_sending_upstream(tmp_path,monkeypatch):
    import http.client
    from types import SimpleNamespace
    from harness.model_proxy import ModelProxy
    monkeypatch.setenv('AGENT_BUDGET_FILE',str(tmp_path/'budget.json'))
    def forbidden(*a,**k):raise AssertionError('No upstream request allowed')
    monkeypatch.setattr('harness.model_proxy.urllib.request.urlopen',forbidden)
    proxy=ModelProxy(tmp_path,SimpleNamespace(model='gpt-6-astra'),max_requests=0)
    try:
        connection=http.client.HTTPConnection('127.0.0.1',proxy.server.server_port)
        connection.request('POST','/v1/responses',body=json.dumps({'model':'gpt-6-astra'}))
        result=connection.getresponse();assert result.status==429;result.read()
        assert proxy.budget_stop_reason=='Episode request/token threshold reached'
        assert proxy.requests==0
    finally:proxy.close()


def test_detail_inspection_preserves_native_pixels(tmp_path,monkeypatch):
    import base64,io
    from PIL import Image
    from harness.codex_agent import CodexHarnessAgent,image_data
    path=tmp_path/'source.png';Image.new('RGB',(1280,960),'white').save(path)
    agent=CodexHarnessAgent.__new__(CodexHarnessAgent)
    agent.submitted=None;agent.purpose='reconstruction';agent.latest_asset=tmp_path
    monkeypatch.setattr('harness.detail_views.inspect_view',lambda *args:{'image_path':str(path)})
    result=agent._tool('inspect_view',{'view_id':0})
    assert Image.open(io.BytesIO(base64.b64decode(result['_images'][0]))).size==(1280,960)
    assert Image.open(io.BytesIO(base64.b64decode(image_data(path)))).size==(640,480)


def test_appearance_edit_with_same_geometry_requires_fresh_inspection(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from harness.codex_agent import CodexHarnessAgent
    agent=CodexHarnessAgent.__new__(CodexHarnessAgent)
    agent.output=tmp_path;agent.turn=tmp_path;agent.purpose='reconstruction'
    agent.latest_asset=tmp_path/'old';agent.asset_rounds=0;agent.max_asset_versions=2
    agent.inspected_asset_hash='same_geometry';agent.submitted=None
    agent.observation={'phase':'final_review'}
    def execute(command,**kwargs):
        destination=Path(command[command.index('--output')+1]);destination.mkdir(parents=True)
        (destination/'harness_asset.json').write_text(json.dumps({'mesh_sha256':'same_geometry'}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr('harness.codex_agent.subprocess.run',execute)
    monkeypatch.setattr('policy.viga_adapter.validate_scene_code',lambda code:None)
    agent._build({'stage':'appearance','code':'pass'},edit=True)
    with pytest.raises(ValueError,match='Inspect current'):
        agent._tool('record_review',{'next_action':'finish','defects':[],'reason':'skip inspection'})


def test_rejected_asset_returns_renderer_cause_and_retains_checkpoint(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from harness.codex_agent import CodexHarnessAgent
    agent=CodexHarnessAgent.__new__(CodexHarnessAgent)
    agent.output=tmp_path;agent.turn=tmp_path;agent.purpose='reconstruction'
    previous=tmp_path/'accepted';agent.latest_asset=previous;agent.asset_rounds=0;agent.max_asset_versions=2
    def execute(command,**kwargs):
        destination=Path(command[command.index('--output')+1]);destination.mkdir(parents=True)
        (destination/'render.log').write_text('ValueError: Seam leveling requires a global coherent source assignment\n')
        return SimpleNamespace(returncode=2)
    monkeypatch.setattr('harness.codex_agent.subprocess.run',execute)
    monkeypatch.setattr('policy.viga_adapter.validate_scene_code',lambda code:None)
    with pytest.raises(ValueError,match='Seam leveling requires'):
        agent._build({'stage':'appearance','code':'pass'},edit=True)
    assert agent.latest_asset==previous


def test_unregistered_hold_recovery_can_only_move_observation_camera():
    observation={'phase':'inspect_grasp','physical_phase':'recover_registration','focus_xyz':[0,0,1.02]}
    action=control_action("observe_object(50,20,.4,'expose a second face')",observation)
    assert action['tool']=='observe_object'
    with pytest.raises(ValueError,match='verified grasp'):
        control_action("reorient_and_observe(20,50,20,.4,'must not move holding arm')",observation)
    with pytest.raises(ValueError):
        control_action("grasp_object([0,0],.09,'must not regrasp while hold is unverified')",observation)


def test_proxy_records_actual_provider_usage_and_rejects_model_switch(tmp_path,monkeypatch):
    import http.client,io
    from types import SimpleNamespace
    from harness.model_proxy import ModelProxy
    from runtime.request_budget import ledger
    payload={'type':'response.completed','response':{'usage':{'input_tokens':10,'output_tokens':4,'total_tokens':14}}}
    class Response(io.BytesIO):
        headers={'Content-Type':'text/event-stream'}
    calls=[]
    def upstream(request,timeout):
        calls.append(json.loads(request.data));return Response(('data: '+json.dumps(payload)+'\n\n').encode())
    monkeypatch.setattr('harness.model_proxy.urllib.request.urlopen',upstream)
    proxy=ModelProxy(tmp_path,SimpleNamespace(model='gpt-6-sol',base_url='https://invalid.local/v1',api_key='test-only'))
    try:
        connection=http.client.HTTPConnection('127.0.0.1',proxy.server.server_port)
        connection.request('POST','/v1/responses',body=json.dumps({'model':'gpt-6-sol','stream':True,'input':'test'}))
        response=connection.getresponse();assert response.status==200;response.read();connection.close()
        with ledger(tmp_path) as state:
            assert state['requests'][0]['reported_tokens']==14
        connection=http.client.HTTPConnection('127.0.0.1',proxy.server.server_port)
        connection.request('POST','/v1/responses',body=json.dumps({'model':'gpt-6-astra','input':'must not send'}))
        response=connection.getresponse();assert response.status==502;response.read();connection.close()
        assert len(calls)==1
        proxy.handoff=True
        connection=http.client.HTTPConnection('127.0.0.1',proxy.server.server_port)
        connection.request('POST','/v1/responses',body=json.dumps({'model':'gpt-6-sol','input':'unnecessary acknowledgement'}))
        response=connection.getresponse();assert response.status==409;response.read();connection.close()
        assert len(calls)==1  # No paid continuation after a physical handoff.
    finally:proxy.close()


def test_proxy_counts_completed_usage_before_sse_connection_closes(tmp_path,monkeypatch):
    import http.client,threading
    from types import SimpleNamespace
    from harness.model_proxy import ModelProxy
    from runtime.request_budget import ledger
    release=threading.Event();waiting=threading.Event();calls=[]
    payload={'type':'response.completed','response':{'usage':{'input_tokens':10,'output_tokens':4,'total_tokens':14}}}
    class SlowResponse:
        headers={'Content-Type':'text/event-stream'}
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def __iter__(self):
            yield ('data: '+json.dumps(payload)+'\n').encode()
            waiting.set()
            if not release.wait(5):raise TimeoutError('Test did not release upstream stream')
            yield b'\n'
    def upstream(request,timeout):calls.append(request);return SlowResponse()
    monkeypatch.setattr('harness.model_proxy.urllib.request.urlopen',upstream)
    proxy=ModelProxy(tmp_path,SimpleNamespace(model='gpt-6-sol',base_url='https://invalid.local/v1',api_key='test'),max_tokens=14)
    first=http.client.HTTPConnection('127.0.0.1',proxy.server.server_port,timeout=5)
    second=http.client.HTTPConnection('127.0.0.1',proxy.server.server_port,timeout=5)
    try:
        first.request('POST','/v1/responses',body=json.dumps({'model':'gpt-6-sol','stream':True}))
        response=first.getresponse();assert response.status==200;assert response.readline().startswith(b'data: ')
        assert waiting.wait(1)
        with ledger(tmp_path) as state:
            assert state['requests'][0]['status']=='in_flight'
            assert state['requests'][0].get('reported_tokens') is None
        second.request('POST','/v1/responses',body=json.dumps({'model':'gpt-6-sol','stream':True}))
        denied=second.getresponse();assert denied.status==429;denied.read()
        assert len(calls)==1
        release.set();response.read()
        with ledger(tmp_path) as state:assert state['reported_tokens']==14
    finally:
        release.set();first.close();second.close();proxy.close()


@pytest.mark.parametrize('handoff',[False,True])
def test_local_tool_wait_does_not_call_provider_or_reserve_budget(tmp_path,monkeypatch,handoff):
    import http.client,io,threading
    from types import SimpleNamespace
    from harness.model_proxy import ModelProxy
    from runtime.request_budget import ledger
    monkeypatch.setenv('AGENT_BUDGET_FILE',str(tmp_path/'budget.json'))
    calls=[];arrived=threading.Event()
    class Response(io.BytesIO):headers={'Content-Type':'application/json'}
    def upstream(request,timeout):
        calls.append(request)
        return Response(b'{"usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}')
    monkeypatch.setattr('harness.model_proxy.urllib.request.urlopen',upstream)
    proxy=ModelProxy(tmp_path,SimpleNamespace(model='gpt-6-sol',base_url='https://invalid.local/v1',api_key='test'))
    original=proxy.wait_for_tool
    def observed_wait():arrived.set();return original()
    proxy.wait_for_tool=observed_wait
    connection=http.client.HTTPConnection('127.0.0.1',proxy.server.server_port,timeout=5)
    try:
        with pytest.raises(RuntimeError,match='tool failed'):
            with proxy.local_tool():
                connection.request('POST','/v1/responses',body=json.dumps({'model':'gpt-6-sol','input':'tool still running'}))
                assert arrived.wait(2)
                with ledger(tmp_path) as state:assert not state['requests']
                assert not calls
                proxy.handoff=handoff
                raise RuntimeError('tool failed')
        response=connection.getresponse();response.read()
        assert response.status==(409 if handoff else 200)
        assert len(calls)==(0 if handoff else 1)
        assert proxy.tool_idle.is_set()
    finally:connection.close();proxy.close()


def test_proxy_scope_excludes_similarly_named_runs_and_does_not_double_count(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from harness.model_proxy import ModelProxy
    from runtime.request_budget import ledger
    monkeypatch.setenv('AGENT_BUDGET_FILE',str(tmp_path/'shared.json'))
    output=tmp_path/'run';output.mkdir()
    with ledger(output) as state:
        state['requests']=[{'scope_output':str(tmp_path/'run_extra'),'reported_tokens':999},
                           {'scope_output':str(output),'reported_tokens':14}]
    proxy=ModelProxy(output,SimpleNamespace(model='gpt-6-sol'),max_tokens=20)
    class Reservation:
        def __init__(self,*args):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
    monkeypatch.setattr('harness.model_proxy.RequestReservation',Reservation)
    proxy.usage_seen[1]=14
    try:
        with proxy.reserve({'model':'gpt-6-sol'}):pass
        assert proxy.tokens==14
    finally:proxy.close()


@pytest.fixture
def review_agent(tmp_path):
    from types import SimpleNamespace
    from harness.codex_agent import CodexHarnessAgent
    agent=CodexHarnessAgent.__new__(CodexHarnessAgent)
    agent.output=tmp_path;agent.latest_asset=tmp_path/'asset';agent.latest_asset.mkdir()
    (agent.latest_asset/'harness_asset.json').write_text(json.dumps({'mesh_sha256':'current-mesh'}))
    agent.submitted=None;agent.inspected_asset_hash='current-mesh';agent.reviews=[];agent.last_review=None
    agent.finished=False;agent.proxy=SimpleNamespace(handoff=False)
    agent.observation={'phase':'explore','geometric_reorientation_hints':{'options':[{'holding_tilt_deg':99}]}}
    agent.last_state={'remaining_views':1};agent.view_planner=None
    return agent


def test_acquire_review_refreshes_target_candidates_before_next_control(review_agent):
    agent=review_agent;targets=[]
    def plan(target):
        targets.append(target)
        return {'physics_step':123,'repair_target_region':target,'feasible_requests':[],
                'reorientation':{'options':[{'holding_tilt_deg':-60,'holding_yaw_deg':20}],
                                 'initial_hidden_face_options':[]}}
    agent.view_planner=plan
    result=agent._tool('record_review',{'defects':['original underside missing'],'next_action':'acquire',
                                      'target_region':'initial_minus_z','reason':'insufficient photographs'})
    assert targets==['initial_minus_z']
    assert agent.observation['geometric_reorientation_hints']['options'][0]['holding_tilt_deg']==-60
    assert result['updated_observation']['model_guided_reachable_views']['physics_step']==123
    assert json.loads((agent.output/'feedback.json').read_text())['next_view']['target_region']=='initial_minus_z'
    assert agent.submitted is None and not agent.proxy.handoff


def test_review_cannot_acquire_without_target_or_after_capture_budget(review_agent):
    agent=review_agent
    review={'defects':['missing surface'],'next_action':'acquire','reason':'need a view'}
    with pytest.raises(ValueError,match='explicit target'):agent._tool('record_review',review)
    assert agent.last_review is None and not agent.reviews
    agent.observation['phase']='final_review'
    with pytest.raises(ValueError,match='No physical views'):agent._tool('record_review',{**review,'target_region':'any'})
    assert agent.last_review is None


def test_review_finish_hands_off_without_an_extra_model_request(review_agent):
    agent=review_agent
    with pytest.raises(ValueError,match='Inspect and review'):agent._tool('finish',{'reason':'done'})
    agent.inspected_asset_hash='old-mesh'
    review={'defects':['missing surface'],'next_action':'finish','reason':'evidence exhausted; incomplete'}
    with pytest.raises(ValueError,match='Inspect current'):agent._tool('record_review',review)
    assert not agent.proxy.handoff
    agent.inspected_asset_hash='current-mesh'
    result=agent._tool('record_review',review)
    assert result['end_turn_now'] and not result['full_asset_accepted']
    assert agent.submitted['review']['mesh_sha256']=='current-mesh'
    assert agent.finished and agent.proxy.handoff
