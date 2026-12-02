"""Codex CLI owns code and modeling decisions; host executes checked primitives.

Camera purposes use separate threads, optionally resumed within each purpose.
Manipulation RGB never becomes reconstruction context. A physical primitive is submitted per boundary; its
measured outcome is supplied at the next boundary, not fabricated at submission.
"""
import base64,hashlib,io,json,os,shutil,subprocess,sys,time
from pathlib import Path
from PIL import Image
from policy.agent_gateway import AgentConfig,AgentAPIError
from policy.code_policy import phase_prompt
from motion.view_evidence import compact_policy_observation
from harness.prompt_context import prompt_observation
from harness.memory import TaskMemory
from harness.workflows import context as workflow_context
from harness.model_proxy import ModelProxy
from harness.authentication import authentication_mode,harness_config,AccountSessionState,provider_settings,cli_environment
from harness.programs import control_action
from harness.asset_tools import EDIT_INTERFACE,texture_edit_feedback

ROOT=Path(__file__).resolve().parents[2]
PYTHON=os.getenv('VIGA_PYTHON') or sys.executable


def image_data(path,maximum=(640,480)):
    im=Image.open(path).convert('RGB')
    if maximum is not None:im.thumbnail(maximum)
    buffer=io.BytesIO()
    im.save(buffer,format='PNG');return base64.b64encode(buffer.getvalue()).decode()


def review_indices(count,limit=6):
    if count<=limit:return list(range(count))
    return [round(i*(count-1)/(limit-1)) for i in range(limit)]


class CodexHarnessAgent:
    def __init__(self,output,configuration):
        self.output=Path(output).resolve();self.directory=self.output/'harness';self.directory.mkdir(exist_ok=True)
        from harness.workflows import preflight
        self.workflow_release=preflight()
        if configuration.get('no_camera_calibration'):
            from harness.dependencies import verify_local_backends
            self.workflow_release['local_dependencies']=verify_local_backends()
        (self.directory/'startup_contract.json').write_text(json.dumps(self.workflow_release,indent=2))
        self.authentication=authentication_mode();self.config=harness_config(self.authentication)
        self.memory=TaskMemory(self.directory/'memory',configuration)
        self.proxy=AccountSessionState() if self.authentication=='chatgpt' else ModelProxy(self.output,self.config,
            max_requests=int(os.getenv('HARNESS_MAX_REQUESTS','0')) or None,
            max_tokens=int(os.getenv('HARNESS_MAX_TOKENS','0')) or None)
        self.max_turns=int(os.getenv('HARNESS_MAX_TURNS','64'))
        self.max_asset_versions=int(os.getenv('HARNESS_MAX_ASSET_VERSIONS','6'))
        self.built_evidence=set()
        self.calls=self.successes=self.failures=self.fallbacks=0;self.last_error=None
        self.state_provider=lambda:{};self.threads={};self.latest_asset=None;self.asset_rounds=0
        self.session_strategy=os.getenv('HARNESS_SESSION_STRATEGY','resume-purpose')
        if self.session_strategy not in ('fresh','resume-purpose'):raise ValueError('Unknown Codex session strategy')
        self.thread_usage_totals={}
        self.last_review=None;self.reviews=[];self.finished=False;self.last_state={}
        self.view_planner=None
        self.detail_targets={}
        self.reusable_code=None;self.program_reuses=0
        self.full_prompt=(ROOT/'prompts/robot_policy.txt').read_text()

    def _build(self,arguments,edit=False):
        if self.purpose!='reconstruction':raise ValueError('Modeling is available only in the reconstruction camera context')
        if self.asset_rounds>=self.max_asset_versions:raise ValueError('Build/edit version budget exhausted; inspect or finish incomplete')
        if edit and self.latest_asset is None:raise ValueError('Reconstruct an asset before editing')
        destination=self.output/'harness_assets'/f'version_{self.asset_rounds:02d}'
        command=[PYTHON,str(ROOT/'scripts/harness_asset_step.py'),'--source',str(self.output),'--output',str(destination)]
        if edit:
            stage=arguments.get('stage','geometry')
            if stage not in ('geometry','appearance','grouping'):raise ValueError('Unknown edit stage')
            command+=['--previous',str(self.latest_asset),'--edit-stage',stage]
            if 'component_proposal' in arguments:
                if stage!='grouping':raise ValueError('Component seeds require a grouping edit')
                proposal=self.turn/'component_proposal.json'
                proposal.write_text(json.dumps(arguments['component_proposal'],indent=2))
                command+=['--component-proposal',str(proposal)]
            else:
                code=arguments['code']
                from policy.viga_adapter import validate_scene_code
                validate_scene_code(code)
                code_path=self.turn/'edit.py';code_path.write_text(code)
                command+=['--edit-code',str(code_path)]
        else:
            voxel=float(arguments.get('voxel_m',.001))
            if not .0005<=voxel<=.003:raise ValueError('Voxel size outside pilot bounds')
            fingerprint=(hashlib.sha256((self.output/'observations.jsonl').read_bytes()).hexdigest(),voxel)
            if fingerprint in self.built_evidence:raise ValueError('These observations were already fused at this resolution; inspect, edit or acquire new evidence')
            command+=['--voxel-m',str(voxel)]
        self.asset_rounds+=1
        with (self.turn/f'asset_{self.asset_rounds}.log').open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=log,timeout=1000)
        if result.returncode:
            import re
            reasons=[]
            for name in ('component_partition.log','render.log'):
                path=destination/name
                if path.exists():
                    reasons.extend(re.findall(r'^(?:ValueError|RuntimeError|TypeError|KeyError|AssertionError): (.+)$',
                        path.read_text(errors='replace'),flags=re.MULTILINE))
            detail=reasons[-1][:300] if reasons else f'exit code {result.returncode}; see retained asset log'
            raise ValueError('Asset execution rejected: '+detail+'. Previous accepted asset retained')
        if not edit:self.built_evidence.add(fingerprint)
        self.latest_asset=destination;self.last_review=None;self.inspected_asset_hash=None
        # Publish measured geometry for next physical view planning; GT is never read.
        for name in ('mesh.ply','mesh.obj','mesh.mtl','mesh.glb','scene.blend','texture.png'):
            if (destination/name).exists():shutil.copy2(destination/name,self.output/name)
        return {**json.loads((destination/'harness_asset.json').read_text()),
                'texture_edit_feedback':texture_edit_feedback(destination)}

    def _tool(self,name,args):
        if self.submitted is not None:raise ValueError('Action already submitted; end this Codex turn and await actual execution feedback')
        workspace=getattr(self,'uncalibrated_workspace',None)
        if workspace is not None and name in workspace.tool_names:
            if self.purpose!='reconstruction':raise ValueError('Asset tools require top/right camera context')
            return workspace.handle(name,args,self)
        if name=='observe':return {**self.snapshot,'observation':prompt_observation(self.observation),'_images':[image_data(p) for p in self.images]}
        if name=='inspect_grasp_evidence':
            if self.purpose!='manipulation':raise ValueError('Grasp evidence never enters reconstruction context')
            result=self.grasp_evidence_provider();self.observation['grasp_evidence_reviewed']=True
            return result
        if name in ('inspect_depth','inspect_depth_many'):
            if self.observation.get('phase')!='rgb_control' or not self.observation.get('depth_inspection_available'):
                raise ValueError('No depth inspection in this context')
            if name=='inspect_depth_many':
                samples=args['samples']
                if not isinstance(samples,list) or not 1<=len(samples)<=8:
                    raise ValueError('Choose 1..8 image pixels per depth batch')
                if any(set(s)!={'camera','pixel_xy_1000'} for s in samples):
                    raise ValueError('Depth batch accepts camera and image pixel only')
                result={'samples':[self.depth_provider(s['camera'],s['pixel_xy_1000']) for s in samples]}
            else:result=self.depth_provider(args['camera'],args['pixel_xy_1000'])
            self.memory.record('depth_inspection',result)
            return result
        if name=='memory':return {**self.memory.context(),'event_count':len(self.memory.events)}
        if name in ('inspect_view','select_detail'):
            if self.purpose!='reconstruction' or self.latest_asset is None:raise ValueError('Build a reconstruction asset first')
            from harness.detail_views import inspect_view,select_detail
            if name=='inspect_view':
                result=inspect_view(self.latest_asset,args['view_id'])
                # Explicit detail inspection must retain native source pixels.
                # Routine observe/review images remain bounded for token cost.
                return {**result,'_images':[image_data(result['image_path'],maximum=None)]}
            target=select_detail(self.latest_asset,**args)
            self.detail_targets[target['target_id']]=target
            self.observation['detail_targets']=self.detail_targets
            return {**target,'instruction':'Use observe_detail(target_id,azimuth_deg,elevation_deg,distance_m,reason) in execute_control. This only selected evidence; no robot has moved.'}
        if name=='execute_control':
            if self.observation.get('task_stage')=='fixed_reconstruction':raise ValueError('No robot action in fixed-input comparison')
            self.memory.check(args['state_version'],args['configuration_sha256'])
            if self.observation['phase']=='final_review':raise ValueError('Physical view budget exhausted; inspect, edit or finish')
            rejected=getattr(self,'rejected_control_codes',{})
            if len(rejected)>=3:raise ValueError('Control validation repair limit reached')
            if args['code'] in rejected:raise ValueError('Identical rejected control code; revise the actual pose or program')
            current_observation=dict(self.observation)
            if getattr(self,'acquisition_provider',None):current_observation['acquisition_protocol']=self.acquisition_provider()
            try:action=control_action(args['code'],current_observation)
            except ValueError as exc:
                rejected[args['code']]=str(exc)[:400];self.rejected_control_codes=rejected
                raise
            (self.turn/'control.py').write_text(args['code']);self.submitted=action;self.proxy.handoff=True
            return {'status':'submitted_not_executed','action':action,'end_turn_now':True}
        if name=='reconstruct':return self._build(args)
        if name=='edit_asset':return self._build(args,edit=True)
        if name=='group_components':
            if self.purpose!='reconstruction' or self.latest_asset is None:raise ValueError('Build an asset before grouping')
            # The coding agent supplies image-based identities; the backend
            # only segments/project these seeds, with no second model call.
            return self._build({'stage':'grouping','component_proposal':args},edit=True)
        if name=='inspect_asset':
            if self.latest_asset is None:raise ValueError('No asset has been built')
            data=json.loads((self.latest_asset/'harness_asset.json').read_text())
            self.inspected_asset_hash=data['mesh_sha256']
            # Include the newest acquired view; slicing the first six silently
            # hid the last two audit views after an evidence update.
            pairs=data['review_pairs'];indices=review_indices(len(pairs))
            shown=[pairs[i] for i in indices]
            grouped=data.get('grouping_review_pairs',[])
            shown_groups=[grouped[i] for i in review_indices(len(grouped),limit=3)]
            return {**data,'shown_review_pairs':shown,'shown_grouping_pairs':shown_groups,
                    'texture_edit_feedback':texture_edit_feedback(self.latest_asset),
                    'edit_interface':EDIT_INTERFACE,
                    '_images':[image_data(self.latest_asset/p) for p in shown+shown_groups]}
        if name=='record_review':
            if self.latest_asset is None:raise ValueError('No current asset to review')
            current=json.loads((self.latest_asset/'harness_asset.json').read_text())['mesh_sha256']
            if self.inspected_asset_hash!=current:raise ValueError('Inspect current asset before reviewing')
            if self.observation['phase'] not in ('explore','final_review'):raise ValueError('Review is available only after verified grasp')
            review={**args,'mesh_sha256':current,'review_source':'codex','independent_asset_acceptance':False}
            next_action=args['next_action']
            if next_action not in ('acquire','edit','finish'):raise ValueError('Unknown review action')
            if next_action=='acquire':
                if self.observation['phase']!='explore' or not self.last_state.get('remaining_views',0):
                    raise ValueError('No physical views remain; edit or finish incomplete')
                target=args.get('target_region')
                if target not in ('any','initial_minus_z'):raise ValueError('Acquisition review requires an explicit target_region')
                if self.view_planner is None:raise ValueError('Current paused robot planner unavailable')
                planning=self.view_planner(target)
                if not isinstance(planning,dict):raise ValueError('No current registered planning state')
                # Replace pre-build candidates using this same paused measured
                # pose and the newly built mesh. Codex still chooses the motion.
                observation={**self.observation,'repair_target_region':target,
                             'model_guided_reachable_views':planning}
                observation.pop('geometric_reorientation_hints',None)
                self.observation=compact_policy_observation(observation)
                feedback={**review,'next_view':{'target_region':target}}
                temporary=self.output/'feedback.tmp';temporary.write_text(json.dumps(feedback,indent=2))
                temporary.replace(self.output/'feedback.json')
                with (self.output/'harness_view_replanning.jsonl').open('a') as stream:
                    stream.write(json.dumps({'mesh_sha256':current,'target_region':target,'planning':planning})+'\n')
            self.last_review=review;self.reviews.append(review)
            if next_action=='finish':return {**self.last_review,**self._finish(args['reason'])}
            if next_action=='acquire':
                return {**self.last_review,'updated_observation':prompt_observation(self.observation),
                        'instruction':'Choose from the refreshed candidates. Use the reviewed target_region in execute_control. No robot motion has run yet.'}
            return self.last_review
        if name=='save_lesson':return self.memory.save_lesson(**args)
        if name=='finish':
            return self._finish(args['reason'])
        raise ValueError('Unknown task tool')

    def _finish(self,reason):
        if self.observation['phase'] not in ('explore','final_review'):
            raise ValueError('Finish is available after the verified grasp or at final review')
        if self.latest_asset is not None:
            current=json.loads((self.latest_asset/'harness_asset.json').read_text())['mesh_sha256']
            if self.inspected_asset_hash!=current or not self.last_review or self.last_review['mesh_sha256']!=current:
                raise ValueError('Inspect and review the current asset before finishing')
        self.finished=True;self.proxy.handoff=True;self.submitted={'tool':'finish_episode','reason':reason,
            'asset_available':self.latest_asset is not None,'review':self.last_review}
        return {'status':'finish_requested','full_asset_accepted':None,'acceptance_status':'not_assessed','end_turn_now':True}

    def act(self,observation,image_paths,_decision_retry=False):
        self.calls+=1
        if self.calls>self.max_turns:raise AgentAPIError('Codex physical decision limit reached; this is not an API request/token quota')
        rgb_control=observation['phase']=='rgb_control'
        if rgb_control:
            from harness.rgb_control import observation_packet
            observation=observation_packet(observation)
        self.purpose=(observation.get('camera_purpose','manipulation') if rgb_control else
                      'manipulation' if observation['phase']=='grasp' else 'reconstruction')
        self.observation=compact_policy_observation(observation) if observation['phase']=='explore' else observation
        if rgb_control and self.authentication=='api-key':
            from runtime.request_budget import ledger
            with ledger(self.output) as budget:
                prefix=str(self.output.resolve());rows=[r for r in budget['requests'] if r.get('scope_output','')==prefix or r.get('scope_output','').startswith(prefix+'/')]
                disabled=budget.get('model_policies',{}).get(self.config.model,{}).get('episode_limits')=='disabled_by_user'
            used=sum(r.get('reported_tokens') or 0 for r in rows)
            self.observation['computation_budget']=dict(requests_used=len(rows),reported_tokens_used=used,
                requests_remaining=None if disabled or self.proxy.max_requests is None else max(0,self.proxy.max_requests-len(rows)),
                reported_tokens_remaining=None if disabled or self.proxy.max_tokens is None else max(0,self.proxy.max_tokens-used),
                instruction=('No local request/token quota. Usage is recorded. Complete reconstruction and review; avoid redundant motion or unchanged-evidence retries.' if disabled else
                    'Finish reconstruction/review of collected evidence before spending the remaining budget on redundant motion. Unknown/in-flight usage may reduce this allowance.'))
        if self.detail_targets:self.observation={**self.observation,'detail_targets':self.detail_targets}
        from harness.rgb_control import model_image_paths
        self.images=model_image_paths(self.observation,image_paths,self.purpose)
        self.last_state=self.state_provider()
        if rgb_control:
            from harness.rgb_control import robot_state
            self.last_state=robot_state(self.last_state)
        self.snapshot=self.memory.publish(self.last_state,self.purpose)
        self.memory.record('executor_feedback',{'state':self.last_state})
        self.turn=self.directory/f'turn_{self.calls:02d}';self.turn.mkdir()
        for name in ('requests','responses'):(self.turn/name).mkdir()
        self.submitted=None;self.inspected_asset_hash=None;self.proxy.handoff=False
        self.proxy.budget_stop_reason=None
        self.proxy.upstream_http_status=None
        self.proxy.upstream_error_code=None;self.proxy.retry_after_seconds=None
        if not _decision_retry:self.rejected_control_codes={}
        packet={'purpose':self.purpose,'snapshot':self.snapshot,'observation':self.observation,
                'images':[str(p) for p in self.images]}
        (self.turn/'input.json').write_text(json.dumps(packet,indent=2))
        if observation['phase']=='grasp':
            hints=("Control API: get_observation(); grasp_object(offset_xy, surface_offset_z, reason, yaw_deg=0). "
                "offset_xy is relative to measured_localization.center_xyz; use the current grasp_workspace.offset_xy_bounds_m for each component. "
                "Hand height is surface_z+surface_offset_z; the signed offset must lie in grasp_workspace.surface_offset_z_bounds_m and hand_z>=0.867 m. "
                "If no grasp_workspace is supplied, legacy bounds are XY +/-0.025 m and Z 0.045..0.105 m. "
                "Contact centre is 0.105 m below hand. Yaw is -90..90 degrees; 0 closes world Y, 90 world X. "
                "measured_visible_geometry gives sensor-observed world bounds, not hidden-object CAD. Use these bounds and images to place the finger contact centre inside the visible body's thickness. "
                "Choosing contact_z at the upper surface only pinches the surface and can slip; calculate hand_z=chosen_contact_z+0.105 and surface_offset_z=hand_z-surface_z. "
                "Use the current photos to choose the actual grasp, not a stored fixed grasp. Exactly one primitive; no imports or file access.")
        elif observation.get('physical_phase')=='recover_preclosure':
            hints=('Control API: get_observation(); observe_object(azimuth_deg,elevation_deg,distance_m,reason). '
                   'Only the right camera may move. Left joints are frozen at actual contact height; fingers remain OPEN. '
                   'Read current images and registration_failure. Preserve overlap with registered reference faces while looking around the fingers. '
                   'No grasp or reorientation primitive is allowed; fresh registration and closure visibility must both pass.')
        elif observation.get('physical_phase')=='recover_registration':
            hints=('Control API: get_observation(); observe_object(azimuth_deg,elevation_deg,distance_m,reason). '
                   'Only the right camera may move. The left joints are frozen and fingers remain CLOSED. '
                   'Read the current image and registration_failure; expose overlapping corners or a second nonparallel face. '
                   'focus_xyz is an aiming prior only. No grasp or reorientation primitive is allowed; registration and held checks decide recovery.')
        elif observation['phase']=='final_review':hints='No control primitives are available. Use reconstruction, inspection, edit, review and finish tools.'
        elif observation['phase']=='explore':
            hints=("Control API: get_observation(); observe_object(azimuth_deg,elevation_deg,distance_m,reason,target_region='any'); "
                "reorient_and_observe(tilt_deg,azimuth_deg,elevation_deg,distance_m,reason,yaw_deg=None,target_region='any'); "
                "observe_detail(target_id,azimuth_deg,elevation_deg,distance_m,reason). "
                "Use model_guided_reachable_views.feasible_requests for camera motion and geometric_reorientation_hints.options for checked holding turns. "
                "Read candidate pose values, do not copy a prior episode's coordinates. Tilt -90..75 degrees; absolute holding yaw -100..100 degrees. "
                "For broad coverage, avoid directions within 8 degrees of acquired evidence. target_region is any or initial_minus_z. "
                "For a localized appearance defect, inspect_view(view_id) at native resolution first. If the source is already clear, try a supported edit. "
                "If source detail is insufficient, select_detail(view_id,pixel_xy_1000,reason), then use its target_id in observe_detail. "
                "The pixel refers to the full image, not the review crop. A detail view must improve projected sampling by at least 25 percent; "
                "choose a reachable distance and overlapping angle, not just another whole-object orbit. "
                "After broad front/back coverage, review unresolved local defects before spending all remaining views; keep a view for a warranted detail request. "
                "Initial -Z denotes the original table-facing surface, not a guessed semantic back. If no validated turning option exists, "
                "a novel overlapping camera view can still provide evidence. Every movement remains subject to IK, collision and registration checks. "
                "Exactly one physical primitive per control program; no imports or filesystem access.")
        elif rgb_control:hints=''
        else:hints=phase_prompt(self.full_prompt,observation['phase'])
        prompt=('You are the autonomous coding agent for a dual-arm active reconstruction task. '
            'Use only the active_reconstruction MCP tools. No shell, filesystem exploration, web, or reference geometry. '
            'Current photos and calibrated state are supplied below; observe only if additional inspection is needed. You write and revise bounded Python control code. '
            'Robot motion executes after this turn ends; a submitted action is not a success. End only after end_turn_now=true. '
            'If execute_control returns an error, no motion was submitted: correct the rejected code within this turn, at most twice. '
            'At later turns, judge actual robot feedback. Memory contains configuration, measured state and execution evidence. '
            'For reconstruction, you choose when to build, inspect photo/render pairs, edit supported defects, acquire missing evidence, or finish incomplete. '
            'An absolute mesh thickness is not an error without conflicting measured evidence. Non-watertight alone does not prove an observed exterior is inaccurate; identify actual missing or mismatched regions in the photographs. '
            'Reconstruct after at least one accepted held view, inspect it, and record a concrete review before more capture or finish. '
            'For an acquire review specify target_region (any or initial_minus_z); the tool refreshes checked candidates using current geometry. '
            'record_review with next_action=finish ends the turn immediately; no additional finish call is needed. '
            f'Do not repeatedly rebuild the same evidence. At most {self.max_asset_versions} build/edit versions. Never claim complete geometry from a partial measured surface. '
            'Use initial views to establish broad overlapping coverage, including the initially table-facing side by checked holding turns. '
            'After the first inspection, prioritize new evidence for missing surfaces and code edits for visible defects supported by existing photographs. '
            'After that initial review, you may acquire several complementary views before rebuilding; reserve an asset version for a supported final edit. '
            'For blurred markings, inspect_view exposes the full original image and native pixel count. '
            'For assemblies, inspect_view exposes full-image coordinates for group_components: supply distinct physical identities and complementary visible seeds; uncertain faces stay unresolved. This keeps measured geometry, UVs and materials and makes no model subcall. Inspect the resulting groups before reviewing. '
            'Separate physical assembly interfaces from geometric features. Missing seams do not prove integral manufacture. '
            'For ambiguous connectors you may propose an independently editable inferred component, label evidence_status=inferred or ambiguous, and record alternative ownership. Never call inferred identity directly observed. '
            'Then select_detail(view_id,pixel_xy_1000,reason) binds your selected material pixel to measured depth. '
            'Use observe_detail(target_id,azimuth_deg,elevation_deg,distance_m,reason) through execute_control to acquire a better resolved local view; allowed standoff .22..42 m. '
            'With useful feasible actions and remaining views, continue rather than finishing an incomplete asset. '
            'Keep reasoning, control code and final text concise. Use current checked view options if available; do not repeat rejected motions.\n'
            'The task tools are already installed; no discovery call is needed. Through functions.exec call '
            'tools.mcp__active_reconstruction__execute_control({code,state_version,configuration_sha256}), '
            'reconstruct({voxel_m?}), inspect_asset({}), record_review({defects,next_action,reason,target_region?}), '
            'edit_asset({code,reason,stage}), inspect_view({view_id}), select_detail({view_id,pixel_xy_1000,reason}), observe({}), memory({}), save_lesson({name,diagnosis,evidence_sequence}), or finish({reason}); '
            'all share the mcp__active_reconstruction__ prefix. Return text contents with text(c.text) and images with image(c). '
            'When building or editing, await that tool and inspect_asset in the same exec, then emit the inspection images for review. '
            'Use yield_time_ms=60000 for exec/wait on slow local tools; the host waits locally without repeated provider polling.\n'
            +hints+'\nUse these primitive signatures through execute_control, not as your final answer.\nCURRENT INPUT: '+json.dumps({
            'snapshot':self.snapshot,'observation':prompt_observation(self.observation),'configuration':self.memory.configuration,
            'phase':observation['phase'],'purpose':self.purpose,
            'accepted_views':self.last_state.get('accepted_held_views',0),'asset_exists':self.latest_asset is not None,
            'asset_versions':self.asset_rounds,'last_review':self.last_review,'remaining_views':self.last_state.get('remaining_views'),
            'episode_lessons':self.memory.episode_lessons(),
            'recent_tool_outcomes':[{k:e[k] for k in ('tool','status','state_version','result') if k in e and (k!='result' or e.get('status')=='failed')}
                                    for e in self.memory.events[-6:] if e['kind']=='tool_result'],
            'remaining_decision_turns':self.max_turns-self.calls}))
        instructions_path=ROOT/'prompts/codex_harness.txt'
        if rgb_control:
            from harness.rgb_control import PROMPT,INSPECTION_PROMPT
            instructions=INSPECTION_PROMPT if self.purpose=='reconstruction' else PROMPT
            if observation.get('task_stage')=='fixed_reconstruction':
                from harness.rgb_control import FIXED_RECONSTRUCTION_PROMPT
                instructions=FIXED_RECONSTRUCTION_PROMPT
                if observation.get('input_mode')=='raw_observations':
                    from harness.rgb_control import RAW_RECONSTRUCTION_PROMPT
                    instructions=RAW_RECONSTRUCTION_PROMPT
                    if observation.get('construction_mode')=='program':
                        from harness.rgb_control import PROGRAM_RECONSTRUCTION_PROMPT
                        instructions=PROGRAM_RECONSTRUCTION_PROMPT
            instructions_path=self.directory/'rgb_instructions.txt'
            instructions_path.write_text(instructions)
            prompt=instructions+'\nCURRENT INPUT: '+json.dumps({
                'snapshot':self.snapshot,'observation':self.observation,
                'configuration':self.memory.configuration,
                'episode_lessons':self.memory.episode_lessons(),
                'prior_execution_examples':self.memory.prior_examples(),
                'recent_tool_outcomes':self.memory.recent_tool_outcomes(),
                'operating_workflows':workflow_context(self.purpose,observation.get('task_stage'),construction_mode=observation.get('construction_mode')),
                'session_handoff':{'strategy':self.session_strategy,'continued_thread':self.threads.get(self.purpose) if self.session_strategy=='resume-purpose' else None,
                    'instruction':'Current measured state and state_version supersede earlier snapshots. Do not replay an old submitted action. Retain prior reasoning and unresolved defects; verify them against current feedback.'},
                'recent_evidence':[e for e in self.memory.events if e.get('purpose')==self.purpose and e['kind']=='depth_inspection'][-2:]})
        (self.turn/'prompt.txt').write_text(prompt)
        binary=shutil.which('codex')
        if not binary:raise AgentAPIError('Codex CLI unavailable')
        config={**provider_settings(self.authentication,self.proxy),
            'model_instructions_file':str(instructions_path),
            'model_reasoning_effort':self.config.reasoning_effort,
            'features.shell_tool':False,'features.unified_exec':False,'features.apps':False,
            'mcp_servers.active_reconstruction.command':PYTHON,
            'mcp_servers.active_reconstruction.args':[str(ROOT/'scripts/codex_tools.py'),str(self.turn)],
            'mcp_servers.active_reconstruction.required':True,
            'mcp_servers.active_reconstruction.default_tools_approval_mode':'approve',
            'mcp_servers.active_reconstruction.tool_timeout_sec':1100}
        # The user explicitly authorized these task-specific simulator tools.
        # Approval applies only to this server for this invocation; robot checks
        # remain mandatory and global Codex trust/configuration is unchanged.
        command=[binary,'exec','--ignore-user-config','--skip-git-repo-check','--json','--sandbox','read-only',
            '--cd',str(self.directory),'--model',self.config.model,'--output-last-message',str(self.turn/'final.txt')]
        for key,value in config.items():command+=['-c',key+'='+json.dumps(value)]
        # Resume only this purpose's thread; manipulation images cannot leak
        # into the reconstruction conversation. Host state checks still apply.
        resumed_thread=self.threads.get(self.purpose) if self.session_strategy=='resume-purpose' else None
        if resumed_thread:command+=['resume',resumed_thread]
        (self.turn/'session_route.json').write_text(json.dumps(dict(strategy=self.session_strategy,purpose=self.purpose,resumed_thread=resumed_thread),indent=2))
        for path in self.images:command+=['--image',str(path)]
        command+=['-']
        env=cli_environment(self.authentication)
        started=time.monotonic()
        with (self.turn/'events.jsonl').open('w') as events,(self.turn/'stderr.log').open('w') as errors:
            os.chmod(events.name,0o600);os.chmod(errors.name,0o600)
            process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=events,stderr=errors,text=True,env=env,
                                     start_new_session=True)
            (self.turn/'process_launch.json').write_text(json.dumps(dict(pid=process.pid,host_pid=os.getpid(),
                started_unix=time.time(),purpose=self.purpose,resumed_thread=resumed_thread),indent=2))
            process.stdin.write(prompt);process.stdin.close();handled=set()
            try:
                while process.poll() is None:
                    # The proxy has already refused further paid work. End the
                    # CLI boundary locally instead of waiting for client retry
                    # backoff or its stream timeout; the reason is raised below.
                    if getattr(self.proxy,'budget_stop_reason',None):break
                    if time.monotonic()-started>1200:raise TimeoutError('Codex tool boundary timeout')
                    for request in sorted((self.turn/'requests').glob('*.json')):
                        if request.name in handled:continue
                        handled.add(request.name);value=json.loads(request.read_text())
                        try:
                            with self.proxy.local_tool():
                                response=self._tool(value['name'],value['arguments'])
                            summary=({k:response[k] for k in ('state_version','configuration_sha256','purpose','event_count') if k in response}
                                if value['name'] in ('observe','memory') else {k:v for k,v in response.items() if k!='_images'})
                            self.memory.record('tool_result',{'tool':value['name'],'status':'completed','result':summary})
                        except Exception as exc:
                            response={'error':type(exc).__name__,'reason':str(exc)[:400],
                                      'end_turn_now':False,'action_submitted':False,
                                      'instruction':'The rejected operation did not submit robot motion. Correct the error using current images, robot state and tool feedback; do not repeat identical code.'}
                            self.memory.record('tool_result',{'tool':value['name'],'status':'failed','result':response})
                        target=self.turn/'responses'/request.name;temp=target.with_suffix('.tmp')
                        temp.write_text(json.dumps(response));temp.replace(target)
                    if self.submitted is not None:
                        # This turn ends at the explicit tool handoff, not at a
                        # second model request merely announcing the submission.
                        time.sleep(.2);break
                    time.sleep(.1)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
                (self.turn/'process_terminal.json').write_text(json.dumps(dict(pid=process.pid,
                    process_wait_completed=True,returncode=process.returncode),indent=2))
        usage=None;stream_interrupted=False;current_thread=None
        for line in (self.turn/'events.jsonl').read_text().splitlines():
            try:event=json.loads(line)
            except ValueError:continue
            if event.get('type')=='thread.started':
                current_thread=event['thread_id'];self.threads[self.purpose]=current_thread
            if event.get('type')=='turn.completed':usage=event.get('usage')
            if event.get('type') in ('error','turn.failed'):
                message=str(event.get('message') or event.get('error',{}).get('message',''))
                stream_interrupted |= 'stream disconnected before completion' in message.lower()
        persisted=None
        if self.authentication=='chatgpt' and current_thread:
            from harness.account_usage import persisted_usage
            persisted=persisted_usage(current_thread)
            if persisted:
                cumulative=dict(persisted['usage']);before=self.thread_usage_totals.get(current_thread,{})
                persisted=dict(persisted,cumulative_thread_usage=cumulative,
                    usage={k:max(0,v-before.get(k,0)) for k,v in cumulative.items()},
                    scope='Increment since this harness last recorded the same thread. Cumulative totals retained separately; unfinished responses may remain unreported.')
                self.thread_usage_totals[current_thread]=cumulative
                (self.turn/'account_usage.json').write_text(json.dumps(persisted,indent=2))
                usage=persisted['usage']
        result={'turn':self.calls,'purpose':self.purpose,'model':self.config.model,'usage':usage,
            'authentication':self.authentication,'provider_request_count':None if self.authentication=='chatgpt' else self.proxy.requests,
            'usage_scope':persisted['scope'] if persisted else ('CLI terminal aggregate when reported; otherwise unknown' if self.authentication=='chatgpt' else 'accounting proxy ledger'),
            'account_rate_limits':persisted.get('rate_limits') if persisted else None,
            'returncode':process.returncode,'elapsed_s':time.monotonic()-started,
            'action_submitted':self.submitted,'state_version':self.memory.version,
            'expected_executor_handoff':self.submitted is not None}
        with (self.directory/'turns.jsonl').open('a') as stream:stream.write(json.dumps(result)+'\n')
        if self.submitted is None:
            if getattr(self.proxy,'budget_stop_reason',None):
                from runtime.request_budget import BudgetExceeded
                self.failures+=1;self.last_error=self.proxy.budget_stop_reason
                raise BudgetExceeded(self.last_error)
            # Only retry an observed transport interruption before any action
            # handoff and after read-only tools. The simulator remains paused;
            # builds/edits and accepted controls must never be replayed.
            read_only={'observe','memory','inspect_depth','inspect_depth_many','inspect_capture_depth','inspect_correspondence','inspect_asset','inspect_view','inspect_components','inspect_capture_mask','compare_asset_versions'}
            requested=[json.loads(p.read_text()).get('name') for p in (self.turn/'requests').glob('*.json')]
            upstream_status=getattr(self.proxy,'upstream_http_status',None)
            hard_quota=getattr(self.proxy,'upstream_error_code',None) in ('insufficient_quota','billing_hard_limit_reached')
            retry_delay=getattr(self.proxy,'retry_after_seconds',None)
            retryable_transport=stream_interrupted or upstream_status in (502,503,504) or (upstream_status==429 and retry_delay is not None and not hard_quota)
            if retryable_transport and set(requested)<=read_only and not _decision_retry and self.calls<self.max_turns:
                feedback={'reason':'upstream_http_'+str(upstream_status) if upstream_status else 'stream_disconnected_before_completion','robot_motion_executed':False,
                          'previous_turn':self.calls,'read_only_tools':requested,'wait_seconds':retry_delay if upstream_status==429 else 0,
                          'instruction':'The transport ended before an action was submitted. Physical state is unchanged. This is the single retry; choose your next action from the same measured evidence.'}
                self.memory.record('transport_retry',feedback)
                if upstream_status==429 and retry_delay:time.sleep(retry_delay)
                return self.act({**self.observation,'transport_retry':feedback},image_paths,_decision_retry=True)
            # Some CLI turns finish immediately after a rejected tool. Permit
            # one explicit correction on the unchanged, paused physical state;
            # never replay an accepted action or turn a transport failure into
            # an unbounded paid retry loop.
            if process.returncode==0 and self.rejected_control_codes and not _decision_retry and self.calls<self.max_turns:
                feedback={'rejected_controls':[{'code':code,'reason':reason} for code,reason in self.rejected_control_codes.items()],
                          'robot_motion_executed':False,'instruction':'Previous CLI ended without a valid action. Correct the rejected code; this is the one permitted continuation.'}
                self.memory.record('decision_correction',feedback)
                return self.act({**self.observation,'decision_correction':feedback},image_paths,_decision_retry=True)
            self.failures+=1;self.last_error='codex_turn_did_not_submit_action'
            failure=AgentAPIError(self.last_error)
            failure.stop_reason=('provider_http_'+str(upstream_status) if upstream_status else 'codex_stream_interrupted' if stream_interrupted else
                'control_validation_repair_exhausted' if self.rejected_control_codes else 'codex_no_action')
            raise failure
        self.successes+=1;return self.submitted

    def finalize(self,images):
        return self.act({'phase':'final_review','goal':'Physical view budget is exhausted. Reconstruct if needed, inspect current asset, edit only if supported, record review, then finish. No further motion allowed.'},images)

    def close(self):
        # Also retain terminal execution feedback when failure prevents another
        # model boundary; never let the memory end at 'action submitted'.
        meta_path=self.output/'metadata.json'
        if meta_path.exists():
            meta=json.loads(meta_path.read_text())
            self.memory.record('episode_outcome',{k:meta.get(k) for k in (
                'episode_status','failure_reason','grasp_success','held_views_accepted','frames')})
        (self.directory/'summary.json').write_text(json.dumps({'codex_turns':self.calls,
            'session_strategy':self.session_strategy,
            'authentication':self.authentication,
            'provider_requests':self.proxy.requests,'threads_by_camera_purpose':self.threads,
            'asset_versions':self.asset_rounds,'latest_asset':str(self.latest_asset) if self.latest_asset else None,
            'reviews':self.reviews,'agent_requested_finish':self.finished,'full_asset_accepted':None,
            'acceptance_status':'not_assessed',
            'control_scope':('Unknown-extrinsic, agent-selected arm/gripper actions; no perception/registration gate.'
                if self.memory.configuration.get('no_camera_calibration') else
                'Historical calibrated control and asset tools; deterministic registration/grasp phases.')},indent=2))
        self.proxy.close()
