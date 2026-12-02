"""Agent modeling from raw photos/depth, without an externally supplied mesh."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,shutil,time
from pathlib import Path
import numpy as np
from sensing.uncalibrated_input import load_pose_free,ALLOWED


def prepare_raw_inputs(source,workspace):
    data=json.loads(Path(source).read_text());records=[];evidence=[]
    if set(data)-{'camera_extrinsics','records'} or data.get('camera_extrinsics')!='unknown':
        raise ValueError('Raw input must declare unknown extrinsics and contain only sensor records')
    if not 2<=len(data['records'])<=12:raise ValueError('Choose 2..12 raw views')
    for record in data['records']:
        if set(record)-ALLOWED:raise ValueError('Extrinsic or undeclared fields in raw input')
        row=dict(record);depth=np.load(row['depth_npy'])
        mask=workspace.root/f'pending_mask_{row["id"]:03d}.npy'
        np.save(mask,np.ones(depth.shape,dtype=bool))
        row.update(mask_npy=str(mask),mask_source='pending_agent_segmentation')
        records.append(row)
        evidence.append(dict(id=row['id'],rgb_sha256=hashlib.sha256(Path(row['rgb']).read_bytes()).hexdigest(),
            depth_sha256=hashlib.sha256(Path(row['depth_npy']).read_bytes()).hexdigest(),
            intrinsics=row['intrinsics']))
    workspace.records=records
    # Initial raw-image segmentation must not consume the twelve corrections
    # available to a task that already received segmented captures.
    workspace.mask_attempt_limit=len(records)+12
    path=workspace.root/'inputs.json'
    path.write_text(json.dumps(dict(camera_extrinsics='unknown',records=records),indent=2))
    load_pose_free(path)  # Validate generated placeholders; no old mask is needed.
    return evidence


def modeling_status(agent,workspace):
    """A finished CLI turn can still have failed its named-part task."""
    if not agent.finished or (agent.submitted or {}).get('incomplete',False):return 'incomplete'
    if workspace.latest is None or not (workspace.latest/'construction.json').is_file():return 'incomplete'
    return 'completed'  # Construction exists; semantic quality is assessed separately.


def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--max-versions',type=int,default=6)
    p.add_argument('--construction-mode',choices=('measured','program'),default='measured',help='Program authors geometry without TSDF; optional DA3-based depth dimension measurements are recorded')
    p.add_argument('--part-plan',type=Path,help='Optional source-only generator hypothesis; separate development variant, not evaluator annotations')
    p.add_argument('--depth-dimension-check',action='store_true',help='Recorded program variant: request a source-depth dimension check after initial construction')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if a.depth_dimension_check and a.construction_mode!='program':p.error('Depth dimension check requires program construction')
    source_files=['scripts/codex_raw_reconstruct.py','src/harness/program_workspace.py',
        'src/harness/uncalibrated_workspace.py','src/harness/capture_depth.py','src/harness/rgb_control.py',
        'src/harness/tool_schema.py','scripts/reconstruct_unknown_extrinsics.py',
        'scripts/fit_program_depth.py','src/geometry/program_depth_fit.py','src/geometry/program_depth_residual.py','scripts/blender_unknown_asset.py']
    (out/'software_manifest.json').write_text(json.dumps(dict(recorded_before_generation=True,
        sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_files}),indent=2))
    os.environ['HARNESS_EXPERIENCE_LIBRARY']=''
    from harness.codex_agent import CodexHarnessAgent
    from harness.uncalibrated_workspace import UncalibratedWorkspace
    started=time.monotonic()
    if a.construction_mode=='program':
        from harness.program_workspace import ProgramWorkspace
        workspace=ProgramWorkspace(out,None,max_versions=a.max_versions,fixed_input=True)
    else:workspace=UncalibratedWorkspace(out,None,max_versions=a.max_versions,fixed_input=True)
    evidence=prepare_raw_inputs(a.inputs,workspace)
    (out/'raw_input_audit.json').write_text(json.dumps(dict(source_manifest=str(a.inputs.resolve()),
        supplied_mesh=False,supplied_camera_poses=False,supplied_masks=False,
        supplied_semantic_inventory=False,GT_online=False,raw_observations=evidence),indent=2))
    agent=CodexHarnessAgent(out,dict(robot='none_in_fixed_photo_task',no_camera_calibration=True,
        supplied_initial_mesh=False,construction_mode=a.construction_mode,scope='Agent measurement and Blender part construction from raw fixed RGB-D'))
    agent.uncalibrated_workspace=workspace
    status='failed';failure=None
    try:
        task='Construct a complete, meaningful named-part asset from the original observations. Use measurement tools as needed; review the actual generated geometry and report uncertainties.'
        if a.depth_dimension_check:
            task+=' This declared variant must attempt fit_program_dimensions after constructing an initial model. Choose complementary views, segment and inspect their masks first. Use at least three views when available. Inspect the proposed dimension changes, apply only if supported, and compare the resulting asset. If measurement fails, preserve the model and report the concrete failure; do not conceal it or call it a quality pass.'
        if a.part_plan:
            from harness.part_plan_input import part_plan_task
            task+=part_plan_task(a.part_plan,workspace.records)
        agent.act(dict(phase='rgb_control',camera_purpose='reconstruction',task_stage='fixed_reconstruction',
            input_mode='raw_observations',construction_mode=a.construction_mode,task=task,
            depth_inspection_available=False,saved_capture_depth_available=True,capture_count=len(workspace.records),
            source_view_ids=[r['id'] for r in workspace.records],asset_status=workspace.status()),[])
        status=modeling_status(agent,workspace)
    except Exception as exc:
        failure=dict(type=type(exc).__name__,detail=str(exc)[:1000])
    finally:
        authored=False
        if workspace.latest:
            for src,dst in [('candidate.ply','mesh.ply'),('mesh.obj','mesh.obj'),('scene.blend','scene.blend')]:
                if (workspace.latest/src).exists():shutil.copy2(workspace.latest/src,out/dst)
            authored=(workspace.latest/'construction.json').exists()
        meta=dict(episode_status=status,agent_turn_finished=agent.finished,
            part_construction_status='exported_unverified' if authored else 'not_delivered',
            failure=failure,framework='Codex raw-observation part construction',
            model=agent.config.model,reasoning_effort=agent.config.reasoning_effort,
            construction_mode=a.construction_mode,
            depth_dimension_check_requested=a.depth_dimension_check,
            supplied_initial_mesh=False,camera_extrinsics_supplied=False,GT_online=False,
            robot_acquisition=False,acquisition_cost_included=False,
            modeling_elapsed_s=time.monotonic()-started,asset_versions=workspace.versions,
            selected_asset=str(workspace.latest) if workspace.latest else None,
            selected_asset_agent_authored_parts=authored,full_asset_accepted=None,
            source_only_part_plan=str(a.part_plan.resolve()) if a.part_plan else None,
            planning_cost_recorded_separately=str(a.part_plan.parent) if a.part_plan else None,
            harness_workflow_release=agent.workflow_release,reviews=workspace.reviews)
        (out/'metadata.json').write_text(json.dumps(meta,indent=2));agent.close();print(json.dumps(meta))
    if status=='failed':raise SystemExit(1)


if __name__=='__main__':main()
