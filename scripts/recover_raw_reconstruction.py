"""Resume recorded raw-task interruptions without resetting the original work budget."""
from _bootstrap import ROOT
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from runtime.transport_failure import connection_failure


def interrupted_checkpoint(source,job):
    """Recover only pre-build state when SIGTERM prevented final metadata."""
    terminal=json.loads((job/'process_terminal.json').read_text())
    if not terminal.get('process_wait_completed') or not (terminal.get('interruption_signal') or terminal.get('returncode',0)<0):
        raise ValueError('A recorded process interruption is required')
    import psutil
    for process in psutil.process_iter(['cmdline']):
        cmd=process.info['cmdline'] or []
        if cmd and ('codex' in Path(cmd[0]).name or any(Path(s).name=='codex_tools.py' for s in cmd)) and any(str(source/'harness') in s for s in cmd):
            if process.status()!=psutil.STATUS_ZOMBIE:raise ValueError('Original CLI/tool service still alive')
    packet=json.loads((source/'harness/turn_01/input.json').read_text())
    versions=packet['observation']['asset_status']['asset_versions']
    if versions or list((source/'unknown_workspace').glob('asset_*')):
        raise ValueError('Pre-build recovery cannot infer the selection of an interrupted geometry edit')
    events=[]
    for line in (source/'harness/turn_01/events.jsonl').read_text().splitlines():
        try:events.append(json.loads(line))
        except ValueError:pass
    thread=next((e['thread_id'] for e in events if e.get('type')=='thread.started'),None)
    if not thread:raise ValueError('Original task thread was not recorded')
    elapsed=max(0,(job/'process_terminal.json').stat().st_mtime-(source/'raw_input_audit.json').stat().st_mtime)
    return dict(episode_status='interrupted',asset_versions=versions,selected_asset=None,reviews=[],
        modeling_elapsed_s=elapsed,failure=dict(type='ProcessInterrupted',detail=terminal),
        restored_thread=thread,original_task=packet['observation']['task']),terminal


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--interrupted-job',type=Path,help='Recorded terminal job for a pre-build signal interruption')
    p.add_argument('--dependency-repair',action='store_true',help='Continue a pre-build task whose tool errors prove the missing SAM weight path')
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    if a.dependency_repair:
        from project_paths import WORKSPACE
        meta=json.loads((source/'metadata.json').read_text())
        events=[json.loads(s) for s in (source/'harness/memory/events.jsonl').read_text().splitlines()]
        failures=[e for e in events if e.get('tool')=='revise_capture_mask' and e.get('status')=='failed'
            and 'FileNotFoundError' in str(e.get('result')) and 'sam2.1_hiera_small.pt' in str(e.get('result'))]
        if meta.get('selected_asset') or meta['asset_versions'] or not failures:
            raise ValueError('Expected a proved pre-build missing-weight failure')
        weight=WORKSPACE/'code/active_reconstruction_agent/weights/sam2.1_hiera_small.pt'
        if not weight.is_file():raise ValueError('Shared SAM dependency is still unavailable')
        evidence=dict(kind='nested_workspace_path_repaired',failed_tool_calls=len(failures),resolved_weight=str(weight))
    elif a.interrupted_job:meta,evidence=interrupted_checkpoint(source,a.interrupted_job.resolve())
    else:
        meta=json.loads((source/'metadata.json').read_text());evidence=connection_failure(source)
        if meta['episode_status']!='failed' or not evidence or (meta.get('failure') or {}).get('type') not in ('TimeoutError','AgentAPIError'):
            raise ValueError('Resume only a failed raw task with recorded connection errors')
    packet=json.loads((source/'harness/turn_01/input.json').read_text())
    limit=packet['observation']['asset_status']['asset_version_limit']
    if not meta.get('original_task'):meta['original_task']=packet['observation'].get('task','')
    if not meta.get('restored_thread'):
        for line in (source/'harness/turn_01/events.jsonl').read_text().splitlines():
            try:event=json.loads(line)
            except ValueError:continue
            if event.get('type')=='thread.started':meta['restored_thread']=event['thread_id'];break
    if meta['asset_versions']>=limit:raise ValueError('The original asset version budget is exhausted')
    out.mkdir(parents=True,exist_ok=False);os.environ['HARNESS_EXPERIENCE_LIBRARY']=''
    from harness.codex_agent import CodexHarnessAgent
    from harness.uncalibrated_workspace import UncalibratedWorkspace
    from codex_raw_reconstruct import modeling_status
    construction_mode=meta.get('construction_mode',packet['observation'].get('construction_mode','measured'))
    if construction_mode not in ('measured','program'):raise ValueError('Unknown original construction mode')
    workspace_type=UncalibratedWorkspace
    if construction_mode=='program':
        from harness.program_workspace import ProgramWorkspace
        workspace_type=ProgramWorkspace
    w=workspace_type(out,None,max_versions=limit,fixed_input=True)
    shutil.copytree(source/'unknown_workspace',w.root,dirs_exist_ok=True)
    w.records=json.loads((w.root/'inputs.json').read_text())['records'];w.versions=meta['asset_versions']
    for row in w.records:
        path=Path(row['mask_npy'])
        if path.is_relative_to(source/'unknown_workspace'):row['mask_npy']=str(w.root/path.relative_to(source/'unknown_workspace'))
    (w.root/'inputs.json').write_text(json.dumps(dict(camera_extrinsics='unknown',records=w.records),indent=2))
    w.mask_attempt_limit=len(w.records)+12;w.reviews=meta.get('reviews',[])
    if meta['selected_asset']:
        w.latest=w.root/Path(meta['selected_asset']).name
        if not (w.latest/'candidate.ply').is_file():raise ValueError('Checkpoint asset missing')
    shutil.copy2(source/'raw_input_audit.json',out/'raw_input_audit.json')
    continuation=dict(source=str(source),source_metadata_sha256=hashlib.sha256((source/'metadata.json').read_bytes()).hexdigest() if (source/'metadata.json').exists() else None,
        interruption_evidence=evidence,interruption_kind='dependency' if a.dependency_repair else 'process_signal' if a.interrupted_job else 'connection',
        original_versions_used=w.versions,original_version_limit=limit,
        construction_mode=construction_mode,
        raw_photos_unchanged=True,saved_masks_reused=True,checkpoint_supplied_to_continuation=w.latest is not None,
        new_uninterrupted_run=False,GT_input=False,prior_attempt_preserved=True)
    (out/'continuation.json').write_text(json.dumps(continuation,indent=2))
    agent=CodexHarnessAgent(out,dict(robot='none_in_fixed_photo_task',no_camera_calibration=True,
        scope='Continuation of a raw-observation task after connection failure, retaining its remaining asset-version budget'))
    agent.uncalibrated_workspace=w;agent.latest_asset=w.latest;agent.asset_rounds=w.versions
    if meta.get('restored_thread'):
        agent.threads['reconstruction']=meta['restored_thread']
        from harness.account_usage import persisted_usage
        usage=persisted_usage(meta['restored_thread'])
        if usage:agent.thread_usage_totals[meta['restored_thread']]=usage['usage']
        (out/'original_checkpoint.json').write_text(json.dumps(meta,indent=2))
    started=time.monotonic();status='failed';failure=None
    try:
        agent.act(dict(phase='rgb_control',camera_purpose='reconstruction',task_stage='fixed_reconstruction',
            input_mode='raw_observations',construction_mode=construction_mode,
            task='Continue this raw-observation task after a recorded '+('missing shared dependency, now repaired' if a.dependency_repair else 'host-process interruption' if a.interrupted_job else 'service connection failure')+'. Current tool service and workspace are active. Original submitted requests are not replayed. Saved masks are confirmed by the current asset_status; segment only pending views unless images support a correction. Retain the original version budget and source-only structure plan. '+meta['original_task'],
            depth_inspection_available=False,saved_capture_depth_available=True,source_view_ids=[r['id'] for r in w.records],
            capture_count=len(w.records),asset_status=w.status(),prior_generation_reviews=w.reviews),[])
        status=modeling_status(agent,w)
    except Exception as error:failure=dict(type=type(error).__name__,detail=str(error)[:1000])
    finally:
        authored=False
        if w.latest:
            for src,dst in [('candidate.ply','mesh.ply'),('mesh.obj','mesh.obj'),('scene.blend','scene.blend')]:shutil.copy2(w.latest/src,out/dst)
            authored=(w.latest/'construction.json').is_file()
        result=dict(episode_status=status,failure=failure,framework='Codex raw-observation task with recorded interruption continuation',
            construction_mode=construction_mode,
            model=agent.config.model,reasoning_effort=agent.config.reasoning_effort,agent_turn_finished=agent.finished,
            part_construction_status='exported_unverified' if authored else 'not_delivered',
            supplied_initial_mesh=False,recovery_checkpoint_supplied=continuation['checkpoint_supplied_to_continuation'],
            camera_extrinsics_supplied=False,GT_online=False,robot_acquisition=False,acquisition_cost_included=False,
            modeling_elapsed_s=meta['modeling_elapsed_s']+time.monotonic()-started,recovery_elapsed_s=time.monotonic()-started,
            asset_versions=w.versions,selected_asset=str(w.latest) if w.latest else None,
            selected_asset_agent_authored_parts=authored,full_asset_accepted=None,harness_workflow_release=agent.workflow_release,
            reviews=w.reviews,continuation_source=str(source),original_attempt_in_cost=True)
        (out/'metadata.json').write_text(json.dumps(result,indent=2));agent.close();print(json.dumps(result))
    if status=='failed':raise SystemExit(1)


if __name__=='__main__':main()
