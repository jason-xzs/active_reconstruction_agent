"""Replay a rollout from PNGs or its compact MP4 plus exact step index."""
import json
from pathlib import Path
import imageio.v2 as imageio
from PIL import Image
import numpy as np


def recover_interrupted_metadata(run):
    """Recover display/evaluation metadata from persisted evidence after a crash.

    Never invent missing actions or a completed loop. Recovered fields are
    explicitly tagged, and the original failure and source manifest remain.
    """
    run=Path(run)
    if (run/'metadata.json').exists():return
    status=json.loads((run/'status.json').read_text())
    joined=json.loads((run/'robot_exit.json').read_text()) if (run/'robot_exit.json').exists() else {}
    if status.get('state') not in ('failed','stopped','completed') and not joined.get('process_wait_completed'):
        raise ValueError('Cannot recover metadata while robot is running')
    command=json.loads((run/'source_manifest.json').read_text())['command']
    def option(flag,default):
        values=[command[i+1] for i,v in enumerate(command[:-1]) if v==flag]
        return values[-1] if values else default
    def rows(name):
        file=run/name
        return [json.loads(l) for l in file.read_text().splitlines() if l.strip()] if file.exists() else []
    safety=rows('safety.jsonl');perception=rows('perception.jsonl')
    if not safety:raise ValueError('No measured robot log for interrupted-run recovery')
    held=[r for r in perception if r.get('held') and r.get('registration_valid') and r.get('lift_m',0)>.055]
    success=len(held)>=3 and held[-1]['step']-held[0]['step']>=24
    asset_path=option('--asset',None);asset=None
    if asset_path:
        asset_path=Path(asset_path);asset=json.loads(asset_path.read_text())
        asset['reference_mesh']=str((asset_path.parent/asset['reference_mesh']).resolve())
    history=json.loads((run/'online_history.json').read_text()) if (run/'online_history.json').exists() else []
    failure=json.loads((run/'failure.json').read_text()) if (run/'failure.json').exists() else {}
    meta={'episode_status':'failed','failure_reason':failure.get('reason','interrupted_before_final_metadata'),
        'object':asset.get('name') if asset else option('--object','teddy'),'asset':asset,
        'object_scale':float(option('--object-scale',1)),'sensor_mode':option('--sensor-mode','rgb'),
        'task':option('--task','full'),'sim_dt':1/120,'frames':max(r['step'] for r in safety),
        'grasp_success':success,'grasp_success_basis':'Recovered from spaced registered RGB-D/RGB lift observations; separate from full-loop success',
        'held_views_accepted':0,'explore_views':int(option('--explore-views',0)),
        'exploration_view_budget_fulfilled':False,'model_complete':False,'artifact_ready':False,
        'online_model_rounds':len(history),'oracle_object_pose_in_observations':False,'simulator_semantic_masks':False,
        'recording_recovery':{'posthoc':True,'missing_actions_not_reconstructed':not (run/'actions.json').exists(),
            'frame_step_is_last_persisted_sample':True,'evidence':['source_manifest.json','safety.jsonl','perception.jsonl','online_history.json','failure.json'],
            'scope':'Incomplete episode display recovery. No new robot execution, model generation or success-rate trial.'}}
    (run/'metadata.json').write_text(json.dumps(meta,indent=2))


def ensure_rollout_video(run):
    """Recover the display video if export failed after physics finished."""
    run=Path(run)
    if (run/'rollout.mp4').is_file():return
    fps,frames=rollout_stream(run)
    if frames is None:raise ValueError('No original rollout frames/video to finalize')
    count=0
    with imageio.get_writer(run/'rollout.tmp.mp4',fps=fps,codec='libx264') as writer:
        for _,frame in frames:
            writer.append_data(np.asarray(frame) if isinstance(frame,Image.Image) else imageio.imread(frame))
            count+=1
    if not count:raise ValueError('Empty rollout recording')
    (run/'rollout.tmp.mp4').replace(run/'rollout.mp4')


def rollout_stream(run):
    run=Path(run);frames=sorted((run/'frames/rollout').glob('*.png'))
    if frames:
        steps=[int(f.stem) for f in frames]
        meta=json.loads((run/'metadata.json').read_text())
        stride=float(np.median(np.diff(steps))) if len(steps)>1 else 8
        fps=1/(meta.get('sim_dt',1/120)*stride)
        (run/'rollout_index.json').write_text(json.dumps({'steps':steps,'fps':fps,
            'source':'Original physical rollout; compressed video replay is display-only, never a model RGB input.'}))
        return fps,iter(zip(steps,frames))
    index=run/'rollout_index.json'
    if not index.exists() or not (run/'rollout.mp4').exists():return None,None
    data=json.loads(index.read_text())
    def stream():
        reader=imageio.get_reader(run/'rollout.mp4')
        try:
            if reader.count_frames()!=len(data['steps']):raise ValueError('Rollout index/video length mismatch')
            for i,step in enumerate(data['steps']):yield step,Image.fromarray(reader.get_data(i))
        finally:reader.close()
    return data['fps'],stream()
