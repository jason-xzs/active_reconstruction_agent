"""Remove regenerable display/intermediate copies from a finished named run.

Preserves final deliverables, original accepted RGB/depth/masks, all model-round
accepted code/meshes/materials/calibration, API/actions/clearance evidence and
accepted render views used by offline metrics. Default is a dry run.
"""
from _bootstrap import ROOT
import argparse,json,shutil
from pathlib import Path
from runtime.recordings import rollout_stream
from background_job import process_identity


def candidates(run):
    run=Path(run).resolve()
    if run.parent!=(ROOT/'outputs').resolve() or run.is_symlink():raise ValueError('Only a direct named project output can be compacted')
    state=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {}
    if state.get('state') in ('queued','running','waiting_key'):raise ValueError('Run is not finished')
    if state.get('pid') and process_identity(state['pid'])==state.get('process_start'):raise ValueError('Run process is still live')
    if not (run/'online_history.json').exists():raise ValueError('This retention profile is for online runs only')
    history=json.loads((run/'online_history.json').read_text())
    if not history or not history[-1].get('model_dir'):raise ValueError('Latest accepted model must be identified before compaction')
    latest=(run/history[-1]['model_dir']).resolve()
    for required in ('mesh.obj','mesh.ply','mesh.glb','scene.blend','closed_loop.mp4','rollout.mp4','online_metrics.json'):
        if not (run/required).is_file():raise ValueError('Finalize the run before compaction: missing '+required)
    paths=[]
    if (run/'frames/rollout').exists():paths.append(run/'frames/rollout')
    for p in run.glob('*.log'):
        if p.name not in ('run.log',):paths.append(p)
    for p in run.glob('*.pid'):paths.append(p)
    for p in run.glob('*.blend[12]'):paths.append(p)
    for folder in sorted((run/'models').glob('round_*')):
        # A failed round may stop before metadata or rendering. Preserve its
        # failure/source evidence instead of treating it as an accepted model.
        metadata=folder/'metadata.json'
        if not metadata.is_file():continue
        meta=json.loads(metadata.read_text())
        if meta.get('episode_status')!='completed':continue
        accepted=str(meta.get('accepted_execution',1)) if meta.get('geometry_backend')=='rgbd-mesh' else str(meta['accepted_execution'])
        # The latest accepted Blender state is a continuation input, not a
        # regenerable display copy: PLY/code alone cannot restore its material.
        disposable=('mesh.glb','iterations.mp4','generator_memory.json','verifier_memory.json')
        if folder.resolve()!=latest:disposable+=('scene.blend',)
        for name in disposable:
            if (folder/name).exists():paths.append(folder/name)
        paths.extend(folder.glob('*.log'))
        # Numeric RGB-D renders are flat; code renders use numbered execution
        # directories. Keep flat views and the complete accepted execution,
        # including gray renders, rather than assuming every entry is a round.
        renders=folder/'renders'
        if renders.is_dir():
            paths.extend(directory for directory in renders.iterdir()
                if directory.is_dir() and directory.name.isdecimal() and directory.name!=accepted)
    return list(dict.fromkeys(paths))


def compact(run,apply=False):
    run=Path(run).resolve();paths=candidates(run)
    def size(p):return sum(q.stat().st_size for q in p.rglob('*') if q.is_file()) if p.is_dir() else p.stat().st_size
    rows=[{'path':str(p.relative_to(run)),'bytes':size(p)} for p in paths]
    report={'run':run.name,'apply':apply,'removed_bytes':sum(r['bytes'] for r in rows),'paths':rows,
        'retained':'Final deliverables, original accepted observation RGB/depth/masks, per-round accepted mesh/code/texture/inputs/renders, robot actions/policies/API/safety and geometry metrics',
        'rollout_replay':'MP4 + exact physics-step index; display only, never replaces reconstruction input RGB'}
    if apply:
        if (run/'frames/rollout').exists():
            rollout_stream(run)
            import imageio.v2 as imageio
            reader=imageio.get_reader(run/'rollout.mp4')
            try:
                n=reader.count_frames()
                if n!=len(json.loads((run/'rollout_index.json').read_text())['steps']):raise ValueError('Refusing to delete PNGs: video/index length differs')
                reader.get_data(n-1)
            finally:reader.close()
        for path in paths:
            if path.is_dir():shutil.rmtree(path)
            else:path.unlink()
        (run/'retention.json').write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--apply',action='store_true');a=p.parse_args()
    try:result=compact(a.run,a.apply)
    except (OSError,ValueError,KeyError) as e:raise SystemExit(str(e))
    print(json.dumps({'run':result['run'],'applied':a.apply,'reclaim_MiB':round(result['removed_bytes']/2**20,1),'entries':len(result['paths'])},indent=2))
