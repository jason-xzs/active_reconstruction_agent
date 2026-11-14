"""Shared independent-camera evaluation for an already generated metric asset."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
from evaluate_asset_quality import quality


def evaluate(run,reference_run,reference_mesh=None):
    state=run/'status.json'
    # The owning reconstruction process may evaluate after generation while its
    # outer background job is still running. Its completed-generation metadata
    # is written before this call; external callers still cannot evaluate an
    # actively generating artifact.
    generated=json.loads((run/'metadata.json').read_text()).get('episode_status')=='completed'
    if state.exists() and json.loads(state.read_text()).get('state') in ('queued','running','waiting_key','waiting_retry') and not generated:
        raise ValueError('Canonical evaluation must follow generation')
    source=json.loads((reference_run/'metadata.json').read_text())
    if not (run/'mesh.obj').exists():raise ValueError('Missing metric material-bearing mesh.obj')
    if run!=reference_run:
        shutil.copy2(reference_run/'gt_mesh.ply',run/'gt_mesh.ply')
        frame=reference_run/'evaluation/reference_frame.json'
        if frame.exists():
            (run/'evaluation').mkdir(exist_ok=True);shutil.copy2(frame,run/'evaluation/reference_frame.json')
    reference=Path(reference_mesh).resolve() if reference_mesh else Path(source['asset']['reference_mesh']) if source.get('asset') else ROOT/'assets'/dict(
        cube='textured_cube.obj',doll='toy_doll.obj',teddy='scanned_teddy/teddy.obj')[source['object']]
    software=WORKSPACE/'omnisugar/software'
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
    env['LD_LIBRARY_PATH']=str(software.parent/'envs/isaac/lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    with (run/'comparison_render.log').open('w') as log:
        subprocess.run([str(software/'blender-4.5.3-linux-x64/blender'),'--background','--factory-startup','--threads','4',
            '--python-exit-code','2','--python',str(ROOT/'scripts/blender_asset_comparison.py'),'--','--run',str(run),
            '--reference',str(reference),'--scale',str(source.get('object_scale',1))],env=env,stdout=log,stderr=log,check=True,timeout=600)
    subprocess.run([sys.executable,str(ROOT/'scripts/assemble_asset_comparison.py'),'--run',str(run)],check=True)
    quality(run)


def full_evaluation(run,reference_run,reference_mesh=None):
    """Evaluate a frozen prediction; reference assets are read only afterward."""
    metadata=json.loads((run/'metadata.json').read_text())
    if metadata.get('episode_status')!='completed':raise ValueError('Generation must be completed')
    import trimesh
    from reconstruction import chamfer_and_fscore
    from evaluate_triangle_distance import metrics
    from evaluate_lpips import evaluate as lpips
    (run/'evaluation_provenance.json').write_text(json.dumps({
        'GT_used_for_generation':metadata.get('GT_used_for_generation'),
        'GT_evaluation_only':True,'generation_completed_before_evaluation':True,
        'prediction_sha256':hashlib.sha256((run/'mesh.ply').read_bytes()).hexdigest(),
        'explicit_reference_mesh':str(Path(reference_mesh).resolve()) if reference_mesh else None,
        'generation_protocol':metadata},indent=2))
    pred=trimesh.load(run/'mesh.ply',force='mesh',process=False)
    gt=trimesh.load(reference_run/'gt_mesh.ply',force='mesh',process=False)
    result=chamfer_and_fscore(pred,gt)
    (run/'metrics.json').write_text(json.dumps(result,indent=2))
    (run/'triangle_surface_metrics.json').write_text(json.dumps(metrics(pred,gt),indent=2))
    print(json.dumps(result),flush=True)
    evaluate(run,reference_run,reference_mesh);lpips([run])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--reference-run',type=Path,required=True)
    p.add_argument('--full',action='store_true',help='Also evaluate geometry and LPIPS after completed generation')
    p.add_argument('--reference-mesh',type=Path,help='Explicit offline appearance reference when an old run lacks object metadata; never reconstruction input')
    a=p.parse_args()
    (full_evaluation if a.full else evaluate)(a.run.resolve(),a.reference_run.resolve(),a.reference_mesh)
