"""Fit existing circular cuts from fixed clean RGB; validate actual Blender before GT."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image
from geometry.rgb_aperture_fit import SolidProgram,fit,overlap_scores,rendered_mask
from policy.viga_adapter import BLENDER,validate_scene_code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--global-fit',type=Path)
    parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--max-evaluations',type=int,default=1200)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();source=args.source.resolve()
    if json.loads((source/'metadata.json').read_text()).get('episode_status')!='completed':raise ValueError('Freeze generation before fitting')
    output=args.output.resolve() if args.output else source/'evaluation/rgb_aperture_fit';output.mkdir(exist_ok=False)
    try:execute(args,source,output)
    except Exception as error:
        (output/'failure.json').write_text(json.dumps({'error_type':type(error).__name__}))
        (output/'status.json').write_text(json.dumps({'state':'failed','accepted':False,'error_type':type(error).__name__}))
        raise


def execute(args,source,output):
    code=(source/'accepted.py').read_text();validate_scene_code(code)
    calpath=source/'inputs/cameras.json';cal=json.loads(calpath.read_text())
    if cal.get('measurement_mesh'):raise ValueError('This tool only supports explicit solids')
    matrix=np.eye(4);baseline_root=source
    if args.global_fit:
        gf=json.loads(args.global_fit.read_text())
        if not gf.get('accepted') or gf.get('gt_used_for_fitting') is not False:raise ValueError('Need accepted observation-only global fit')
        if gf['source_mesh_sha256']!=hashlib.sha256((source/'mesh.ply').read_bytes()).hexdigest() or gf['source_calibration_sha256']!=hashlib.sha256(calpath.read_bytes()).hexdigest():raise ValueError('Global fit source mismatch')
        matrix=np.asarray(gf['applied_transform']);baseline_root=args.global_fit.resolve().parent
    files=['scripts/refine_rgb_apertures.py','src/geometry/rgb_aperture_fit.py','src/geometry/rgb_silhouette_fit.py','scripts/blender_solid_tools.py',
           'scripts/blender_viga_render.py','scripts/blender_observed_texture.py','scripts/blender_surface_atlas.py']
    hashes={}
    for name in files:
        dst=output/'source_snapshot'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
        hashes[name]=hashlib.sha256(dst.read_bytes()).hexdigest()
    (output/'source_sha256.json').write_text(json.dumps(hashes,indent=2))
    (output/'status.json').write_text(json.dumps({'state':'running','phase':'RGB_only_fit'}))
    clean=[v for v in cal['views'] if v.get('phase')=='pregrasp']
    masks=[np.asarray(Image.open(source/'inputs'/v['mask']))>127 for v in clean]
    program=SolidProgram(code)
    report=fit(program,clean,masks,matrix,max_evaluations=args.max_evaluations)
    report.update(source=str(source),source_code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                  source_calibration_sha256=hashlib.sha256(calpath.read_bytes()).hexdigest(),
                  mask_sha256={v['mask']:hashlib.sha256((source/'inputs'/v['mask']).read_bytes()).hexdigest() for v in clean})
    (output/'fit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    if not report['accepted_by_proxy']:
        (output/'status.json').write_text(json.dumps({'state':'completed','accepted':False,'reason':'RGB proxy did not improve'}));return
    prefix='rgb_original_cylinder = solid_cylinder\nrgb_hole_parameters = '+repr(report['overrides'])+'\n'
    prefix+='def solid_cylinder(name, axis, radius, axial_min, axial_max, center_uv=(0,0), segments=64):\n'
    prefix+='    if name in rgb_hole_parameters:\n        radius = rgb_hole_parameters[name]["radius"]\n        center_uv = rgb_hole_parameters[name]["center_uv"]\n'
    prefix+='    return rgb_original_cylinder(name, axis, radius, axial_min, axial_max, center_uv, segments)\n'
    code=prefix+'\n'+code
    code+='\nfrom mathutils import Matrix\nrgb_global_transform = Matrix('+repr(matrix.tolist())+')\n'
    code+='bpy.context.view_layer.update()\nfor rgb_object in list(bpy.context.scene.objects):\n    if rgb_object.type == "MESH":\n        rgb_object.matrix_world = rgb_global_transform @ rgb_object.matrix_world\n'
    validate_scene_code(code);(output/'accepted.py').write_text(code)
    # Keep the source texture mode during geometric validation.
    (output/'cameras.json').write_text(json.dumps(cal,indent=2))
    meta={'framework':'Bounded RGB aperture fit','source':str(source),'episode_status':'running',
          'api_calls':0,'sensor_mode':'rgb','GT_used_for_generation':False,'global_fit_source':str(args.global_fit) if args.global_fit else None}
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    env={k:v for k,v in os.environ.items() if not any(w in k.upper() for w in ('KEY','TOKEN','SECRET','AUTH'))}
    env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    with (output/'render.log').open('w') as log:
        subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
            '--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(output/'accepted.py'),str(output/'renders'),
            str(output/'scene.blend'),str(output/'cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=600)
    actual=[];baseline=[]
    for v,m in zip(clean,masks):
        candidate=rendered_mask(output/'renders'/f"view_{v['id']}.png")
        direct=baseline_root/'renders'/f"view_{v['id']}.png"
        paths=[direct] if direct.is_file() else [p for p in (baseline_root/'renders').glob(f"*/view_{v['id']}.png") if p.parent.name.isdigit()]
        # The global-fit asset has one render; otherwise use recorded accepted execution.
        if len(paths)>1:
            execution=json.loads((source/'metadata.json').read_text()).get('accepted_execution')
            if execution is None:raise ValueError('Ambiguous baseline render: supply global-fit asset')
            old=baseline_root/'renders'/str(execution)/f"view_{v['id']}.png"
        elif paths:old=paths[0]
        else:raise ValueError('Missing actual Blender baseline')
        baseline.append(overlap_scores(rendered_mask(old),m))
        actual.append(overlap_scores(candidate,m))
    before=np.array(baseline);after=np.array(actual)
    proxy_gap=float(np.max(np.abs(before[:,0]-np.asarray(report['baseline_scores'])[:,0])))
    hole_views=np.array([v['id'] in report['hole_evidence_view_ids'] for v in clean])
    accepted=bool(proxy_gap<.015 and after[hole_views,1].mean()>before[hole_views,1].mean()+.02 and np.min(after[:,0]-before[:,0])>=-.01)
    report.update(blender_baseline_scores=baseline,blender_candidate_scores=actual,proxy_baseline_foreground_max_gap=proxy_gap,
                  accepted_by_actual_RGB=accepted,GT_evaluation_started=False)
    (output/'fit.json').write_text(json.dumps(report,indent=2))
    meta.update(episode_status='completed',accepted_by_actual_RGB=accepted)
    (output/'metadata.json').write_text(json.dumps(meta,indent=2));(output/'status.json').write_text(json.dumps({'state':'completed','accepted':accepted}))
    if not accepted:print('Actual observed RGB gate rejected candidate; no GT evaluation',flush=True);return
    # All selection is finished before independent reference metrics are read.
    import trimesh
    from reconstruction import chamfer_and_fscore
    metrics=chamfer_and_fscore(trimesh.load(output/'mesh.ply',force='mesh',process=False),trimesh.load(args.reference_run/'gt_mesh.ply',force='mesh',process=False))
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2))
    from evaluate_canonical import evaluate
    evaluate(output,args.reference_run.resolve())
    subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_lpips.py'),'--runs',str(output)],check=True)
    report['GT_evaluation_started']=True;(output/'fit.json').write_text(json.dumps(report,indent=2))
    print('Completed RGB aperture fit and independent evaluation:',output,flush=True)


if __name__=='__main__':main()
