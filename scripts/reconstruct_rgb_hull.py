"""Frozen-input RGB geometry baseline, evaluated only after mesh construction."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,json,os,subprocess,sys
from pathlib import Path
from geometry.rgb_visual_hull import reconstruct
from sensing.viga_observations import prepare_views
from policy.viga_adapter import BLENDER


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--voxel',type=float,default=.00065)
    p.add_argument('--output-dir',type=Path);p.add_argument('--free-height',action='store_true');p.add_argument('--mvs-dir',type=Path)
    p.add_argument('--skip-evaluation',action='store_true');p.add_argument('--evaluation-reference',type=Path)
    p.add_argument('--mask-hole-max-pixels',type=int,default=0)
    p.add_argument('--texture-quality',choices=['gutters','protected_clean'],default='gutters')
    p.add_argument('--fusion-rule',choices=['auto','median_zero_surface'],default='auto')
    p.add_argument('--silhouette-consistent-depth',action='store_true')
    p.add_argument('--part-fit',type=Path,action='append',default=[])
    args=p.parse_args();source=args.source.resolve()
    if json.loads((source/'status.json').read_text())['state']!='completed':raise ValueError('Freeze source before independent reconstruction')
    output=(args.output_dir or source/'evaluation/rgb_visual_hull_calibrated').resolve();output.mkdir(parents=True,exist_ok=False)
    mesh,records,report=reconstruct(source,args.voxel,not args.free_height,args.mvs_dir,args.mask_hole_max_pixels,args.fusion_rule,args.silhouette_consistent_depth,args.part_fit);mesh.export(output/'measured_hull.ply')
    (output/'geometry_evidence.json').write_text(json.dumps(report,indent=2))
    calibration=prepare_views(source,output,8)
    if args.mvs_dir:
        protocol=json.loads((args.mvs_dir/'protocol.json').read_text())
        records=[r['source_record'] for r in protocol['records']]
    if (source/'snapshot.json').exists():
        clean_keys={tuple(k) for k in json.loads((source/'snapshot.json').read_text())['clean_reference_keys']}
        records=[dict(r,clean_geometry_reference=(r['step'],r['camera']) in clean_keys) for r in records]
    calibration.update(appearance_mode='observed_rgb',texture_quality=args.texture_quality,color_observations=records,geometry_diagnostics=True)
    (output/'cameras.json').write_text(json.dumps(calibration,indent=2))
    # Trusted local export wrapper; this path points ONLY to the observation-
    # derived mesh above. No source asset or GT is opened during reconstruction.
    (output/'build.py').write_text('import bpy\nbpy.ops.wm.ply_import(filepath='+repr(str(output/'measured_hull.ply'))+')\nfor obj in bpy.context.scene.objects:\n    if obj.type=="MESH":\n        for face in obj.data.polygons: face.use_smooth=True\n')
    learned=bool(args.mvs_dir and protocol.get('learned_depth_used'))
    meta={'framework':'DA3 calibrated RGB + silhouette geometry' if learned else 'Calibrated RGB MVS + silhouette geometry' if args.mvs_dir else 'RGB silhouette measurement baseline','source':str(source),'episode_status':'running','api_calls':0,'gt_used_for_generation':False,
        'learned_depth_used':learned,'sensor_depth_used':False,
        'sensor_mode':'rgb','quality_status':'unreviewed','robot_reexecuted':False}
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
    env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    with (output/'render.log').open('w') as log:
        subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2','--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(output/'build.py'),str(output/'renders'),str(output/'scene.blend'),str(output/'cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=900)
    meta['episode_status']='completed';(output/'metadata.json').write_text(json.dumps(meta,indent=2))
    if args.skip_evaluation:
        print(json.dumps({'output':str(output),'generation_completed':True,'evaluation_performed':False}),flush=True);return
    # Generation is finished; independent evaluation is now allowed to read GT.
    from reconstruction import save_report
    import trimesh
    actual=trimesh.load(output/'mesh.ply',force='mesh',process=False)
    reference=(args.evaluation_reference or source).resolve()
    metrics=save_report(actual,output/'mesh.ply',reference/'gt_mesh.ply');(output/'metrics.json').write_text(json.dumps(metrics,indent=2))
    from evaluate_canonical import evaluate
    evaluate(output,reference)
    subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_lpips.py'),'--runs',str(output)],check=True)
    print(json.dumps({'source':source.name,'CD_mm':metrics['chamfer_mean_m']*1000,'F5':metrics['fscore_at_5mm'],'report':str(output)}),flush=True)


if __name__=='__main__':main()
