"""Evaluate an observation-only global correction of a completed online asset."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image
import trimesh
from scipy.spatial import cKDTree
from geometry.rgb_silhouette_fit import fit
from policy.viga_adapter import validate_scene_code,BLENDER


def validate_rendered_fit(last,output,calibration):
    rows=[]
    for view in calibration['views']:
        if view.get('phase')!='pregrasp':continue
        observed=np.asarray(Image.open(last/'inputs'/view['mask']))>127
        rendered=np.asarray(Image.open(output/'renders'/f"view_{view['id']}.png").getchannel('A'))>127
        rows.append({'view_id':view['id'],'blender_iou':float((observed&rendered).sum()/max(1,(observed|rendered).sum()))})
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--reference-run',type=Path,help='Ended physical episode for offline evaluation of a static code replay')
    a=parser.parse_args();source=a.source.resolve()
    if json.loads((source/'status.json').read_text())['state']!='completed':raise ValueError('Source must have finished')
    history=json.loads((source/'online_history.json').read_text()) if (source/'online_history.json').exists() else []
    last=source/history[-1]['model_dir'] if history else source
    reference=(a.reference_run or source).resolve()
    if not history and not a.reference_run:raise ValueError('Static model fit needs an explicit reference episode for later evaluation')
    output=source/'evaluation/rgb_silhouette_fit';output.mkdir(exist_ok=False)
    hashes={}
    for relative in ['scripts/refine_rgb_silhouette.py','src/geometry/rgb_silhouette_fit.py','scripts/blender_viga_render.py',
            'scripts/blender_observed_texture.py','scripts/blender_surface_atlas.py','scripts/blender_solid_tools.py']:
        dst=output/'source_snapshot'/relative;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,dst)
        hashes[relative]=hashlib.sha256(dst.read_bytes()).hexdigest()
    (output/'source_sha256.json').write_text(json.dumps(hashes,indent=2))
    calibration=json.loads((last/'inputs/cameras.json').read_text())
    mesh=trimesh.load(source/'mesh.ply',force='mesh',process=False)
    masks=[np.asarray(Image.open(last/'inputs'/v['mask']))>127 for v in calibration['views']]
    table=calibration['observed_initial_envelope']['calibrated_initial_table_plane_object_z_m']
    matrix,report=fit(mesh.vertices,mesh.faces,calibration['views'],masks,table)
    report.update(source=str(source),api_calls=0,
        source_mesh_sha256=hashlib.sha256((source/'mesh.ply').read_bytes()).hexdigest(),
        source_calibration_sha256=hashlib.sha256((last/'inputs/cameras.json').read_bytes()).hexdigest(),
        fit_mask_sha256={v['mask']:hashlib.sha256((last/'inputs'/v['mask']).read_bytes()).hexdigest()
                         for v in calibration['views'] if v.get('phase')=='pregrasp'})
    (output/'fit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    if not report['accepted']:return
    code=(last/'accepted.py').read_text()
    code+='\n# Global correction fitted only to acquired pregrasp RGB silhouettes.\nfrom mathutils import Matrix\n'
    code+='rgb_fit_transform = Matrix('+repr(matrix.tolist())+')\n'
    code+='bpy.context.view_layer.update()\nfor rgb_fit_object in list(bpy.context.scene.objects):\n'
    code+='    if rgb_fit_object.type == "MESH":\n        rgb_fit_object.matrix_world = rgb_fit_transform @ rgb_fit_object.matrix_world\n'
    validate_scene_code(code);(output/'accepted.py').write_text(code)
    if calibration.get('measurement_mesh'):
        shutil.copy2(last/'inputs'/calibration['measurement_mesh']['filename'],output/calibration['measurement_mesh']['filename'])
    (output/'cameras.json').write_text(json.dumps(calibration,indent=2))
    meta={'framework':'VIGA plus RGB silhouette fit','source':str(source),'episode_status':'running',
        'api_calls':0,'gt_used_for_generation':False,'sensor_mode':'rgb','fit':report}
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    env={k:v for k,v in os.environ.items() if not any(word in k.upper() for word in ('KEY','TOKEN','SECRET','AUTH'))}
    env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    with (output/'render.log').open('w') as log:
        subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
            '--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(output/'accepted.py'),str(output/'renders'),
            str(output/'scene.blend'),str(output/'cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=600)
    actual=trimesh.load(output/'mesh.ply',force='mesh',process=False)
    expected=mesh.vertices@matrix[:3,:3].T+matrix[:3,3]
    error=max(cKDTree(expected).query(actual.vertices)[0].max(),cKDTree(actual.vertices).query(expected)[0].max())
    if error>1e-6:raise ValueError('Rebuilt mesh differs from the fitted global transform')
    report['blender_render_validation']=validate_rendered_fit(last,output,calibration)
    (output/'fit.json').write_text(json.dumps(report,indent=2))
    meta.update(episode_status='completed',rebuild_max_vertex_error_m=float(error))
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    # Fitting and asset rebuilding are complete before any GT is opened.
    from reconstruction import chamfer_and_fscore
    truth=trimesh.load(reference/'gt_mesh.ply',force='mesh',process=False)
    metrics=chamfer_and_fscore(actual,truth)
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2))
    from evaluate_canonical import evaluate
    evaluate(output,reference)
    subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_lpips.py'),'--runs',str(output)],check=True)
    print('Completed observation-only fit and independent evaluation:',output,flush=True)


if __name__=='__main__':main()
