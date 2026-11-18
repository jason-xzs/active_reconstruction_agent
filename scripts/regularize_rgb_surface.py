"""Bounded surface smoothing diagnostic selected with acquired RGB, never GT.

This is an explicit smooth-surface prior. It does not recover fur, unknown
geometry or correct poses, and is not automatically promoted to the robot loop.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from geometry.measurement_geometry import clean_reference_fit
from policy.viga_adapter import BLENDER


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--clamp-displacement-mm',type=float,default=0.,help='Optional maximum move per original vertex; zero leaves Taubin unconstrained before the acceptance guard')
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    if not 0<=a.clamp_displacement_mm<=1.5:raise ValueError('Displacement clamp must be 0..1.5 mm')
    meta=json.loads((source/'metadata.json').read_text())
    if meta.get('episode_status')!='completed':raise ValueError('Require a completed RGB surface')
    calibration_path=source/'cameras.json'
    if not calibration_path.exists():calibration_path=source/'inputs/cameras.json'
    calibration=json.loads(calibration_path.read_text())
    if any(v.get('has_measured_depth') for v in calibration['views']) or any(r.get('depth_npy') for r in calibration.get('color_observations',[])):
        raise ValueError('Only RGB observations are accepted')
    mesh_path=source/'measured_mesh.ply'
    if not mesh_path.exists():mesh_path=source/'inputs/measurement_mesh.ply'
    mesh=trimesh.load(mesh_path,force='mesh',process=False)
    if not mesh.is_volume:raise ValueError('Need a consistently oriented closed source surface')
    out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    original=mesh.vertices.copy();before=clean_reference_fit(mesh,calibration,source/'inputs')
    if not before:raise ValueError('No clean reference silhouettes')
    io=calibration.get('_measurement_io',{})
    mvs=Path(meta.get('mvs',io.get('mvs','')))
    point_path=mvs/'target_points.npz'
    if not point_path.is_file():point_path=source/'measurement_points.npz'
    points=np.load(point_path)['xyz'];tree=cKDTree(points)
    def support(m):
        xyz,_=trimesh.sample.sample_surface(m,4000,seed=23)
        return float((tree.query(xyz)[0]<=.0025).mean())
    base_support=support(mesh);selected=mesh;selected_iterations=0;reports=[]
    for iterations in (20,60):
        candidate=mesh.copy()
        trimesh.smoothing.filter_taubin(candidate,lamb=.5,nu=.53,iterations=iterations)
        clipped=0
        if a.clamp_displacement_mm:
            delta_vertices=candidate.vertices-original
            length=np.linalg.norm(delta_vertices,axis=1)
            limit=a.clamp_displacement_mm*.001
            clipped=int((length>limit).sum())
            candidate.vertices=original+delta_vertices*np.minimum(1.,limit/np.maximum(length,1e-15))[:,None]
        displacement=np.linalg.norm(candidate.vertices-original,axis=1)
        after=clean_reference_fit(candidate,calibration,source/'inputs')
        delta=np.array([r['iou'] for r in after])-np.array([r['iou'] for r in before])
        fraction=support(candidate)
        passed=bool(candidate.is_volume and displacement.max()<=.0015 and np.quantile(displacement,.99)<=.00075
            and delta.min()>=-.005 and delta.mean()>=-.003 and fraction>=base_support-.01)
        reports.append({'iterations':iterations,'accepted_constraints':passed,'clean_silhouette_fit':after,
            'displacement_clamped_vertices':clipped,
            'RGB_surface_support_2_5mm':fraction,'maximum_vertex_displacement_mm':float(displacement.max()*1000),
            'p99_vertex_displacement_mm':float(np.quantile(displacement,.99)*1000)})
        candidate.export(out/f'candidate_{iterations}.ply')
        if passed:selected=candidate;selected_iterations=iterations
    selected.export(out/'measured_mesh.ply')
    calibration.pop('measurement_mesh',None)
    calibration.update(appearance_mode='observed_rgb',texture_quality='adaptive_clean',geometry_diagnostics=True)
    (out/'cameras.json').write_text(json.dumps(calibration,indent=2))
    (out/'accepted.py').write_text('import bpy\nbpy.ops.wm.ply_import(filepath='+repr(str(out/'measured_mesh.ply'))+')\nfor obj in bpy.context.scene.objects:\n    if obj.type=="MESH":\n        for face in obj.data.polygons: face.use_smooth=True\n')
    report={'framework':'Bounded RGB surface smoothing diagnostic','episode_status':'running','source':str(source),
        'selection_uses_GT':False,'GT_read':False,'sensor_depth_used':False,'api_calls':0,
        'source_mesh_sha256':hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
        'source_calibration_sha256':hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        'source_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'baseline_clean_fit':before,'baseline_RGB_surface_support_2_5mm':base_support,
        'candidates':reports,'selected_iterations':selected_iterations,
        'displacement_clamp_mm':a.clamp_displacement_mm,
        'selection_rule':'Most smoothing among fixed 20/60-step candidates passing displacement, original clean silhouette and acquired RGB point support guards.',
        'quality_pass':False,'quality_status':'requires_independent_gray_and_texture_review',
        'limitations':'Explicit smooth-surface prior can remove real fine detail. Uses fitted observations for constraints, not held-out evidence. No accuracy or completeness claim.'}
    (out/'metadata.json').write_text(json.dumps(report,indent=2))
    (out/'implementation.py').write_bytes(Path(__file__).read_bytes())
    env={k:v for k,v in os.environ.items() if not any(t in k.upper() for t in ('KEY','TOKEN','SECRET','AUTH'))}
    env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
    with (out/'render.log').open('w') as log:
        subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
            '--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(out/'accepted.py'),str(out/'renders/1'),
            str(out/'scene.blend'),str(out/'cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=900)
    report.update(episode_status='completed',elapsed_s=time.monotonic()-started)
    (out/'metadata.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
