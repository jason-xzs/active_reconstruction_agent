"""Additional offline point-to-triangle distances; retain primary sampled CD.

Two independently sampled point clouds have nonzero nearest-point distance even
on identical geometry. This complementary metric measures each sampled point
against the entire opposite triangular surface, with no alignment or rescaling.
"""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import trimesh


def metrics(pred,gt,n=10000,closest_backend='trimesh'):
    if n<1 or not all(len(m.faces) and np.isfinite(m.vertices).all() and m.area>0 for m in (pred,gt)):
        raise ValueError('Surface distance needs finite, nonempty positive-area meshes and samples')
    a,fa=trimesh.sample.sample_surface(pred,n,seed=0)
    b,fb=trimesh.sample.sample_surface(gt,n,seed=1)
    def distance(mesh,points):
        if closest_backend=='open3d':
            import sys
            from project_paths import WORKSPACE
            sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'))
            import open3d as o3d
            scene=o3d.t.geometry.RaycastingScene()
            scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices,dtype=np.float32)),
                o3d.core.Tensor(np.asarray(mesh.faces,dtype=np.uint32)))
            result=scene.compute_closest_points(o3d.core.Tensor(np.asarray(points,dtype=np.float32)))
            return np.linalg.norm(points-result['points'].numpy(),axis=1),result['primitive_ids'].numpy().astype(int)
        if closest_backend!='trimesh':raise ValueError('Unknown closest-triangle backend')
        chunks=[trimesh.proximity.closest_point(mesh,chunk) for chunk in np.array_split(points,20)]
        return np.concatenate([v[1] for v in chunks]),np.concatenate([v[2] for v in chunks])
    da,ia=distance(gt,a);db,ib=distance(pred,b)
    if not np.isfinite(np.r_[da,db]).all():
        raise ValueError('Nearest-triangle evaluation returned nonfinite distances')
    report={'sample_count_per_mesh':n,'sampling_seeds':[0,1],
        'closest_triangle_backend':closest_backend,
        'protocol':'Area-uniform samples to complete opposite triangular surface; symmetric unsquared mean; fixed canonical metric frame, no ICP/rescaling. Separate from primary sampled-point Chamfer.',
        'GT_read':True,'online_feedback_allowed':False}
    for key,values in [('pred_to_gt',da),('gt_to_pred',db),('symmetric',np.r_[da,db])]:
        report[key+'_distance_mm']={'mean':float(values.mean()*1000),'rmse':float(np.sqrt(np.mean(values**2))*1000),
            'median':float(np.median(values)*1000),'p95':float(np.quantile(values,.95)*1000),
            'p99':float(np.quantile(values,.99)*1000),'sampled_max':float(values.max()*1000)}
    for threshold in (1,2,5,10):
        precision=float((da<=threshold*.001).mean());recall=float((db<=threshold*.001).mean())
        report[f'precision_at_{threshold}mm']=precision
        report[f'recall_at_{threshold}mm']=recall
        report[f'fscore_at_{threshold}mm']=2*precision*recall/max(precision+recall,1e-12)
    report['normal_consistency_unoriented']=float((np.abs((pred.face_normals[fa]*gt.face_normals[ia]).sum(axis=1)).mean()+
        np.abs((gt.face_normals[fb]*pred.face_normals[ib]).sum(axis=1)).mean())/2)
    return report


def local_reference_metrics(predictions,reference,records,center_m,camera_m,radius_m=.025,n=50000):
    """Offline same-point region audit; never use reference points online.

    The region is specified by observed part masks and an explicit prior frame.
    It is not a full semantic annotation of the target component.
    """
    from geometry.local_surface import semantic_distance
    center=np.asarray(center_m,float);camera=np.asarray(camera_m,float)
    if center.shape!=(3,) or camera.shape!=(3,) or not np.isfinite(np.r_[center,camera]).all() or not 0<radius_m<=.1 or n<100:
        raise ValueError('Invalid local evaluation frame or sample budget')
    if not records or not predictions:raise ValueError('Local evaluation needs masks and frozen predictions')
    points,faces=trimesh.sample.sample_surface(reference,n,seed=31)
    toward=camera-points;toward/=np.maximum(np.linalg.norm(toward,axis=1,keepdims=True),1e-12)
    selected=(semantic_distance(points,records)>=0)&(np.linalg.norm(points-center,axis=1)<radius_m)&((reference.face_normals[faces]*toward).sum(axis=1)>.15)
    points=points[selected]
    if len(points)<50:raise ValueError('Insufficient fixed local reference samples')
    results={}
    for name,mesh in predictions.items():
        distances=np.concatenate([trimesh.proximity.closest_point(mesh,q)[1] for q in np.array_split(points,20)])*1000
        if not np.isfinite(distances).all():raise ValueError('Local evaluation returned nonfinite distances')
        results[name]={'mean_mm':float(distances.mean()),'median_mm':float(np.median(distances)),
            'p95_mm':float(np.quantile(distances,.95)),'recall_2mm':float((distances<=2).mean())}
    return {'GT_read':True,'online_feedback_allowed':False,'samples':len(points),'sampling_seed':31,
        'radius_m':radius_m,'reference_samples_before_filter':n,'results':results,
        'scope':'Same reference surface samples inside all observed part masks, declared centre/radius and facing the declared camera; one-way point-to-triangle error, no ICP/rescaling. Not complete semantic GT annotation or primary global Chamfer.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--part-records',type=Path,help='Optional calibrated semantic observation JSON list, offline local audit only')
    p.add_argument('--part-fit',type=Path,help='Existing inferred part parameters with center_object_m; not GT fitting')
    p.add_argument('--baseline',type=Path,help='Optional frozen baseline mesh for a same-point local comparison')
    a=p.parse_args();run=a.run.resolve()
    if bool(a.part_records)!=bool(a.part_fit) or a.baseline and not a.part_records:raise ValueError('Local audit requires both --part-records and --part-fit')
    meta=json.loads((run/'metadata.json').read_text())
    if meta.get('episode_status') not in ('completed','failed','stopped','interrupted'):raise ValueError('Generation must finish before reference evaluation')
    if meta.get('episode_status') in ('stopped','interrupted'):
        state=json.loads((run/'status.json').read_text())
        if state.get('state') not in ('stopped','interrupted','failed','completed'):
            raise ValueError('Stopped metadata must have an ended execution state')
    pred=trimesh.load(run/'mesh.ply',force='mesh',process=False);gt=trimesh.load(run/'gt_mesh.ply',force='mesh',process=False)
    result=metrics(pred,gt)
    result['mesh_sha256']={name:hashlib.sha256((run/name).read_bytes()).hexdigest() for name in ('mesh.ply','gt_mesh.ply')}
    result['evaluator_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (run/'triangle_surface_metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    if a.part_records:
        from sensing.vision_geometry import transform
        records=json.loads(a.part_records.read_text());fit=json.loads(a.part_fit.read_text());r=records[0]
        eye=(np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz']))[:3,3]
        predictions={'candidate':pred}
        if a.baseline:predictions['baseline']=trimesh.load(a.baseline,force='mesh',process=False)
        local=local_reference_metrics(predictions,gt,records,fit['center_object_m'],eye)
        local['source_sha256']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [a.part_records,a.part_fit,run/'mesh.ply',run/'gt_mesh.ply',*([a.baseline] if a.baseline else [])]}
        (run/'local_part_metrics.json').write_text(json.dumps(local,indent=2));print(json.dumps(local),flush=True)


if __name__=='__main__':main()
