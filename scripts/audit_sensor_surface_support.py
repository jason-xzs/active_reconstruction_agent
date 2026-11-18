"""Evaluator-only decomposition of missing observed surface on frozen episodes.

Known poses/reference ray hits are diagnostic oracles, never reconstruction
inputs or an alternative method. No oracle point cloud is exported as an asset.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import trimesh


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode',type=Path,required=True)
    p.add_argument('--asset',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--geometry-audit',type=Path,help='Frozen offline rigid alignment for observed/unobserved surface diagnostics')
    a=p.parse_args();ep=a.episode.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    state=json.loads((ep/'status.json').read_text())['state']
    if state not in ('completed','failed','interrupted','stopped'):raise ValueError('Episode must be terminal')
    manifest=ep/'unknown_workspace/inputs.json';records=json.loads(manifest.read_text())['records']
    report=json.loads((a.asset/'report.json').read_text())
    if report['input_manifest_sha256']!=hashlib.sha256(manifest.read_bytes()).hexdigest():raise ValueError('Require exact current inputs')
    gauges=[json.loads(s) for s in (ep/'evaluation/capture_gauges.jsonl').read_text().splitlines()]
    lookup={r['capture_key']:np.asarray(r['T_object_camera']) for r in gauges if r.get('capture_key')}
    if len(lookup)!=len([r for r in gauges if r.get('capture_key')]):raise ValueError('Ambiguous capture gauge')
    reference=ep/'evaluation/canonical_reference.ply';gt=trimesh.load(reference,force='mesh',process=False)
    reference_points=trimesh.sample.sample_surface(gt,50000,seed=47)[0]
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'))
    import open3d as o3d
    scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.core.Tensor(np.asarray(gt.vertices,np.float32)),o3d.core.Tensor(np.asarray(gt.faces,np.uint32)))
    gauge=lookup[records[0]['rgb']]@np.linalg.inv(np.asarray(report['T_reference_camera'][0]))
    clouds={k:[] for k in ('measured_before_mask_oracle_poses','measured_after_mask_oracle_poses','measured_after_mask_estimated_poses','fused_views_after_mask_estimated_poses')}
    per_view=[]
    for index,r in enumerate(records):
        depth=np.load(r['depth_npy']);mask=np.load(r['mask_npy']).astype(bool);h,w=depth.shape;fx,fy,cx,cy=r['intrinsics']
        yy,xx=np.indices((h,w));direction=np.stack([(xx-cx)/fx,(yy-cy)/fy,np.ones((h,w))],axis=-1)
        known=lookup[r['rgb']];rays=np.concatenate([np.broadcast_to(known[:3,3],(h,w,3)),direction@known[:3,:3].T],axis=-1)
        expected=scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))['t_hit'].numpy()
        valid=np.isfinite(expected)&np.isfinite(depth)&(depth>0)&(np.abs(depth-expected)<=.002)
        # The depth agreement also removes surfaces occluded by the real robot/table.
        points=direction[valid]*depth[valid,None];retained=mask[valid]
        actual=points@known[:3,:3].T+known[:3,3]
        estimated=gauge@np.asarray(report['T_reference_camera'][index])
        inferred=points[retained]@estimated[:3,:3].T+estimated[:3,3]
        clouds['measured_before_mask_oracle_poses'].append(actual)
        clouds['measured_after_mask_oracle_poses'].append(actual[retained])
        clouds['measured_after_mask_estimated_poses'].append(inferred)
        if index in report['fused_view_ids']:clouds['fused_views_after_mask_estimated_poses'].append(inferred)
        per_view.append(dict(view=index,source_camera=r.get('source_camera'),measured_reference_pixels=int(valid.sum()),
            reference_pixels_retained_by_mask=int(retained.sum()),reference_pixels_excluded_by_mask=int((~retained).sum()),used_in_fusion=index in report['fused_view_ids']))
    support={};reference_distances={}
    for name,parts in clouds.items():
        points=np.concatenate(parts) if parts else np.empty((0,3))
        distances=cKDTree(points).query(reference_points,workers=4)[0] if len(points) else np.full(len(reference_points),np.inf)
        reference_distances[name]=distances
        support[name]=dict(points=len(points),coverage_2mm=float(np.mean(distances<=.002)),coverage_5mm=float(np.mean(distances<=.005)))
    region_metrics=None
    if a.geometry_audit:
        audit=json.loads(a.geometry_audit.read_text());mesh_path=a.asset/'candidate.ply'
        if audit['mesh_sha256']!=hashlib.sha256(mesh_path.read_bytes()).hexdigest():raise ValueError('Geometry audit is for a different mesh')
        pred=trimesh.load(mesh_path,force='mesh',process=False);pred.apply_transform(np.asarray(audit['T_evaluation_prediction_aligned']))
        predicted_scene=o3d.t.geometry.RaycastingScene();predicted_scene.add_triangles(o3d.core.Tensor(np.asarray(pred.vertices,np.float32)),o3d.core.Tensor(np.asarray(pred.faces,np.uint32)))
        error=predicted_scene.compute_distance(o3d.core.Tensor(reference_points.astype(np.float32))).numpy()
        observed=reference_distances['measured_before_mask_oracle_poses']<=.002
        region_metrics={}
        for name,selected in [('observed_reference_surface',observed),('not_supported_by_these_measurements',~observed)]:
            region_metrics[name]=dict(reference_samples=int(selected.sum()),fraction_of_full_reference=float(selected.mean()),
                mesh_coverage_2mm=float(np.mean(error[selected]<=.002)) if selected.any() else None,
                mesh_coverage_5mm=float(np.mean(error[selected]<=.005)) if selected.any() else None,
                mean_missing_surface_distance_mm=float(error[selected].mean()*1000) if selected.any() else None)
    result=dict(episode=str(ep),episode_state=state,asset=str(a.asset),model_requests=0,GT_evaluation_only=True,
        reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        oracle_surface_depth_agreement_m=.002,reference_samples=50000,reference_sample_seed=47,
        support=support,per_view=per_view,aligned_mesh_by_observed_region=region_metrics,
        limitation='Oracle diagnostic, not online input or a baseline. Coverage uses nearest measured points, so finite pixel sampling and depth noise contribute. Oracle depth filtering can reject misregistered/noisy measurements; uncovered reference areas may be occluded/unobserved. Estimated-pose coverage is a global first-camera gauge diagnostic, not rigid-aligned final mesh coverage. Do not subtract these values as independent causal effects.')
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(support),flush=True)


if __name__=='__main__':main()
