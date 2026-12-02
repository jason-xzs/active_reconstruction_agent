"""Offline geometry table with identical rigid-only evaluation for frozen outputs.

Reference files never feed generation. Raw first-camera gauge and aligned shape
errors are both retained. Registration here is evaluation, not method recovery.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import trimesh
from project_paths import WORKSPACE
from sensing.vision_geometry import transform
from evaluate_triangle_distance import metrics

METHODS={'raw_tsdf':'candidate.ply','estimated_tsdf':'candidate.ply',
         'viga':'mesh.ply','procedura':'mesh.ply','codex':'mesh.ply'}


def rigid_alignment(pred,reference):
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'))
    import open3d as o3d
    def cloud(mesh,seed):
        p=o3d.geometry.PointCloud();p.points=o3d.utility.Vector3dVector(
            trimesh.sample.sample_surface(mesh,12000,seed=seed)[0]);return p
    from itertools import permutations,product
    from scipy.spatial import cKDTree
    source,target=cloud(pred,19),cloud(reference,23)
    ps=np.asarray(source.points);ts=np.asarray(target.points);target_tree=cKDTree(ts)
    def score(matrix):
        moved=ps@matrix[:3,:3].T+matrix[:3,3]
        return float(target_tree.query(moved)[0].mean()+cKDTree(moved).query(ts)[0].mean())
    seeds=[np.eye(4)]
    for order in permutations(range(3)):
        for signs in product((-1,1),repeat=3):
            rotation=np.eye(3)[:,order]*np.array(signs)[None,:]
            if np.linalg.det(rotation)<0:continue
            matrix=np.eye(4);matrix[:3,:3]=rotation;matrix[:3,3]=ts.mean(0)-rotation@ps.mean(0);seeds.append(matrix)
    # An arbitrary output gauge need not overlap the reference initially.
    # Every method gets the SAME centroid/axis hypotheses plus its raw gauge;
    # only rigid transforms are used and the raw-gauge errors stay available.
    candidates=[(score(matrix),i,matrix) for i,matrix in enumerate(seeds)]
    selected=sorted(candidates,key=lambda r:r[0])[:3]
    if not any(i==0 for _,i,_ in selected):selected.append(candidates[0])
    outcomes=[]
    for _,seed,matrix in selected:
        stages=[]
        for threshold in (.05,.02,.01,.005):
            r=o3d.pipelines.registration.registration_icp(source,target,threshold,matrix,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=False),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
            matrix=r.transformation;stages.append(dict(threshold_m=threshold,fitness=r.fitness,inlier_rmse_m=r.inlier_rmse))
        outcomes.append((score(matrix),seed,matrix,stages))
    best=min(outcomes,key=lambda r:r[0])
    return best[2],[dict(initialization='raw gauge plus 24 proper axis rotations with centroid translation, no scale',
        selected_seed=best[1],seed_scores=[dict(seed=r[1],symmetric_sample_distance_m=r[0]) for r in outcomes]),*best[3]]


def evaluate(case,method,n):
    out=case/method;mesh_path=out/METHODS[method]
    if not mesh_path.exists():return dict(method=method,status='no_frozen_output')
    metadata=out/'metadata.json'
    if method not in ('raw_tsdf','estimated_tsdf') and not metadata.exists():
        return dict(method=method,status='awaiting_terminal_metadata')
    if metadata.exists() and json.loads(metadata.read_text()).get('episode_status') not in ('completed','failed','stopped','interrupted','incomplete'):
        return dict(method=method,status='generation_still_running')
    meta=json.loads(metadata.read_text()) if metadata.exists() else {}
    program_frame=method=='codex' and meta.get('construction_mode')=='program'
    selection=json.loads((case/'source_selection.json').read_text());source=Path(selection['source'])
    rows=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines()]
    r=rows[selection['selected_record_indices'][0]]
    known= np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
    pose_report=case/('raw_tsdf' if method=='raw_tsdf' else 'estimated_tsdf')/'report.json'
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        ((mesh_path,source/'gt_mesh.ply',metadata) if program_frame else (mesh_path,source/'gt_mesh.ply',pose_report))}
    cache=case/'offline_evaluation'/(method+'.json')
    evaluator_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    metric_hash=hashlib.sha256(Path(metrics.__code__.co_filename).read_bytes()).hexdigest()
    if cache.exists():
        previous=json.loads(cache.read_text())
        if (previous.get('input_sha256')==hashes and previous.get('evaluator_sha256')==evaluator_hash
                and previous.get('metric_implementation_sha256')==metric_hash
                and previous['raw_first_camera_gauge']['sample_count_per_mesh']==n):return previous
    if program_frame:gauge=np.eye(4)
    else:
        first=np.array(json.loads(pose_report.read_text())['T_reference_camera'][0])
        gauge=known@np.linalg.inv(first)
    pred=trimesh.load(mesh_path,force='mesh',process=False);pred.apply_transform(gauge)
    gt=trimesh.load(source/'gt_mesh.ply',force='mesh',process=False)
    raw=metrics(pred,gt,n=n,closest_backend='open3d');alignment,stages=rigid_alignment(pred,gt)
    pred.apply_transform(alignment);aligned=metrics(pred,gt,n=n,closest_backend='open3d')
    aligned['protocol']='Area-uniform sample-to-triangle, after declared rigid-only ICP; no scale fitting. Raw gauge metrics retained separately.'
    meta=json.loads(metadata.read_text()) if metadata.exists() else {}
    generation=meta.get('episode_status','local_backend_completed')
    if method=='procedura' and meta.get('exit_code')==3 and meta.get('geometry_conversion'):
        generation='asset_exported_phase_non_ok'
    result=dict(method=method,status='evaluated',generation_status=generation,raw_adapter_status=meta.get('episode_status'),
        raw_first_camera_gauge=raw,rigid_aligned_shape=aligned,
        T_evaluation_prediction_raw=gauge.tolist(),T_evaluation_prediction_aligned=(alignment@gauge).tolist(),
        rigid_alignment_stages=stages,alignment_samples=12000,alignment_seeds=[19,23],
        scale_fit=False,reference_used_only_after_prediction_frozen=True,
        input_sha256=hashes,evaluator_sha256=evaluator_hash,metric_implementation_sha256=metric_hash,
        full_asset_accepted=None,scope='Fixed-record shape diagnostic; not active-policy, appearance, or whole-asset acceptance')
    result['raw_gauge_scope']='Agent-chosen program coordinates, not a first-camera gauge' if program_frame else 'Observation-estimated first-camera gauge'
    directory=case/'offline_evaluation';directory.mkdir(exist_ok=True)
    (directory/(method+'.json')).write_text(json.dumps(result,indent=2))
    pred.export(directory/(method+'_aligned.ply'))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--samples',type=int,default=10000);p.add_argument('--methods',nargs='+',choices=list(METHODS),default=list(METHODS))
    a=p.parse_args();rows=[]
    for name in ('drill','clamp','assembly11'):
        for method in a.methods:
            result=evaluate(a.root/name,method,a.samples)
            row=dict(object=name,method=method,status=result['status'],generation_status=result.get('generation_status'))
            if result['status']=='evaluated':
                for key,label in [('raw_first_camera_gauge','raw'),('rigid_aligned_shape','aligned')]:
                    m=result[key];row[label+'_surface_mm']=m['symmetric_distance_mm']['mean']
                    row[label+'_F2']=m['fscore_at_2mm'];row[label+'_F5']=m['fscore_at_5mm']
            rows.append(row);print(json.dumps(row),flush=True)
    (a.root/'geometry_table.json').write_text(json.dumps(rows,indent=2))
    lines=['# Fixed-observation geometry diagnostics','',
        'Same images, estimated poses and metric scale; dense depth only for supported methods. Rigid alignment has no scale fitting. No grasp success metric. This is not the active-policy main table.','',
        '| Object | Method | Status | Raw mean mm | Aligned mean mm | Aligned F@2mm | Aligned F@5mm |',
        '|---|---|---|---:|---:|---:|---:|']
    for r in rows:
        values=[f"{r[k]:.3f}" if k in r else '—' for k in ('raw_surface_mm','aligned_surface_mm','aligned_F2','aligned_F5')]
        lines.append('| '+' | '.join([r['object'],r['method'],r.get('generation_status') or r['status']]+values)+' |')
    (a.root/'GEOMETRY_TABLE.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
