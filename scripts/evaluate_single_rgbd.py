"""Freeze a single-camera prediction, then audit metric/part surface coverage.

Optional Open3D fusion is a baseline on the exact saved observations. Reference
meshes are opened only after prediction/hash creation, never during fusion.
"""
from _bootstrap import ROOT
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from reconstruction import load_observations
from sensing.vision_geometry import transform
from runtime.camera_protocol import SingleCameraProtocol
from evaluate_triangle_distance import metrics
from evaluate_assembly_completeness import part_surface_coverage
from evaluate_parts import obj_parts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--tsdf',action='store_true')
    p.add_argument('--prediction-dir',type=Path,help='Evaluate an explicitly saved continuation; keep the original robot result intact')
    p.add_argument('--cutoff-step',type=int,help='Freeze a causal observation prefix for a same-input baseline')
    a=p.parse_args();run=a.run.resolve()
    if a.tsdf and a.prediction_dir:p.error('Select TSDF or a saved prediction, not both')
    meta=json.loads((run/'metadata.json').read_text())
    if meta['episode_status'] not in ('failed','completed'):
        raise ValueError('Evaluate only an ended run')
    records=load_observations(run/'observations.jsonl')
    if a.cutoff_step is not None:records=[r for r in records if r['step']<=a.cutoff_step]
    protocol=SingleCameraProtocol(meta['setup']);protocol.validate_records(records)
    audit=json.loads((run/'robot_audit.json').read_text())
    if meta['setup']=='fixed_top' and audit:
        for row in audit:protocol.validate_action(audit[0]['right_command'],row['right_command'])
    prediction_dir=a.prediction_dir.resolve() if a.prediction_dir else run
    out=(prediction_dir/'metric_evaluation' if a.prediction_dir else run/('tsdf_evaluation' if a.tsdf else 'asset_evaluation'))
    if a.cutoff_step is not None:out=out.with_name(out.name+f'_at_{a.cutoff_step}')
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    if a.tsdf:
        from benchmark_frozen_reconstruction import tsdf
        mesh,fusion=tsdf({'color_observations':records},out,'open3d_tsdf',.00075)
        if not len(mesh.faces):raise ValueError('No predicted surface')
        mesh.export(out/'mesh.ply')
        (out/'fusion.json').write_text(json.dumps(fusion,indent=2))
        prediction=out/'mesh.ply'
    else:prediction=prediction_dir/'mesh.ply';mesh=trimesh.load(prediction,force='mesh',process=False)
    digest=hashlib.sha256(prediction.read_bytes()).hexdigest()
    prediction_meta=json.loads((prediction_dir/'metadata.json').read_text()) if (prediction_dir/'metadata.json').exists() else {}
    frozen=dict(prediction=str(prediction),prediction_sha256=digest,
                observations_sha256=hashlib.sha256((run/'observations.jsonl').read_bytes()).hexdigest(),
                source_robot_run=str(run),prediction_directory=str(prediction_dir),
                observation_cutoff_step=a.cutoff_step,
                generation_GT_read=False,API_calls=0,method='Open3D_TSDF' if a.tsdf else prediction_meta.get('method',meta.get('modeling_backend')))
    (out/'frozen_prediction.json').write_text(json.dumps(frozen,indent=2))
    # Reference input starts HERE, after prediction is immutable and hashed.
    if meta.get('asset'):
        reference=obj_parts(Path(meta['asset']['reference_mesh']))
    else:
        from evaluation.visualization import load_reference
        reference={'whole_object':load_reference(meta['object'],meta.get('object_scale',1.))}
    reference_transform=np.array(json.loads((run/'evaluation/reference_frame.json').read_text())['reference_to_reconstruction'])
    for part in reference.values():part.apply_transform(reference_transform)
    gt=trimesh.util.concatenate(list(reference.values()))
    views=[]
    for r in records:
        camera=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
        with Image.open(r['rgb']) as image:w,h=image.size
        views.append(dict(camera_position_object=camera[:3,3].tolist(),camera_rotation_ros_to_object=camera[:3,:3].tolist(),
                          intrinsics=r['intrinsics'],width=w,height=h))
    coverage=part_surface_coverage(mesh,reference,views)
    result=dict(**frozen,acquisition_status=meta['episode_status'],grasp_success=meta['grasp_success'],
                accepted_observations=len(records),camera=protocol.camera,full_surface=metrics(mesh,gt,n=5000),
                source_mesh_surface_coverage=coverage,elapsed_s=time.monotonic()-start,
                no_ICP_or_rescaling=True,full_asset_pass=False,
                limitations=['Source GLB mesh identities are diagnostic groups, not verified semantic part annotations.',
                             'Visibility uses object self-occlusion and frustum; gripper-occluded regions can remain in the diagnostic denominator.',
                             'Surface coverage does not prove separate editable parts, appearance or complete asset acceptance.',
                             'A reconstruction from a failed acquisition episode remains a failed end-to-end task.'])
    (out/'report.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(method=frozen['method'],run=str(run),mean_mm=result['full_surface']['symmetric_distance_mm']['mean'],
        F2=result['full_surface']['fscore_at_2mm'],surface_groups=coverage['surface_covered_parts'],evaluable_groups=coverage['visible_evaluable_parts'])),flush=True)


if __name__=='__main__':main()
