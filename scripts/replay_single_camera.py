"""Paired camera-stream reconstruction on a frozen trajectory, not an active-policy comparison."""
from _bootstrap import ROOT
import json,time,hashlib
from pathlib import Path
import numpy as np,trimesh
from reconstruction import load_observations
from benchmark_frozen_reconstruction import tsdf,valid_depth_records
from evaluate_triangle_distance import metrics
from runtime.result_paths import resolve_artifact
from sensing.vision_geometry import transform


def main():
    out=ROOT/'experiments/baselines/single_camera_replay';out.mkdir(exist_ok=False)
    source=ROOT/'data/captures/teddy_robot';records=load_observations(source/'observations.jsonl');valid=valid_depth_records({'color_observations':records})
    maps={c:{r['step']:r for r in valid if r['camera']==c} for c in ('top','wrist_right')}
    steps=sorted(set(maps['top'])&set(maps['wrist_right']))
    if len(steps)<2:raise ValueError('Insufficient paired registered captures')
    # Freeze equal image counts, timestamps and reconstruction before GT evaluation.
    protocol={'API_calls':0,'new_robot_episode':False,'paired_steps':steps,'frames_per_camera':len(steps),'voxel_m':.00075,'sensor_source':'data/captures/teddy_robot','scope':'Offline stream ablation of the SAME historical multi-camera trajectory. Poses/masks inherited from original multi-camera pipeline. Neither a single-camera autonomous task nor a timing comparison of two robot policies.','GT_generation':False,'calibration_same':False}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));results={}
    for camera in maps:
        dest=out/camera;dest.mkdir();selected=[maps[camera][s] for s in steps]
        start=time.monotonic();mesh,report=tsdf({'color_observations':selected},dest,'open3d_tsdf',.00075)
        mesh.export(dest/'mesh.ply');mesh.export(dest/'mesh.obj');seconds=time.monotonic()-start
        (dest/'protocol.json').write_text(json.dumps(report,indent=2))
        rows=[]
        for r in selected:
            depth=np.load(r['depth_npy']);mask=np.load(r['mask_npy']);t=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
            rows.append({'step':r['step'],'intrinsics':r['intrinsics'],'image_shape':list(depth.shape),'foreground_pixels':int(mask.sum()),'camera_position_object':t[:3,3].tolist()})
        results[camera]={'fused_frames':len(selected),'fusion_seconds':seconds,'sensor_views':rows,'mesh_sha256':hashlib.sha256((dest/'mesh.ply').read_bytes()).hexdigest()}
    gt=trimesh.load(resolve_artifact(ROOT/'outputs/teddy_sensor_loop/gt_mesh.ply'),process=False)
    for camera in maps:
        score=metrics(trimesh.load(out/camera/'mesh.ply',process=False),gt);(out/camera/'triangle_surface_metrics.json').write_text(json.dumps(score,indent=2));results[camera].update(surface_mean_mm=score['symmetric_distance_mm']['mean'],fscore_2mm=score['fscore_at_2mm'])
    (out/'report.json').write_text(json.dumps(dict(protocol=protocol,results=results),indent=2));print({c:{k:v for k,v in r.items() if k!='sensor_views'} for c,r in results.items()})
if __name__=='__main__':main()
