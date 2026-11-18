"""Offline RGB-D/motion self-calibration diagnostic; reads no evaluation files."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,re,sys
from pathlib import Path
import numpy as np
from PIL import Image
from sensing.uncalibrated_input import load_pose_free
from geometry.proprio_registration import initialize_from_visual,refine_surface,predict_poses,pose_matrix,motion_excitation,calibration_condition


def capture_states(episode,records):
    actions=json.loads((episode/'actions.json').read_text());states={};held_since=None
    for row in actions:
        for key in ('before','after'):
            if key in row:states[row[key]['physics_step']]=row[key]
        if row['action']['tool']=='finish_grasp' and row['action'].get('held') is True:held_since=row['before']['physics_step']
    if held_since is None:raise ValueError('No visual held judgment; cannot assume rigid attachment')
    result=[]
    for i,r in enumerate(records):
        match=re.fullmatch(r'\d+_(\d+)_(top|wrist_right)',Path(r['rgb']).stem)
        if not match:raise ValueError('Capture timestamp cannot be matched to actual robot state')
        step=int(match[1])
        if step<held_since:continue
        if step not in states:raise ValueError('Missing exact capture-time robot state')
        state=states[step]
        result.append(dict(view=i,physics_step=step,camera=match[2],left=state['left_hand_pose_world'],right=state['right_hand_pose_world']))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--episode',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    for f in (Path(__file__),ROOT/'src/geometry/proprio_registration.py'):(out/f.name).write_bytes(f.read_bytes())
    input_path=a.episode/'unknown_workspace/inputs.json';records=load_pose_free(input_path)['records'];base=json.loads((a.source/'report.json').read_text())
    # Older assets may omit a final capture. Estimate its initial pose only from a
    # nearest SAME-CAMERA robot state; the subsequent fit uses its actual RGB-D.
    states=capture_states(a.episode,records);left=[np.array(s['left']) for s in states];right=[np.array(s['right']) for s in states];cameras=[s['camera'] for s in states]
    excitation=motion_excitation(left)
    if not excitation['sufficient_nonparallel_rotation']:
        (out/'failure.json').write_text(json.dumps(dict(reason='insufficient_nonparallel_robot_motion',motion=excitation,GT_read=False),indent=2))
        return 2
    old=[np.array(t) for t in base['T_reference_camera']];visual=[]
    for s in states:
        i=s['view']
        if i<len(old):visual.append(old[i]);continue
        earlier=[v for v in states if v['view']<len(old) and v['camera']==s['camera']]
        if not earlier:raise ValueError('No visual initialization for camera')
        visual.append(old[min(earlier,key=lambda v:abs(v['physics_step']-s['physics_step']))['view']])
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    images=[];depths=[];ks=[];clouds=[];normals=[];colors=[]
    for s in states:
        r=records[s['view']];rgb=np.array(Image.open(r['rgb']).convert('RGB'));d=np.load(r['depth_npy']);m=np.load(r['mask_npy']).astype(bool)
        m &= np.isfinite(d)&(d>.03)&(d<4);k=r['intrinsics'];images.append(np.where(m[...,None],rgb,255));depths.append(np.where(m,d,0));ks.append(k)
        y,x=np.where(m);z=d[y,x];fx,fy,cx,cy=k;c=o3d.geometry.PointCloud();c.points=o3d.utility.Vector3dVector(np.c_[(x-cx)*z/fx,(y-cy)*z/fy,z]);c.colors=o3d.utility.Vector3dVector(rgb[y,x]/255)
        c=c.voxel_down_sample(.002);c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.008,max_nn=30))
        clouds.append(np.array(c.points));normals.append(np.array(c.normals));colors.append(np.array(c.colors))
    parameters,initial=initialize_from_visual(left,right,cameras,visual)
    (out/'initialization.json').write_text(json.dumps(dict(**initial,parameters=parameters.tolist()),indent=2))
    fitted,history=refine_surface(parameters,left,right,cameras,clouds,normals,colors)
    condition=calibration_condition(history)
    if not condition['usable']:
        (out/'failure.json').write_text(json.dumps(dict(reason=condition['reason'],motion=excitation,condition=condition,iterations=history,GT_read=False),indent=2))
        return 2
    predicted=predict_poses(fitted,left,right,cameras)
    # Put the resulting mesh back in the frozen visual gauge for evaluator compatibility.
    anchor=0;gauge=visual[anchor]@np.linalg.inv(predicted[anchor]);poses=[t.copy() for t in old]
    while len(poses)<len(records):poses.append(np.eye(4))
    for s,t in zip(states,predicted):poses[s['view']]=gauge@t
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=.001,sdf_trunc=.004,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for s,rgb,d,k in zip(states,images,depths,ks):
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)),o3d.geometry.Image(np.ascontiguousarray(d.astype('float32'))),depth_scale=1,depth_trunc=4,convert_rgb_to_intensity=False)
        h,w=d.shape;volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(w,h,*k),np.linalg.inv(poses[s['view']]))
    mesh=volume.extract_triangle_mesh();o3d.io.write_triangle_mesh(str(out/'candidate.ply'),mesh)
    # Retain every input, including excluded tabletop observations, for review.
    all_depth=[]
    for i,r in enumerate(records):
        im=np.array(Image.open(r['rgb']).convert('RGB'));m=np.load(r['mask_npy']).astype(bool);d=np.load(r['depth_npy']);m &= np.isfinite(d)&(d>.03)&(d<4)
        Image.fromarray(np.where(m[...,None],im,255)).save(out/f'input_{i:02d}.png');all_depth.append(np.where(m,d,0))
    np.savez_compressed(out/'processed_depths.npz',*all_depth)
    audit=dict(camera_transforms_estimated=True,known_extrinsics_read=False,GT_read=False,API_calls=0,robot_state_source=str(a.episode/'actions.json'),
        robot_state_sha256=hashlib.sha256((a.episode/'actions.json').read_bytes()).hexdigest(),capture_states=states,
        estimated_T_world_top=pose_matrix(fitted[:6]).tolist(),estimated_T_right_hand_camera=pose_matrix(fitted[6:12]).tolist(),
        initialization=initial,iterations=history,assumption='Rigid object attachment after agent visual held judgment; not independently assumed verified. Slip may invalidate this model.',
        evidence_status='development offline estimate; no ground-truth calibration; conditioning and withheld residuals do not certify global accuracy')
    (out/'self_calibration.json').write_text(json.dumps(audit,indent=2))
    base.update(T_reference_camera=[t.tolist() for t in poses],processed_intrinsics=[r['intrinsics'] for r in records],fused_view_ids=[s['view'] for s in states],
        pose_source='RGB-D plus executed robot proprioception self-calibration; two shared camera transforms; no supplied extrinsics',
        metric_scale_source='native camera-Z sensor depth',input_manifest_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
        vertices=len(mesh.vertices),triangles=len(mesh.triangles),offline_variant_only=True,GT_used=False,API_calls=0,registration_verified=False,
        hand_eye_supplied=False,camera_extrinsics_supplied=False)
    (out/'report.json').write_text(json.dumps(base,indent=2));print(json.dumps(dict(fused_views=base['fused_view_ids'],triangles=len(mesh.triangles),iterations=len(history))))


if __name__=='__main__':raise SystemExit(main())
