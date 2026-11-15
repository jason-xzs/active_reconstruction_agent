"""Offline geometry baselines on frozen acquired inputs; no API or GT access.

COLMAP uses the calibration's published RGB views, including their known fixture
poses. RGB-D methods share the same registration-valid records. Evaluation is
a separate command and runs only after these predictions have been frozen.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import trimesh
from scipy.spatial.transform import Rotation
from sensing.vision_geometry import transform


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def camera_matrix(view):
    result=np.eye(4);result[:3,:3]=view['camera_rotation_ros_to_object'];result[:3,3]=view['camera_position_object']
    if not np.isfinite(result).all() or not np.allclose(result[:3,:3].T@result[:3,:3],np.eye(3),atol=1e-5):raise ValueError('Invalid calibrated camera')
    return result


def valid_depth_records(calibration):
    from sensing.measured_depth import measurement_pose_allowed
    from sensing.measurement_validity import depth_pose_rejected
    return [r for r in calibration['color_observations'] if r.get('depth_npy') and
            not depth_pose_rejected(r) and measurement_pose_allowed(r) and
            (r.get('phase')=='pregrasp' or r.get('registration_valid') is True)]


def _world_points(record, depth, mask):
    """Return masked depth pixels in the world frame for envelope fitting."""
    y, x = np.where(mask)
    if not len(x):
        return np.empty((0, 3), dtype=float)
    fx, fy, cx, cy = record['intrinsics']
    d = depth[y, x]
    pc = np.c_[(x - cx) * d / fx, (y - cy) * d / fy, d]
    camera = transform(record['camera_pos_xyz'], record['camera_quat_wxyz'])
    return pc @ camera[:3, :3].T + camera[:3, 3]


def observed_object_envelope(records):
    """Infer a conservative object-frame depth envelope from clean bootstrap RGB-D.

    The simulator does not expose semantic masks or CAD to reconstruction. A
    top-camera pre-grasp mask is nevertheless an independent RGB observation
    of the object before either arm enters the scene. Its robust extent gives
    a bounded foreground gate for later frames; this removes distant robot or
    table pixels without assuming an asset-specific shape.
    """
    extents = []
    for record in records:
        if record.get('camera') != 'top' or record.get('phase') != 'pregrasp':
            continue
        if not all(record.get(k) for k in ('depth_npy', 'mask_npy', 'object_pos_xyz')):
            continue
        depth = np.load(record['depth_npy']).astype(np.float32)
        mask = np.load(record['mask_npy']).astype(bool)
        mask &= np.isfinite(depth) & (depth > .03) & (depth < 4.)
        world = _world_points(record, depth, mask)
        if len(world) < 64:
            continue
        centre = np.asarray(record['object_pos_xyz'], float)
        distances = np.abs(world - centre[None, :])
        # Percentiles reject a few table/segmentation outliers while retaining
        # thin object extremities. Add a fixed metric margin for tracking and
        # mask erosion uncertainty; never use the reference mesh here.
        extents.append(np.percentile(distances, 99.5, axis=0) + .02)
    if not extents:
        return None
    envelope = np.max(np.asarray(extents), axis=0)
    # Keep a useful generic upper bound for unusually large registered assets;
    # this is only a foreground gate, not a completion prior.
    return np.clip(envelope, .04, .35).tolist()


def masked_depth(record, object_envelope=None):
    """Fixed measured-depth validity, mask erosion and known robot exclusion."""
    import cv2
    from geometry.robot_visibility import GripperVisibility
    depth=np.load(record['depth_npy']).astype(np.float32);mask=np.load(record['mask_npy']).astype(bool)
    mask=cv2.erode((mask&np.isfinite(depth)&(depth>.03)&(depth<4)).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    if mask.any():
        y, x = np.where(mask)
        d = depth[y, x]
        fx, fy, cx, cy = record['intrinsics']
        pc = np.c_[(x-cx)*d/fx, (y-cy)*d/fy, d]
        camera = transform(record['camera_pos_xyz'], record['camera_quat_wxyz'])
        world = pc @ camera[:3,:3].T + camera[:3,3]
        keep = world[:,2] > .751
        if record.get('robot_grippers'):
            keep &= GripperVisibility(record).unoccluded(camera[:3,3], world)
        if object_envelope is not None and record.get('object_pos_xyz') and record.get('object_quat_wxyz'):
            object_from_world = np.linalg.inv(transform(record['object_pos_xyz'], record['object_quat_wxyz']))
            local = world @ object_from_world[:3,:3].T + object_from_world[:3,3]
            keep &= np.all(np.abs(local) <= np.asarray(object_envelope)[None,:], axis=1)
        mask[y, x] &= keep
    depth[~mask]=0
    return depth


def tsdf(calibration,out,method,voxel):
    records=valid_depth_records(calibration)
    inputs=[dict(step=r['step'],camera=r['camera'],rgb_sha256=digest(r['rgb']),depth_sha256=digest(r['depth_npy']),mask_sha256=digest(r['mask_npy'])) for r in records]
    if not records:raise ValueError('No registered depth records')
    if method=='project_tsdf':
        from geometry.measurement_geometry import fuse_measured_depth
        mesh,_,_,report=fuse_measured_depth(records,voxel=voxel)
        report.update(input_records=inputs,scope='Project TSDF backend with its spatial/component gates; same raw registered frames as Open3D, not identical preprocessing.')
        return mesh,report
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'))
    import open3d as o3d
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=voxel,sdf_trunc=4*voxel,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=1)
    object_envelope = observed_object_envelope(records)
    valid_counts=[]
    for i,r in enumerate(records):
        depth=masked_depth(r, object_envelope);rgb=np.asarray(Image.open(r['rgb']).convert('RGB'));h,w=depth.shape;fx,fy,cx,cy=r['intrinsics']
        local=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb.copy()),o3d.geometry.Image(depth),depth_scale=1,depth_trunc=4,convert_rgb_to_intensity=False)
        volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(w,h,fx,fy,cx,cy),np.linalg.inv(local))
        valid_counts.append(int((depth>0).sum()))
        if i%10==0:print('Open3D integrated',i+1,'/',len(records),flush=True)
    native=volume.extract_triangle_mesh();native.compute_vertex_normals()
    mesh=trimesh.Trimesh(np.asarray(native.vertices),np.asarray(native.triangles),vertex_colors=(np.asarray(native.vertex_colors)*255).clip(0,255).astype(np.uint8),process=False)
    return mesh,dict(method='Open3D ScalableTSDFVolume',version=o3d.__version__,voxel_m=voxel,truncation_m=4*voxel,
        input_records=inputs,views=len(records),valid_depth_pixels=valid_counts,sensor_depth_used=True,
        preprocessing='Predicted masks eroded by 2 pixels; finite depth 0.03–4 m; known gripper visibility, calibrated table exclusion, and a robust object-frame envelope inferred only from top pre-grasp RGB-D masks. No project component or generated-geometry filter.',
        object_envelope_m=object_envelope,
        unknown_space_filled=False,depth_sampling_stride=1)


def colmap(calibration,calibration_path,out,gpu):
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/pycolmap-cuda12'))
    import pycolmap
    if not pycolmap.has_cuda:raise RuntimeError('CUDA COLMAP required')
    views=calibration['views']
    if any(v.get('has_measured_depth') for v in views):raise ValueError('This static RGB baseline does not accept sensor depth')
    workspace=out/'workspace';images=workspace/'images';sparse=workspace/'sparse';stereo=workspace/'stereo'
    for p in [images,sparse,stereo/'depth_maps',stereo/'normal_maps',stereo/'consistency_graphs']:p.mkdir(parents=True)
    camera_lines=[];image_lines=[];records=[]
    for i,v in enumerate(views,1):
        path=calibration_path.parent/v['image'];rgb=np.asarray(Image.open(path).convert('RGB'));h,w=rgb.shape[:2]
        # Published fixture images have a constant background; infer it from
        # their RGB border, never renderer alpha/instance labels or target CAD.
        border=np.concatenate([rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]]);background=np.median(border,axis=0)
        mask=np.max(np.abs(rgb.astype(float)-background),axis=2)>12
        name=f'view_{i:03d}.png';Image.fromarray(rgb).save(images/name);np.save(out/f'mask_{i:03d}.npy',mask)
        t=camera_matrix(v);inv=np.linalg.inv(t);q=Rotation.from_matrix(inv[:3,:3]).as_quat()[[3,0,1,2]];k=np.array(v['intrinsics'],float)
        camera_lines.append(f'{i} PINHOLE {w} {h} '+' '.join(map(str,[k[0],k[1],k[2]+.5,k[3]+.5])))
        image_lines.append(f'{i} '+' '.join(map(str,[*q,*inv[:3,3]]))+f' {i} {name}\n')
        records.append(dict(id=v['id'],name=name,rgb_sha256=digest(path),T_object_camera=t.tolist(),intrinsics=k.tolist(),mask=str(out/f'mask_{i:03d}.npy')))
    (sparse/'cameras.txt').write_text('\n'.join(camera_lines)+'\n');(sparse/'images.txt').write_text('\n'.join(image_lines)+'\n');(sparse/'points3D.txt').write_text('')
    model=pycolmap.Reconstruction(str(sparse));model.write(str(sparse))
    directions=np.array([r['T_object_camera'] for r in records])[:,:3,3];directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    for i,r in enumerate(records):
        angle=np.degrees(np.arccos(np.clip(directions@directions[i],-1,1)))
        r['matching_sources']=[s['name'] for j,s in enumerate(records) if j!=i and angle[j]<=85]
        if len(r['matching_sources'])<2:r['matching_sources']=[records[j]['name'] for j in np.argsort(angle) if j!=i][:2]
    calibrated_workspace=calibration.get('input_protocol',{}).get('static_fixture_calibration') is True
    protocol=dict(method='COLMAP known-pose PatchMatch stereo + fusion + Poisson',version=pycolmap.__version__,records=records,
        sensor_depth_used=False,known_static_fixture_calibration=True,GT_pose_used_for_generation=not calibrated_workspace,
        pose_information_scope='Exact calibrated camera extrinsics; measured static workspace origin' if calibrated_workspace else 'Legacy supplied static fixture pose',
        GT_geometry_used_for_generation=False,
        image_count=len(records),image_ids=[r['id'] for r in records],holdout_images_read=False,depth_range_m=[.05,.8],
        mask_policy='RGB-border background threshold 12/255, fixed before evaluation',pose_source='Same published static-fixture calibration as the six-image Agent input',pixel_convention='OpenCV integer centers to COLMAP +0.5')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for geometric in [False,True]:
        for r in records:
            cfg=out/'patch-match.cfg';cfg.write_text(r['name']+'\n'+', '.join(r['matching_sources'])+'\n')
            opts=pycolmap.PatchMatchOptions();opts.gpu_index=gpu;opts.num_threads=4;opts.cache_size=2;opts.depth_min=.05;opts.depth_max=.8
            opts.geom_consistency=geometric;opts.filter_min_ncc=.3;opts.filter_min_num_consistent=2
            print('COLMAP',r['name'],'geometric',geometric,flush=True)
            pycolmap.patch_match_stereo(str(workspace),options=opts,config_path=str(cfg))
    (stereo/'fusion.cfg').write_text('\n'.join(r['name'] for r in records)+'\n')
    opts=pycolmap.StereoFusionOptions();opts.min_num_pixels=1;opts.num_threads=4
    pycolmap.stereo_fusion(str(out/'fused.ply'),str(workspace),input_type='geometric',options=opts,output_type='ply')
    cloud=trimesh.load(out/'fused.ply',process=False);raw=cloud.metadata['_ply_raw']['vertex']['data'];xyz=np.c_[raw['x'],raw['y'],raw['z']]
    support=np.zeros(len(xyz),int)
    for r in records:
        t=np.array(r['T_object_camera']);pc=(xyz-t[:3,3])@t[:3,:3];k=np.array(r['intrinsics']);uv=np.rint(pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:]).astype(int);mask=np.load(r['mask']);h,w=mask.shape
        ok=(pc[:,2]>.01)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);ids=np.flatnonzero(ok);support[ids]+=mask[uv[ids,1],uv[ids,0]]
    keep=support>=2;xyz=xyz[keep];normals=np.c_[raw['nx'],raw['ny'],raw['nz']][keep];colors=np.c_[raw['red'],raw['green'],raw['blue']][keep]
    if len(xyz)<100:raise RuntimeError(f'Only {len(xyz)} RGB-supported fused points; retain failed baseline')
    with (out/'oriented_points.ply').open('w') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex '+str(len(xyz))+'\n'+''.join('property float '+n+'\n' for n in ['x','y','z','nx','ny','nz'])+''.join('property uchar '+n+'\n' for n in ['red','green','blue'])+'end_header\n')
        np.savetxt(f,np.c_[xyz,normals,colors],fmt=['%.8g']*6+['%d']*3)
    poisson=pycolmap.PoissonMeshingOptions();poisson.depth=9;poisson.trim=7.;poisson.num_threads=4
    pycolmap.poisson_meshing(str(out/'oriented_points.ply'),str(out/'poisson.ply'),poisson)
    mesh=trimesh.load(out/'poisson.ply',force='mesh',process=False)
    protocol.update(fused_points=len(raw),target_supported_points=len(xyz),poisson_options=poisson.todict(),
        scope='Native COLMAP algorithms with fixed calibrated input adapter. Not a complete autonomous COLMAP SfM run; no target mesh clipping or per-output alignment.')
    return mesh,protocol


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--method',choices=['open3d_tsdf','project_tsdf','colmap'],required=True)
    p.add_argument('--calibration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--voxel-m',type=float,default=.001);p.add_argument('--gpu',default='0')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    cal_path=a.calibration.resolve();cal=json.loads(cal_path.read_text());meta=dict(episode_status='running',method=a.method,API_calls=0,robot_reexecuted=False,new_agent_episode=False,
        source_calibration=str(cal_path),source_calibration_sha256=digest(cal_path),GT_geometry_used_for_generation=False,quality_accepted=False)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));(out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    try:
        mesh,report=colmap(cal,cal_path,out,a.gpu) if a.method=='colmap' else tsdf(cal,out,a.method,a.voxel_m)
        if not len(mesh.faces):raise RuntimeError('No reconstructed surface')
        mesh.export(out/'mesh.ply');mesh.export(out/'mesh.obj')
        report.update(geometry_seconds=time.monotonic()-started,vertices=len(mesh.vertices),faces=len(mesh.faces),API_calls=0,GT_geometry_read=False)
        (out/'protocol.json').write_text(json.dumps(report,indent=2))
        meta.update(episode_status='completed',mesh_sha256=digest(out/'mesh.ply'),geometry_seconds=report['geometry_seconds'],GT_pose_used_for_generation=report.get('GT_pose_used_for_generation',False),
            sensor_mode='rgb' if a.method=='colmap' else 'rgbd',appearance_scored=False,part_instances_produced=False)
    except Exception as e:
        meta.update(episode_status='failed',error_type=type(e).__name__,error=str(e),elapsed_seconds=time.monotonic()-started);raise
    finally:(out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2),flush=True)


if __name__=='__main__':main()
