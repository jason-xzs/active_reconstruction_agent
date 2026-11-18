"""Local DA3-LARGE + Open3D TSDF on the exact frozen six-view RGB fixture.

This is a calibrated learned-depth baseline adapter, not an official DA3 mesh
benchmark. Known fixture poses are declared; no target geometry is read.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys,time
from pathlib import Path
import cv2,numpy as np,trimesh
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--voxel-m',type=float,default=.001)
    a=p.parse_args();source=a.input.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((source/'protocol.json').read_text())
    if protocol.get('sensor_depth_used') is not False or protocol.get('GT_geometry_used_for_generation') is not False:raise ValueError('Need audited RGB calibration')
    software=WORKSPACE/'omnisugar/software';upstream=WORKSPACE/'code/upstream/Depth-Anything-3';model_dir=WORKSPACE/'omnisugar/models/DA3-LARGE'
    sys.path[:0]=[str(software/'da3-deps'),str(upstream/'src'),str(software/'open3d-baseline-py311'),str(software/'pycolmap-cuda12')]
    import torch,open3d as o3d
    from depth_anything_3.api import DepthAnything3
    arrays=[];masks=[];intrinsics=[];extrinsics=[]
    for r in protocol['records']:
        rgb=np.array(Image.open(source/'workspace/images'/r['name']).convert('RGB'));mask=np.load(r['mask']);h,w=mask.shape
        if h!=w:raise ValueError('This fixture adapter requires square images')
        factor=504/w;rgb=np.where(mask[...,None],rgb,255).astype(np.uint8);arrays.append(cv2.resize(rgb,(504,504),interpolation=cv2.INTER_AREA));masks.append(cv2.resize(mask.astype(np.uint8),(504,504),interpolation=cv2.INTER_NEAREST).astype(bool))
        fx,fy,cx,cy=r['intrinsics'];intrinsics.append([[fx*factor,0,(cx+.5)*factor-.5],[0,fy*factor,(cy+.5)*factor-.5],[0,0,1.]])
        extrinsics.append(np.linalg.inv(np.array(r['T_object_camera'])))
    meta=dict(method='DA3-LARGE calibrated RGB predicted depth + Open3D TSDF',episode_status='running',API_calls=0,sensor_depth_used=False,
        learned_depth_used=True,GT_pose_used_for_generation=protocol.get('GT_pose_used_for_generation',True),
        pose_information_scope=protocol.get('pose_information_scope','Legacy supplied static fixture pose'),
        GT_geometry_used_for_generation=False,robot_reexecuted=False,new_agent_episode=False,
        appearance_scored=False,part_instances_produced=False,source_protocol_sha256=hashlib.sha256((source/'protocol.json').read_bytes()).hexdigest(),
        model_sha256=hashlib.sha256((model_dir/'model.safetensors').read_bytes()).hexdigest(),local_model_provenance=json.loads((model_dir/'download_provenance.json').read_text()))
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));(out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes());started=time.monotonic();torch.set_num_threads(4)
    try:
        model=DepthAnything3.from_pretrained(str(model_dir),local_files_only=True).to(a.device)
        prediction=model.inference(image=arrays,extrinsics=np.array(extrinsics,dtype=np.float32),intrinsics=np.array(intrinsics,dtype=np.float32),align_to_input_ext_scale=True,process_res=504,export_dir=None)
        if prediction.depth.shape!=(len(arrays),504,504):raise ValueError('Unexpected resize')
        if not np.allclose(prediction.extrinsics,np.array(extrinsics)[:,:3,:],atol=1e-5) or not np.allclose(prediction.intrinsics,intrinsics,atol=.01):raise ValueError('DA3 calibration changed')
        inference_seconds=time.monotonic()-started
        np.savez_compressed(out/'predictions.npz',depth=prediction.depth,confidence=prediction.conf,intrinsics=prediction.intrinsics,extrinsics=prediction.extrinsics)
        volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=a.voxel_m,sdf_trunc=4*a.voxel_m,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=1)
        diagnostics=[]
        for i,(rgb,mask,k,ext) in enumerate(zip(arrays,masks,intrinsics,extrinsics)):
            depth=prediction.depth[i];conf=prediction.conf[i] if prediction.conf is not None else np.ones_like(depth)
            finite=mask&np.isfinite(depth)&np.isfinite(conf);cutoff=float(np.quantile(conf[finite],.4));valid=finite&(conf>=cutoff)&(depth>.05)&(depth<.8)
            valid=cv2.erode(valid.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool);d=np.where(valid,depth,0).astype(np.float32)
            k=np.asarray(k);rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb.copy()),o3d.geometry.Image(d),depth_scale=1,depth_trunc=.8,convert_rgb_to_intensity=False)
            volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(504,504,k[0,0],k[1,1],k[0,2],k[1,2]),ext)
            diagnostics.append(dict(view_id=protocol['records'][i]['id'],mask_pixels=int(mask.sum()),kept_pixels=int(valid.sum()),confidence_cutoff=cutoff,median_predicted_depth_m=float(np.median(depth[finite]))))
        native=volume.extract_triangle_mesh();mesh=trimesh.Trimesh(np.asarray(native.vertices),np.asarray(native.triangles),vertex_colors=(np.asarray(native.vertex_colors)*255).clip(0,255).astype(np.uint8),process=False)
        if not len(mesh.faces):raise ValueError('No extracted predicted surface')
        mesh.export(out/'mesh.ply');mesh.export(out/'mesh.obj');elapsed=time.monotonic()-started
        report=dict(image_count=len(arrays),image_ids=[r['id'] for r in protocol['records']],input_images=[dict(name=r['name'],rgb_sha256=r['rgb_sha256']) for r in protocol['records']],
            holdout_images_read=False,known_static_fixture_calibration=True,sensor_depth_used=False,GT_geometry_read=False,API_calls=0,
            inference_seconds=inference_seconds,geometry_seconds=elapsed,voxel_m=a.voxel_m,truncation_m=4*a.voxel_m,diagnostics=diagnostics,
            scope='DA3 predicted depth conditioned on supplied metric calibration, confidence-quantile filtering + TSDF. No target geometry, pose fitting or ICP. Not a sensor-depth result or official DA3 mesh pipeline.')
        (out/'protocol.json').write_text(json.dumps(report,indent=2));meta.update(episode_status='completed',geometry_seconds=elapsed,mesh_sha256=hashlib.sha256((out/'mesh.ply').read_bytes()).hexdigest())
    except Exception as e:meta.update(episode_status='failed',error_type=type(e).__name__,error=str(e));raise
    finally:(out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2),flush=True)


if __name__=='__main__':main()
