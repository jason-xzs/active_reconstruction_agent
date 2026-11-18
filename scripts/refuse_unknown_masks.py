"""Fuse revised masks with the SAME estimated poses and view set; no new inference."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from harness.pose_reuse import reusable_poses
from sensing.uncalibrated_input import load_pose_free
from geometry.fusion_resolution import fusion_parameters


def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--voxel-m',type=float)
    a=p.parse_args();start=time.monotonic()
    if not reusable_poses(a.previous,a.inputs):raise ValueError('Pose reuse requires identical raw RGB-D, intrinsics and view identities')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    import cv2
    records=load_pose_free(a.inputs)['records'];report=json.loads((a.previous/'report.json').read_text())
    parameters=fusion_parameters(a.voxel_m,report)
    resolution_changed=parameters!=fusion_parameters(None,report)
    if not report.get('pose_image_crops'):raise ValueError('Source does not retain its pixel preprocessing transform')
    depths=[];images=[]
    for i,(r,crop,k) in enumerate(zip(records,report['pose_image_crops'],report['processed_intrinsics'])):
        rgb=np.asarray(Image.open(r['rgb']).convert('RGB'));d=np.load(r['depth_npy']);mask=np.load(r['mask_npy']).astype(bool)
        mask &= np.isfinite(d)&(d>0)&(d<4)
        x0,y0,x1,y1=crop['crop_xyxy'];rgb=rgb[y0:y1,x0:x1];d=d[y0:y1,x0:x1];mask=mask[y0:y1,x0:x1]
        h,w=d.shape;side=max(h,w);xp=(side-w)//2;yp=(side-h)//2;scale=504/side
        fx,fy,cx,cy=r['intrinsics'];expected=[fx*scale,fy*scale,(cx-x0+xp+.5)*scale-.5,(cy-y0+yp+.5)*scale-.5]
        if not np.allclose(k,expected,rtol=0,atol=1e-8):raise ValueError('Preprocessing changed factory intrinsics')
        canvas=np.full((side,side,3),255,np.uint8);canvas[yp:yp+h,xp:xp+w]=np.where(mask[...,None],rgb,255)
        md=np.zeros((side,side),np.float32);md[yp:yp+h,xp:xp+w]=np.where(mask,d,0)
        images.append(cv2.resize(canvas,(504,504)));depths.append(cv2.resize(md,(504,504),interpolation=cv2.INTER_NEAREST))
        Image.fromarray(images[-1]).save(out/f'input_{i:02d}.png')
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=parameters['voxel_m'],sdf_trunc=parameters['sdf_trunc_m'],color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for i in report['fused_view_ids']:
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(images[i])),
            o3d.geometry.Image(np.ascontiguousarray(depths[i])),depth_scale=1,depth_trunc=4,convert_rgb_to_intensity=False)
        volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(504,504,*report['processed_intrinsics'][i]),np.linalg.inv(report['T_reference_camera'][i]))
    mesh=volume.extract_triangle_mesh()
    if not len(mesh.triangles):raise ValueError('Updated masks produce an empty surface')
    o3d.io.write_triangle_mesh(str(out/'candidate.ply'),mesh);np.savez_compressed(out/'processed_depths.npz',*depths)
    report.update(input_manifest_sha256=hashlib.sha256(a.inputs.read_bytes()).hexdigest(),
        surface_fusion_parameters=parameters,
        mask_sources=[r['mask_source'] for r in records],vertices=len(mesh.vertices),triangles=len(mesh.triangles),elapsed_s=time.monotonic()-start,
        pose_reuse=dict(source_report_sha256=hashlib.sha256((a.previous/'report.json').read_bytes()).hexdigest(),
            raw_RGBD_unchanged=True,poses_unchanged=True,fused_view_set_unchanged=True,
            fusion_resolution_changed=resolution_changed,
            scope='Same photos and estimated poses; masks and declared fusion resolution may change. Historical pose diagnostics are inherited. Existing pose errors remain possible.'),
        API_calls=0,GT_used=False)
    (out/'report.json').write_text(json.dumps(report,indent=2));(out/'source_inputs.json').write_bytes(a.inputs.read_bytes())
    print(json.dumps(dict(vertices=len(mesh.vertices),triangles=len(mesh.triangles),poses_unchanged=True)))


if __name__=='__main__':main()
