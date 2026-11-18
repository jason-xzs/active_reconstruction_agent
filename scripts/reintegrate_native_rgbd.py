"""Frozen-pose native RGB-D integration ablation; no GT or new pose fitting."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from sensing.uncalibrated_input import load_pose_free


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--voxel-mm',type=float,choices=(.5,1.),default=.5)
    a=p.parse_args();data=load_pose_free(a.inputs);report=json.loads((a.source/'report.json').read_text())
    if report['input_manifest_sha256']!=hashlib.sha256(a.inputs.read_bytes()).hexdigest():raise ValueError('Input manifest differs from frozen pose source')
    ids=report['fused_view_ids'];poses=np.asarray(report['T_reference_camera'])
    if len(ids)<2 or len(poses)!=len(data['records']):raise ValueError('Need supported multiview pose source')
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    (out/'reintegrate_native_rgbd.py').write_bytes(Path(__file__).read_bytes())
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    voxel=a.voxel_mm/1000
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=voxel,sdf_trunc=4*voxel,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    depths=[];intrinsics=[]
    for i,row in enumerate(data['records']):
        rgb=np.asarray(Image.open(row['rgb']).convert('RGB'));depth=np.load(row['depth_npy']);mask=np.load(row['mask_npy']).astype(bool)
        if rgb.shape[:2]!=depth.shape or mask.shape!=depth.shape:raise ValueError('Native sensor dimensions differ')
        valid=mask & np.isfinite(depth) & (depth>0) & (depth<4)
        image=np.where(valid[...,None],rgb,255).astype('uint8');d=np.where(valid,depth,0).astype('float32')
        Image.fromarray(image).save(out/f'input_{i:02d}.png');depths.append(d);intrinsics.append(row['intrinsics'])
        if i not in ids:continue
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(image)),o3d.geometry.Image(np.ascontiguousarray(d)),depth_scale=1,depth_trunc=4,convert_rgb_to_intensity=False)
        h,w=d.shape;volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(w,h,*row['intrinsics']),np.linalg.inv(poses[i]))
    mesh=volume.extract_triangle_mesh();o3d.io.write_triangle_mesh(str(out/'candidate.ply'),mesh)
    np.savez_compressed(out/'processed_depths.npz',*depths)
    report.update(processed_intrinsics=intrinsics,vertices=len(mesh.vertices),triangles=len(mesh.triangles),
        fusion_source='native sensor RGB-D, with identical frozen poses, masks and fused view IDs',
        pose_source_report=str((a.source/'report.json').resolve()),pose_source_sha256=hashlib.sha256((a.source/'report.json').read_bytes()).hexdigest(),
        voxel_length_m=voxel,sdf_trunc_m=4*voxel,offline_variant_only=True,GT_used=False,API_calls=0)
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(views=len(ids),triangles=len(mesh.triangles),voxel_mm=a.voxel_mm)))


if __name__=='__main__':main()
