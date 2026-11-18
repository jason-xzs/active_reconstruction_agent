"""Frozen-pose TSDF resolution experiment: identical measured pixels and poses.

No model call, registration, GT, topology prior or online candidate selection.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse, hashlib, json, shutil, sys, time
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--voxel-m',type=float,required=True)
    parser.add_argument('--sdf-trunc-m',type=float,required=True)
    a=parser.parse_args();source=a.source.resolve();out=a.output.resolve()
    if not 0 < a.voxel_m < a.sdf_trunc_m < .02:raise ValueError('Invalid fusion resolution')
    report=json.loads((source/'report.json').read_text())
    if report.get('camera_extrinsics_supplied') is not False or report.get('input_preprocessing_verified') is not True:
        raise ValueError('Requires recorded unknown-extrinsic observed inputs')
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'))
    import open3d as o3d
    out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    files=[source/'report.json',source/'processed_depths.npz']
    images=[source/f'input_{i:02d}.png' for i in range(len(report['T_reference_camera']))]
    files+=images
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=a.voxel_m,sdf_trunc=a.sdf_trunc_m,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    with np.load(source/'processed_depths.npz') as archive:
        for i in report['fused_view_ids']:
            rgb=np.array(Image.open(images[i]).convert('RGB'));depth=archive[f'arr_{i}'].astype(np.float32)
            h,w=depth.shape
            if rgb.shape[:2]!=(h,w):raise ValueError('Processed pixel correspondence changed')
            rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)),
                o3d.geometry.Image(np.ascontiguousarray(depth)),depth_scale=1,depth_trunc=4,convert_rgb_to_intensity=False)
            volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(w,h,*report['processed_intrinsics'][i]),
                np.linalg.inv(report['T_reference_camera'][i]))
    mesh=volume.extract_triangle_mesh()
    if not len(mesh.triangles):raise ValueError('Empty frozen-pose fusion')
    o3d.io.write_triangle_mesh(str(out/'candidate.ply'),mesh)
    for p in [source/'processed_depths.npz',*images]:shutil.copy2(p,out/p.name)
    if (source/'source_inputs.json').is_file():shutil.copy2(source/'source_inputs.json',out/'source_inputs.json')
    elapsed=time.monotonic()-start
    report.update(vertices=len(mesh.vertices),triangles=len(mesh.triangles),elapsed_s=elapsed,
        surface_fusion_parameters=dict(voxel_m=a.voxel_m,sdf_trunc_m=a.sdf_trunc_m),
        surface_refusion=dict(source=str(source),input_sha256=hashes,poses_unchanged=True,
            pixels_unchanged=True,fused_view_set_unchanged=True,model_invocations=0,GT_used=False),
        quality_accepted=None,acceptance_status='not_assessed')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(vertices=len(mesh.vertices),triangles=len(mesh.triangles),elapsed_s=elapsed)),flush=True)


if __name__=='__main__':main()
