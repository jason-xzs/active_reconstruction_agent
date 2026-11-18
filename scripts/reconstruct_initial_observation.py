"""Single measured-view initial surface, with identity as the camera gauge.

This uses the first saved RGB-D and original capture mask only. No later pose,
photo, mask repair, model call or reference geometry enters construction.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from sensing.uncalibrated_input import ALLOWED,verified_mask_source


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--record',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=json.loads(a.record.read_text())
    if set(r)-ALLOWED or r.get('intrinsics_source')!='factory_sensor_metadata' or not verified_mask_source(r.get('mask_source')):
        raise ValueError('Only declared sensor evidence may enter the initial surface')
    if r.get('source_camera') not in ('top','wrist_right') or r.get('camera_purpose')!='reconstruction':
        raise ValueError('Requires a saved reconstruction observation')
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'))
    import open3d as o3d,cv2
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    rgb=np.asarray(Image.open(r['rgb']).convert('RGB'));depth=np.load(r['depth_npy']);mask=np.load(r['mask_npy']).astype(bool)
    if rgb.shape[:2]!=depth.shape or mask.shape!=depth.shape:raise ValueError('Sensor dimensions differ')
    mask &= np.isfinite(depth)&(depth>0)&(depth<4)
    h,w=depth.shape;side=max(h,w);xp=(side-w)//2;yp=(side-h)//2;scale=504/side
    canvas=np.full((side,side,3),255,np.uint8);canvas[yp:yp+h,xp:xp+w]=np.where(mask[...,None],rgb,255)
    md=np.zeros((side,side),np.float32);md[yp:yp+h,xp:xp+w]=np.where(mask,depth,0)
    rgb=cv2.resize(canvas,(504,504));depth=cv2.resize(md,(504,504),interpolation=cv2.INTER_NEAREST)
    fx,fy,cx,cy=r['intrinsics'];k=[fx*scale,fy*scale,(cx+xp+.5)*scale-.5,(cy+yp+.5)*scale-.5]
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=.001,sdf_trunc=.004,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)),
        o3d.geometry.Image(np.ascontiguousarray(depth)),depth_scale=1,depth_trunc=4,convert_rgb_to_intensity=False)
    volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(504,504,*k),np.eye(4))
    mesh=volume.extract_triangle_mesh()
    if not len(mesh.triangles):raise ValueError('First observation produced no surface')
    o3d.io.write_triangle_mesh(str(out/'candidate.ply'),mesh);Image.fromarray(rgb).save(out/'input_00.png')
    np.savez_compressed(out/'processed_depths.npz',depth)
    (out/'source_record.json').write_bytes(a.record.read_bytes())
    report=dict(camera_extrinsics_supplied=False,GT_used=False,model_invocations=0,input_preprocessing_verified=True,
        scope='First saved RGB-D automatic initial surface; not a Codex-authored initial asset',
        source_sha256={r[k]:hashlib.sha256(Path(r[k]).read_bytes()).hexdigest() for k in ('rgb','depth_npy','mask_npy')},
        T_reference_camera=[np.eye(4).tolist()],processed_intrinsics=[k],fused_view_ids=[0],
        vertices=len(mesh.vertices),triangles=len(mesh.triangles),elapsed_s=time.monotonic()-start)
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
