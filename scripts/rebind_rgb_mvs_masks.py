"""Reuse RGB stereo depths only when images and calibrated poses are unchanged.

This isolates segmentation repair from stereo changes; it is not a new MVS run.
"""
from _bootstrap import ROOT
import argparse, copy, hashlib, json, shutil
from pathlib import Path
import numpy as np
import trimesh
from sensing.vision_geometry import transform
from geometry.rgb_mvs_constraints import read_colmap_map


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--mvs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();source=a.source.resolve();old=a.mvs.resolve();out=a.output.resolve()
    protocol=json.loads((old/'protocol.json').read_text())
    if protocol.get('GT_used_for_generation') is not False or protocol.get('sensor_depth_used') is not False:raise ValueError('Untrusted geometry')
    records={(r['step'],r['camera']):r for r in map(json.loads,(source/'observations.jsonl').read_text().splitlines())}
    out.mkdir(parents=True,exist_ok=False);(out/'workspace').symlink_to(old/'workspace',target_is_directory=True)
    depth_support=[]
    for i,r in enumerate(protocol['records']):
        rec=records[(r['step'],r['camera'])]
        pose=np.linalg.inv(transform(rec['object_pos_xyz'],rec['object_quat_wxyz']))@transform(rec['camera_pos_xyz'],rec['camera_quat_wxyz'])
        if not np.allclose(pose,r['T_object_camera'],atol=1e-8):raise ValueError('Mask-only reuse cannot change camera/object poses')
        if hashlib.sha256(Path(rec['rgb']).read_bytes()).hexdigest()!=r['rgb_sha256']:raise ValueError('RGB changed')
        if rec['intrinsics']!=r['source_record']['intrinsics']:raise ValueError('Calibration changed')
        x0,y0,x1,y1=r['crop_xyxy'];mask=np.load(rec['mask_npy'])[y0:y1,x0:x1].astype(bool)
        path=out/f'mask_{i+1:03d}.npy';np.save(path,mask);r.update(mask_path=str(path),source_record=rec)
        depth=read_colmap_map(old/'workspace/stereo/depth_maps'/(r['name']+'.geometric.bin'));lo,hi=r['depth_range']
        valid=mask&np.isfinite(depth)&(depth>=lo)&(depth<=hi);position=pose[:3,3]
        depth_support.append({'step':r['step'],'camera':r['camera'],'phase':r['phase'],
            'back_facing_cosine':float(-position[2]/np.linalg.norm(position)),
            'valid_stereo_pixels':int(valid.sum()),'mask_pixels':int(mask.sum()),
            'stereo_supported_mask_fraction':float(valid.sum()/max(1,mask.sum()))})
    cloud=trimesh.load(old/'fused.ply',process=False);xyz=np.asarray(cloud.vertices);support=np.zeros(len(xyz),int)
    for r in protocol['records']:
        t=np.array(r['T_object_camera']);pc=(xyz-t[:3,3])@t[:3,:3];fx,fy,cx,cy=r['intrinsics']
        xy=np.rint(pc[:,:2]/np.maximum(pc[:,2,None],1e-6)*[fx,fy]+[cx,cy]).astype(int)
        mask=np.load(r['mask_path']);h,w=mask.shape;valid=(pc[:,2]>.01)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        ids=np.flatnonzero(valid);support[ids]+=mask[xy[ids,1],xy[ids,0]]
    bounds=np.array(json.loads((source/'vision/initial_geometry.json').read_text())['bounds_world_m']);origin=bounds.mean(0)
    keep=(support>=2)&np.all(xyz>bounds[0]-origin-.008,axis=1)&np.all(xyz<bounds[1]-origin+.008,axis=1)
    np.savez_compressed(out/'target_points.npz',xyz=xyz[keep],support=support[keep])
    (out/'fused.ply').symlink_to(old/'fused.ply')
    protocol.update(mask_only_rebind_from=str(old),stereo_recomputed=False,target_supported_points=int(keep.sum()),
        source_observations_sha256=hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest(),per_view_stereo_support=depth_support)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(json.dumps({'output':str(out),'target_points':int(keep.sum()),'stereo_recomputed':False}),flush=True)


if __name__=='__main__':main()
