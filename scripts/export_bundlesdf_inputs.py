"""Export declared pose-free RGB-D to the official BundleSDF custom-data format."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from sensing.uncalibrated_input import load_pose_free,verified_mask_source


def export(inputs,output):
    data=load_pose_free(inputs);records=data['records'];output=Path(output)
    k=np.asarray(records[0]['intrinsics']);size=Image.open(records[0]['rgb']).size
    for r in records:
        if not np.array_equal(r['intrinsics'],k) or Image.open(r['rgb']).size!=size:
            raise ValueError('Native BundleSDF reader expects one camera K and image size; do not mix unnormalized sensors')
        if not verified_mask_source(r.get('mask_source')):raise ValueError('Unverified target mask provenance')
    output.mkdir(parents=True,exist_ok=False)
    for name in ('rgb','depth','masks'):(output/name).mkdir()
    fx,fy,cx,cy=k;np.savetxt(output/'cam_K.txt',np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]))
    mapping=[]
    for index,r in enumerate(records):
        name=f'{index:06d}.png';Image.open(r['rgb']).convert('RGB').save(output/'rgb'/name)
        depth=np.load(r['depth_npy']);valid=np.isfinite(depth)&(depth>0)&(depth<=65.535)
        mm=np.zeros(depth.shape,np.uint16);mm[valid]=np.rint(depth[valid]*1000).astype(np.uint16)
        Image.fromarray(mm).save(output/'depth'/name)
        mask=np.load(r['mask_npy']).astype(bool);Image.fromarray(mask.astype('uint8')*255).save(output/'masks'/name)
        mapping.append(dict(filename=name,source_id=r['id'],source_rgb=r['rgb'],source_camera=r.get('source_camera'),
            rgb_sha256=hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest(),
            depth_sha256=hashlib.sha256(Path(r['depth_npy']).read_bytes()).hexdigest(),
            mask_sha256=hashlib.sha256(Path(r['mask_npy']).read_bytes()).hexdigest(),
            max_depth_quantization_error_m=float(np.abs(depth[valid]-mm[valid]/1000).max()) if valid.any() else None))
    manifest=dict(status='inputs_prepared_not_reconstructed',method='BundleSDF native custom-data format',
        source_manifest_sha256=hashlib.sha256(Path(inputs).read_bytes()).hexdigest(),frame_count=len(records),frames=mapping,
        camera_extrinsics_supplied=False,object_poses_supplied=False,GT_supplied=False,
        segmentation='All methods receive the same declared measured-image masks; use_segmenter=0',
        ordering='Original input order. Sparse separated views, not a newly captured dense video. Tracking success must be measured.',
        depth_encoding='uint16 millimeters, per official reader; quantization retained explicitly')
    (output/'input_manifest.json').write_text(json.dumps(manifest,indent=2));return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=export(a.inputs,a.output);print(json.dumps(dict(status=r['status'],frames=r['frame_count'])))
