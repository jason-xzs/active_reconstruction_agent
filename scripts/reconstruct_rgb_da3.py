"""Frozen RGB + calibrated poses -> DA3 estimated depth; never sensor/GT depth.

This is a separately labeled learned-geometry diagnostic. It exports the same
depth-map interface as the classical stereo tool, with explicit provenance.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,copy,hashlib,json,os,sys,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser();p.add_argument('--input-protocol',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:3')
    p.add_argument('--model-dir',type=Path,default=WORKSPACE/'omnisugar/models/DA3-LARGE')
    p.add_argument('--max-views',type=int,default=8);a=p.parse_args()
    software=WORKSPACE/'omnisugar/software';upstream=WORKSPACE/'code/upstream/Depth-Anything-3'
    sys.path[:0]=[str(software/'da3-deps'),str(software/'pycolmap-cuda12'),str(upstream/'src')]
    from depth_anything_3.api import DepthAnything3
    import torch
    source=a.input_protocol.resolve();protocol=json.loads((source/'protocol.json').read_text())
    if protocol.get('sensor_depth_used') is not False or protocol.get('GT_used_for_generation') is not False:raise ValueError('Untrusted source')
    if len(protocol['records'])>a.max_views:raise ValueError('Select and freeze the intended small view group first')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    maps=out/'workspace/stereo/depth_maps';maps.mkdir(parents=True)
    images=out/'workspace/images';images.mkdir(parents=True)
    arrays=[];masks=[];intrinsics=[];extrinsics=[];records=[]
    for index,record in enumerate(protocol['records']):
        r=copy.deepcopy(record);original=np.array(Image.open(source/'workspace/images'/r['name']).convert('RGB'))
        mask=np.load(r['mask_path']).astype(bool);h,w=mask.shape;side=max(h,w);xpad=(side-w)//2;ypad=(side-h)//2
        square=np.full((side,side,3),255,np.uint8);square[ypad:ypad+h,xpad:xpad+w]=np.where(mask[...,None],original,255)
        square_mask=np.zeros((side,side),np.uint8);square_mask[ypad:ypad+h,xpad:xpad+w]=mask
        scale=504/side;array=cv2.resize(square,(504,504),interpolation=cv2.INTER_AREA)
        cropped_mask=cv2.resize(square_mask,(504,504),interpolation=cv2.INTER_NEAREST)>0
        fx,fy,cx,cy=r['intrinsics'];k=np.array([[fx*scale,0,(cx+xpad+.5)*scale-.5],[0,fy*scale,(cy+ypad+.5)*scale-.5],[0,0,1.]])
        arrays.append(array);masks.append(cropped_mask);intrinsics.append(k);extrinsics.append(np.linalg.inv(np.array(r['T_object_camera'])))
        Image.fromarray(array).save(images/r['name']);np.save(out/f'mask_{index:03d}.npy',cropped_mask)
        r.update(mask_path=str(out/f'mask_{index:03d}.npy'),intrinsics=[k[0,0],k[1,1],k[0,2],k[1,2]],
            learned_input={'mode':'predicted_foreground_RGB_on_white','size':504,'square_padding_xy':[xpad,ypad],'scale':scale})
        records.append(r)
    torch.set_num_threads(4);started=time.monotonic()
    model=DepthAnything3.from_pretrained(str(a.model_dir.resolve()),local_files_only=True).to(a.device)
    prediction=model.inference(image=arrays,extrinsics=np.array(extrinsics,dtype=np.float32),
        intrinsics=np.array(intrinsics,dtype=np.float32),align_to_input_ext_scale=True,process_res=504,export_dir=None)
    if prediction.depth.shape!=(len(records),504,504):raise ValueError('Unexpected DA3 resize; revalidate calibration')
    if not np.allclose(prediction.extrinsics,np.array(extrinsics)[:,:3,:],atol=1e-5):raise ValueError('DA3 did not retain input metric poses')
    if not np.allclose(prediction.intrinsics,np.array(intrinsics),atol=.01):raise ValueError('DA3 intrinsics changed unexpectedly')
    np.savez_compressed(out/'raw_prediction.npz',depth=prediction.depth,confidence=prediction.conf,
        intrinsics=prediction.intrinsics,extrinsics=prediction.extrinsics)
    points=[];rows=[]
    for index,r in enumerate(records):
        depth=prediction.depth[index];mask=masks[index];lo,hi=r['depth_range']
        confident=np.isfinite(depth)&mask
        confidence=prediction.conf[index] if prediction.conf is not None else np.ones_like(depth)
        cutoff=float(np.quantile(confidence[confident],.4)) if confident.any() else float('inf')
        valid=confident&(confidence>=cutoff)&(depth>=lo)&(depth<=hi)
        filtered=np.where(valid,depth,0).astype('<f4')
        (maps/(r['name']+'.geometric.bin')).write_bytes(b'504&504&1&'+filtered.tobytes())
        y,x=np.where(valid);z=depth[y,x];fx,fy,cx,cy=r['intrinsics'];pc=np.c_[(x-cx)*z/fx,(y-cy)*z/fy,z]
        t=np.array(r['T_object_camera']);points.append(pc@t[:3,:3].T+t[:3,3])
        rows.append({'name':r['name'],'mask_pixels':int(mask.sum()),'in_RGB_envelope_confident_pixels':int(valid.sum()),
            'median_target_depth_m':float(np.median(depth[mask])),'RGB_envelope_depth_range':r['depth_range'],
            'confidence_cutoff':cutoff,'note':'Learned confidence, not measured correspondence count'})
    xyz=np.concatenate(points)
    np.savez_compressed(out/'target_points.npz',xyz=xyz,support=np.ones(len(xyz),int))
    result={**protocol,'method':'DA3 calibrated-pose-conditioned RGB learned depth','records':records,
        'geometry_estimator':'DA3','learned_depth_used':True,'sensor_depth_used':False,'GT_used_for_generation':False,
        'depth_interpretation':'Predicted from masked RGB and calibrated metric camera/object-frame poses; NOT a sensor measurement',
        'pixel_convention':'opencv_to_colmap_plus_half','model':str(a.model_dir),
        'model_provenance':json.loads((a.model_dir/'download_provenance.json').read_text()),
        'input_protocol':str(source),'learned_view_diagnostics':rows,'elapsed_s':time.monotonic()-started,
        'target_supported_points':len(xyz),'api_calls':0,'quality_status':'unreviewed_learned_geometry_diagnostic',
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'limitations':'Confidence and depth-range filtering do not prove cross-view consistency or precision. No GT-driven alignment.'}
    (out/'protocol.json').write_text(json.dumps(result,indent=2));print(json.dumps({'output':str(out),'views':rows,'points':len(xyz)}),flush=True)


if __name__=='__main__':main()
