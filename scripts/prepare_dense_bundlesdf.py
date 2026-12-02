"""First-frame RGB prompt plus SAM2 video masks; export no poses or CAD data."""
from _bootstrap import ROOT
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--prompt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:1');a=p.parse_args()
    data=json.loads(a.inputs.read_text());records=data['records'];prompt=json.loads(a.prompt.read_text())
    if data['camera_extrinsics']!='unknown' or set(data)!={'camera_extrinsics','records'}:raise ValueError('Only raw sensor records allowed')
    if any(set(r)-{'id','rgb','depth_npy','intrinsics','intrinsics_source'} for r in records):raise ValueError('Privileged or undeclared record field')
    first=Path(records[0]['rgb']);digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    if prompt['first_RGB_sha256']!=digest(first):raise ValueError('First image differs from the inspected prompt')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);video=out/'segmentation_jpeg';video.mkdir();native=out/'native';native.mkdir()
    for name in ('rgb','depth','masks'):(native/name).mkdir()
    k=np.asarray(records[0]['intrinsics']);size=Image.open(first).size;mapping=[]
    for i,r in enumerate(records):
        if not np.array_equal(r['intrinsics'],k) or Image.open(r['rgb']).size!=size:raise ValueError('Native camera dimensions/intrinsics changed')
        Image.open(r['rgb']).convert('RGB').save(video/f'{i:06d}.jpg',quality=98,subsampling=0)
    cfg=json.loads((ROOT/'configs/perception_models.json').read_text());sys.path.insert(0,cfg['sam2_root'])
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    torch.set_num_threads(4)
    predictor=build_sam2_video_predictor(cfg['config'],str(ROOT/cfg['checkpoint']),device=a.device,apply_postprocessing=False)
    fx,fy,cx,cy=k;np.savetxt(native/'cam_K.txt',np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]))
    preview_ids=[0,12,24,35,36,48,60,71];preview=Image.new('RGB',(4*512,2*512),'white')
    with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        state=predictor.init_state(str(video),offload_video_to_cpu=True,offload_state_to_cpu=True)
        points=prompt['positive_pixels']+prompt['negative_pixels'];labels=[1]*len(prompt['positive_pixels'])+[0]*len(prompt['negative_pixels'])
        predictor.add_new_points_or_box(state,frame_idx=0,obj_id=1,points=np.array(points,np.float32),labels=np.array(labels,np.int32),box=np.array(prompt['box_pixels'],np.float32))
        for i,ids,logits in predictor.propagate_in_video(state):
            if ids!=[1]:raise ValueError('Target identity changed')
            r=records[i];rgb=np.array(Image.open(r['rgb']).convert('RGB'));depth=np.load(r['depth_npy']);mask=logits[0,0].cpu().numpy()>0
            valid=np.isfinite(depth)&(depth>.02)&(depth<4);mask&=valid
            if mask.sum()<100:raise ValueError('Segmentation lost the target at frame '+str(i))
            name=f'{i:06d}.png';Image.fromarray(rgb).save(native/'rgb'/name)
            mm=np.zeros(depth.shape,np.uint16);mm[valid]=np.rint(depth[valid]*1000).astype(np.uint16)
            Image.fromarray(mm).save(native/'depth'/name);Image.fromarray(mask.astype(np.uint8)*255).save(native/'masks'/name)
            mapping.append(dict(frame=i,rgb_sha256=digest(r['rgb']),depth_sha256=digest(r['depth_npy']),mask_pixels=int(mask.sum()),mask_sha256=digest(native/'masks'/name)))
            if i in preview_ids:
                visible=rgb.copy();visible[mask]=(visible[mask]*.6+np.array([255,30,30])*.4).astype(np.uint8)
                im=Image.fromarray(visible);ImageDraw.Draw(im).text((10,10),str(i),fill='black');j=preview_ids.index(i);preview.paste(im,((j%4)*512,(j//4)*512))
    preview.save(out/'mask_preview.png');manifest=dict(state='prepared',frames=len(mapping),model_requests=0,
        segmentation='SAM2.1 video propagation from image-inspected first-frame pixel prompts; no later manual correction',
        prompt=prompt,raw_sensor_manifest_sha256=digest(a.inputs),checkpoint_sha256=digest(ROOT/cfg['checkpoint']),
        camera_extrinsics_supplied=False,GT_supplied=False,calibrated_capture_masks_used=False,
        native_segmentation_option='use_segmenter=0 because the RGB video masks are computed here',frames_audit=sorted(mapping,key=lambda x:x['frame']),
        reconstruction_completed=False,mask_quality_independently_accepted=False)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({k:v for k,v in manifest.items() if k not in ('frames_audit','prompt')}))


if __name__=='__main__':main()
