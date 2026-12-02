"""SAM2 masks from agent-selected RGB pixels, with no pose or geometry lookup."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,json,os,sys
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser();p.add_argument('--request',type=Path,required=True);p.add_argument('--device',default=os.getenv('PERCEPTION_DEVICE','cuda:3'))
    a=p.parse_args();request=json.loads(a.request.read_text())
    from sensing.pixel_prompts import validate_capture_prompt
    for record in request['views']:
        with Image.open(record['rgb']) as image:
            validate_capture_prompt(record['prompt'],image.width,image.height)
    cfg=json.loads((ROOT/'configs/perception_models.json').read_text());sys.path.insert(0,cfg['sam2_root'])
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    torch.set_num_threads(4)
    checkpoint=WORKSPACE/'code/active_reconstruction_agent'/cfg['checkpoint']
    predictor=SAM2ImagePredictor(build_sam2(cfg['config'],str(checkpoint),device=a.device,apply_postprocessing=False))
    results=[]
    with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        for r in request['views']:
            rgb=np.array(Image.open(r['rgb']).convert('RGB'));h,w=rgb.shape[:2]
            prompt=r['prompt'];box=np.asarray(prompt['box_xyxy_1000'],float)
            if box.shape!=(4,) or not np.isfinite(box).all() or (box<0).any() or (box>1000).any() or (box[2:]<=box[:2]).any():
                raise ValueError('Invalid full-image object box')
            pos=np.asarray(prompt['positive_points_1000'],float).reshape(-1,2)
            neg=np.asarray(prompt.get('negative_points_1000',[]),float).reshape(-1,2)
            xy=np.concatenate([pos,neg]);labels=np.r_[np.ones(len(pos)),np.zeros(len(neg))]
            if len(pos)==0 or not np.isfinite(xy).all() or (xy<0).any() or (xy>1000).any():raise ValueError('Invalid target pixels')
            predictor.set_image(rgb)
            masks,scores,_=predictor.predict(point_coords=xy/1000*[w,h],point_labels=labels,
                box=box/1000*[w,h,w,h],multimask_output=True)
            mask=masks[int(np.argmax(scores))].astype(bool)
            sam_pixels=int(mask.sum())
            depth=np.load(r['depth_npy']);valid_depth=np.isfinite(depth)&(depth>.02)&(depth<4)
            depth_rejected_pixels=int((mask&~valid_depth).sum());mask&=valid_depth
            if mask.sum()<100:raise ValueError('Insufficient visible target pixels; revise image prompt or viewpoint')
            np.save(r['mask_npy'],mask)
            Image.fromarray(np.where(mask[...,None],rgb,255)).save(Path(r['mask_npy']).with_suffix('.png'))
            results.append(dict(id=r['id'],mask_pixels=int(mask.sum()),SAM_score=float(np.max(scores)),
                SAM_pixels=sam_pixels,depth_rejected_pixels=depth_rejected_pixels,
                diagnostic_note='Depth rejection counts only pixels removed by this validity filter. A zero count means this operation did not remove pixels for invalid depth; it does not certify full-object coverage.',
                mask_source='agent_RGB_prompts_SAM2',device=str(a.device),camera_extrinsics_used=False,GT_used=False))
    a.request.with_name(a.request.stem+'_result.json').write_text(json.dumps(results,indent=2));print(json.dumps(results))


if __name__=='__main__':main()
