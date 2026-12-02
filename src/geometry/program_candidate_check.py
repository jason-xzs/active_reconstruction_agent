"""Local program edits compared under one unchanged observation-derived pose."""
import json
from pathlib import Path
import numpy as np
from geometry.program_depth_residual import raycast_depth,residual_values


def support_stats(predicted,measured,region=None):
    valid=np.isfinite(measured)&(measured>.02)&(measured<4)
    hit=np.isfinite(predicted)&(predicted>0)
    area=np.ones(measured.shape,dtype=bool) if region is None else np.asarray(region,dtype=bool)
    if area.shape!=measured.shape:raise ValueError('Region is not in processed observation pixels')
    _,stats=residual_values(np.where(area,predicted,np.inf),np.where(area,measured,0.))
    union=(valid|hit)&area;intersection=(valid&hit)&area
    stats['retained_depth_support_iou']=float(intersection.sum()/max(1,union.sum()))
    # Missing rendered hits have the maximum loss, never zero. This is only a
    # fixed source-observation diagnostic; 10 mm is not a paper pass threshold.
    loss=np.minimum(np.abs(predicted-measured)*1000,10.)
    loss=np.where(hit,loss,10.)
    for name,pixels in [('fit',(np.indices(measured.shape).sum(axis=0)%5)!=0),('check',(np.indices(measured.shape).sum(axis=0)%5)==0)]:
        keep=valid&area&pixels
        stats[name+'_clipped_depth_mm']=float(loss[keep].mean()) if keep.any() else None
        stats[name+'_pixels']=int(keep.sum())
    return stats


def compare_candidates(first,second,measurement,fit,*,regions=None,output=None):
    measurement=Path(measurement);report=json.loads((measurement/'report.json').read_text())
    if report.get('GT_used',report.get('GT_read',False)) or report.get('camera_extrinsics_supplied') is not False:
        raise ValueError('Require observation-estimated poses; object reference or simulator poses are forbidden')
    r=np.asarray(fit['before']['rotation']);t=np.asarray(fit['before']['translation']);center=np.asarray(fit['center_m'])
    vertices=[(np.asarray(m.vertices)-center)@r.T+t for m in (first,second)]
    rows=[]
    if output:Path(output).mkdir(parents=True,exist_ok=False)
    with np.load(measurement/'processed_depths.npz') as arrays:
        for index in fit['accepted_view_ids']:
            z=arrays[f'arr_{index}'];view_id=report['input_view_ids'][index]
            casts=[raycast_depth(v,m.faces,z.shape,report['processed_intrinsics'][index],report['T_reference_camera'][index])['t_hit'] for v,m in zip(vertices,(first,second))]
            row=dict(input_index=index,source_view_id=view_id,first=support_stats(casts[0],z),second=support_stats(casts[1],z))
            if regions and str(view_id) in regions:
                x0,y0,x1,y1=regions[str(view_id)];h,w=z.shape
                if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError('Invalid local region')
                region=np.zeros(z.shape,bool);region[y0:y1,x0:x1]=True
                row['local']=dict(box_xyxy=[x0,y0,x1,y1],first=support_stats(casts[0],z,region),second=support_stats(casts[1],z,region))
            if output:
                from PIL import Image,ImageDraw
                rgb=Image.open(measurement/f'input_{index:02d}.png').convert('RGB');h,w=z.shape
                canvas=Image.new('RGB',(3*w,h+28),'white');draw=ImageDraw.Draw(canvas)
                canvas.paste(rgb,(0,28));draw.text((5,7),'Observation',fill='black')
                for j,(title,pred) in enumerate(zip(('Before: same pose','After: same pose'),casts),1):
                    valid=(z>.02)&np.isfinite(z);hit=np.isfinite(pred)&(pred>0);over=valid&hit
                    color=np.full((h,w,3),245,np.uint8);color[valid&~hit]=[185,55,200];color[hit&~valid]=[190,190,190]
                    delta=np.clip((pred-z)*1000/5,-1,1);m=np.nan_to_num(delta)
                    color[over]=np.stack((50+200*np.maximum(m,0),200-150*np.abs(m),50+200*np.maximum(-m,0)),axis=-1)[over].astype(np.uint8)
                    canvas.paste(Image.fromarray(color),(j*w,28));draw.text((j*w+5,7),title,fill='black')
                image=f'view_{view_id}.png';canvas.save(Path(output)/image);row['image']=image
            rows.append(row)
    result=dict(views=rows,alignment='Identical original-model rigid fit and identical original center for BOTH meshes; no candidate refit',
        accepted_source_view_ids=[r['source_view_id'] for r in rows],measurement_input_views=report['input_view_ids'],
        automatic_winner=None,GT_used=False,asset_modified=False,
        limitations='Local-edit diagnostic only. A deliberate global frame change invalidates this comparison. Retained-depth support is not a full silhouette mask; invalid depth, mask and estimated-pose errors remain. Disjoint pixels are not unseen viewpoints.')
    if output:(Path(output)/'report.json').write_text(json.dumps(result,indent=2))
    return result
