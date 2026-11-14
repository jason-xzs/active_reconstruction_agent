"""Invert RGB review crops without asking the API to do coordinate arithmetic."""
import copy
import numpy as np


def rejected_mask_crop(prediction,width,height):
    """Use a rejected predicted box only to zoom the next RGB query, never as a mask."""
    full=(0,0,width,height)
    if not prediction or not prediction.get('visible'):return full
    box=np.asarray(prediction.get('box_xyxy_1000',[]),float)
    if box.shape!=(4,) or not np.isfinite(box).all():return full
    box=box*np.array([width,height,width,height])/1000
    if box[2]<=box[0] or box[3]<=box[1]:return full
    if box[2]<=0 or box[3]<=0 or box[0]>=width or box[1]>=height:return full
    margin=max(32,.2*max(box[2]-box[0],box[3]-box[1]))
    return (max(0,int(np.floor(box[0]-margin))),max(0,int(np.floor(box[1]-margin))),
            min(width,int(np.ceil(box[2]+margin))),min(height,int(np.ceil(box[3]+margin))))


def restore_full_image_grounding(result,crops):
    answer=copy.deepcopy(result)
    for camera,box in crops.items():
        record=answer['cameras'][camera]
        if not record['visible']:continue
        x,y,w,h,full_w,full_h=box
        def point(value):return (np.asarray(value)*[w,h]/[full_w,full_h]+np.array([x,y])*1000/[full_w,full_h]).tolist()
        b=record['box_xyxy_1000'];record['box_xyxy_1000']=point(b[:2])+point(b[2:])
        for key in ('positive_points_1000','negative_points_1000'):record[key]=[point(p) for p in record[key]]
    return answer
