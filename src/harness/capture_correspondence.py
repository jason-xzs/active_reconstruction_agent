"""Inspect a model-selected source pixel across observation-estimated poses."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def pixel_correspondences(records, report, view_id, pixel, tolerance=.003):
    ids=[r['id'] for r in records]
    if ids.count(view_id)!=1:raise ValueError('Unknown or duplicate source view ID')
    index=ids.index(view_id)
    if index not in report['fused_view_ids']:raise ValueError('Anchor view has no accepted pose')
    if len(report['T_reference_camera'])!=len(records):raise ValueError('Pose and source-view counts differ')
    xy=np.asarray(pixel,dtype=float)
    if xy.shape!=(2,) or not np.isfinite(xy).all() or (xy<0).any() or (xy>1000).any():
        raise ValueError('Use finite full-image pixel coordinates in 0..1000')
    anchor=records[index];depth=np.load(anchor['depth_npy']);mask=np.load(anchor['mask_npy'])
    if depth.shape!=mask.shape or depth.ndim!=2:raise ValueError('Depth and mask shapes differ')
    h,w=depth.shape;x,y=np.minimum((xy/1000*[w,h]).astype(int),[w-1,h-1]);z=float(depth[y,x])
    if not mask[y,x] or not np.isfinite(z) or not .02<z<4:
        raise ValueError('Anchor must lie on a retained pixel with valid measured camera-Z depth')
    fx,fy,cx,cy=anchor['intrinsics'];camera=np.array([(x-cx)*z/fx,(y-cy)*z/fy,z,1.])
    point=np.asarray(report['T_reference_camera'][index])@camera;rows=[]
    for i,record in enumerate(records):
        row=dict(view_id=record['id'],accepted_pose=i in report['fused_view_ids'])
        if not row['accepted_pose']:row['support']='unaccepted_pose';rows.append(row);continue
        p=np.linalg.inv(report['T_reference_camera'][i])@point
        if p[2]<=0:row['support']='behind_camera';rows.append(row);continue
        fx,fy,cx,cy=record['intrinsics'];u=fx*p[0]/p[2]+cx;v=fy*p[1]/p[2]+cy
        d=np.load(record['depth_npy']);m=np.load(record['mask_npy']).astype(bool);hh,ww=d.shape
        row.update(pixel_xy_1000=[float(u/ww*1000),float(v/hh*1000)],projected_camera_z_m=float(p[2]))
        if not (0<=u<ww and 0<=v<hh):row['support']='outside_image';rows.append(row);continue
        xx,yy=int(round(u)),int(round(v));xx=min(xx,ww-1);yy=min(yy,hh-1);observed=float(d[yy,xx])
        valid=math.isfinite(observed) and .02<observed<4
        difference=observed-p[2] if valid else None
        row.update(observed_camera_z_m=observed if math.isfinite(observed) else None,
            depth_difference_m=float(difference) if difference is not None else None,retained_mask=bool(m[yy,xx]))
        row['support']=('invalid_depth' if not valid else
            'occluded_or_pose_mismatch' if difference < -tolerance else
            'unsupported_or_pose_mismatch' if difference > tolerance else
            'depth_consistent' if m[yy,xx] else 'depth_consistent_outside_mask')
        rows.append(row)
    return dict(anchor_view_id=view_id,anchor_pixel_xy_1000=[x/w*1000,y/h*1000],
        point_estimated_reference_m=point[:3].tolist(),depth_tolerance_m=tolerance,views=rows,
        scope='Observation-estimated reference frame, not world coordinates or known extrinsics. Depth consistency is diagnostic evidence, not a semantic label. Occlusion, pose error and repeated surfaces can invalidate correspondence. Verify original RGB before using another-view seed.')


def correspondence_review(records, report_path, view_id, pixel, output):
    report=json.loads(Path(report_path).read_text())
    result=pixel_correspondences(records,report,view_id,pixel)
    sheet=Image.new('RGB',(1200,280*math.ceil(len(records)/4)),'white');draw=ImageDraw.Draw(sheet)
    for i,(record,row) in enumerate(zip(records,result['views'])):
        x0=(i%4)*300;y0=(i//4)*280
        raw=Image.open(record['rgb']).convert('RGB')
        if 'pixel_xy_1000' in row and all(0<=v<=1000 for v in row['pixel_xy_1000']):
            x,y=np.array(row['pixel_xy_1000'])/1000*[raw.width,raw.height]
            box=(max(0,int(x)-100),max(0,int(y)-100),min(raw.width,int(x)+100),min(raw.height,int(y)+100))
            panel=raw.crop(box);pd=ImageDraw.Draw(panel);xx=x-box[0];yy=y-box[1]
            pd.ellipse((xx-6,yy-6,xx+6,yy+6),outline='red',width=2)
            panel.thumbnail((245,215));sheet.paste(panel,(x0,y0+25))
            row['crop_xyxy_1000']=(np.array(box)/[raw.width,raw.height,raw.width,raw.height]*1000).tolist()
        draw.text((x0+3,y0+3),f"View {record['id']}: {row['support']}",fill='black')
        if row.get('pixel_xy_1000'):
            text='FULL xy: '+str([round(v,1) for v in row['pixel_xy_1000']])
            if row.get('depth_difference_m') is not None:text+=f"; dz {row['depth_difference_m']*1000:.1f} mm"
            draw.text((x0+3,y0+250),text,fill='black')
    sheet.save(output)
    result['source_report_sha256']=hashlib.sha256(Path(report_path).read_bytes()).hexdigest()
    return result
