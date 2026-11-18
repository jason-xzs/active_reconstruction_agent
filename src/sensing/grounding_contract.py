"""Typed RGB-only grounding output; no pose, mesh or depth fields are accepted."""
import json,math


def reuse_same_capture(reference,records,target):
    """Reuse identity only for a virtually identical known-instance RGB pack.

    Tolerances use BYTE RGB values. New views still require grounding. Current
    SAM masks and independent depth registration remain mandatory after reuse.
    """
    import hashlib
    from pathlib import Path
    import numpy as np
    from PIL import Image
    reference=Path(reference);saved=json.loads(reference.read_text());ids=[r['camera'] for r in records]
    if saved.get('camera_ids')!=ids or saved.get('target_identity_reference'):
        return None,{'accepted':False,'reason':'different_camera_or_grounding_contract'}
    if saved.get('review_crops_xywh_fullwh'):
        # Reuse the FINAL full-image pixel labels, not the earlier rejected
        # segmentation or its crop coordinates. Current SAM still checks them.
        from sensing.mask_review_coordinates import restore_full_image_grounding
        if (saved.get('review_display_resize') not in ('512_square_normalized_xy_invert_to_original_crop',
                                                      '1000_square_pixel_xy_invert_to_original_crop')
                or not saved.get('crop_result')):
            return None,{'accepted':False,'reason':'unverified_review_coordinate_contract'}
        restored=restore_full_image_grounding(saved['crop_result'],saved['review_crops_xywh_fullwh'])
        if restored!=saved['result']:return None,{'accepted':False,'reason':'review_full_image_labels_changed'}
    if '\nTarget description: '+target+'\nCamera order: '+json.dumps(ids) not in saved.get('prompt',''):
        return None,{'accepted':False,'reason':'different_target_request'}
    result=parse_grounding({'output':[{'type':'function_call','name':'report_rgb_grounding',
        'arguments':json.dumps(saved['result'])}]},ids)
    checks=[]
    for old,new in zip(saved['images'],records):
        before=np.asarray(Image.open(old).convert('RGB')).astype(float)
        after=np.asarray(Image.open(new['rgb']).convert('RGB')).astype(float)
        if before.shape!=after.shape:return None,{'accepted':False,'reason':'image_raster_changed'}
        diff=np.abs(after-before);camera=result['cameras'][new['camera']]
        row={'camera':new['camera'],'byte_MAE':float(diff.mean()),'byte_p999':float(np.quantile(diff,.999))}
        accepted=row['byte_MAE']<=.25 and row['byte_p999']<=6
        if camera['visible']:
            h,w=diff.shape[:2];x0,y0,x1,y1=np.rint(np.asarray(camera['box_xyxy_1000'])*[w,h,w,h]/1000).astype(int)
            crop=diff[max(0,y0):min(h,y1),max(0,x0):min(w,x1)]
            if not crop.size:return None,{'accepted':False,'reason':'empty_target_crop'}
            row.update(target_byte_MAE=float(crop.mean()),target_byte_p995=float(np.quantile(crop,.995)))
            accepted&=row['target_byte_MAE']<=.75 and row['target_byte_p995']<=8
            for point in camera['positive_points_1000']+camera['negative_points_1000']:
                x,y=np.rint(np.asarray(point)*[w,h]/1000).astype(int)
                patch=diff[max(0,y-2):min(h,y+3),max(0,x-2):min(w,x+3)]
                accepted&=bool(patch.size and patch.max()<=8)
        row.update(reference_sha256=hashlib.sha256(Path(old).read_bytes()).hexdigest(),current_sha256=hashlib.sha256(Path(new['rgb']).read_bytes()).hexdigest())
        checks.append(row)
        if not accepted:return None,{'accepted':False,'reason':'RGB_changed_beyond_render_noise','checks':checks}
    return result,{'accepted':True,'API_calls':0,'GT_read':False,'checks':checks,
        'reference_sha256':hashlib.sha256(reference.read_bytes()).hexdigest(),
        'scope':'Near-identical known-instance RGB replay only; cached identity is neither pose nor geometry. Current SAM masks and measured-depth registration must still pass.'}


def grounding_tool(camera_ids):
    point={'type':'array','items':{'type':'number'}}
    fields={'visible':{'type':'boolean'},'box_xyxy_1000':point,
        'positive_points_1000':{'type':'array','items':point},
        'negative_points_1000':{'type':'array','items':point},
        'occluded_by_robot':{'type':'boolean'}}
    camera={'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}
    cameras={'type':'object','properties':{name:camera for name in camera_ids},
        'required':list(camera_ids),'additionalProperties':False}
    return {'type':'function','name':'report_rgb_grounding',
        'description':'Report visible target pixels in the supplied RGB images. No hidden geometry or 3D pose.',
        'strict':True,'parameters':{'type':'object','properties':{'cameras':cameras},
            'required':['cameras'],'additionalProperties':False}}


def parse_grounding(payload,camera_ids):
    if not isinstance(payload,dict):raise ValueError('Grounding response must be an object')
    calls=[item for item in payload.get('output',[]) if item.get('type')=='function_call']
    if len(calls)!=1 or calls[0].get('name')!='report_rgb_grounding':
        raise ValueError('Expected one RGB grounding tool result')
    result=json.loads(calls[0]['arguments'])
    if not isinstance(result,dict) or set(result)!={'cameras'} or not isinstance(result['cameras'],dict) or set(result['cameras'])!=set(camera_ids):
        raise ValueError('Grounding camera IDs differ from supplied RGB')
    def coordinates(value,n):
        return (isinstance(value,list) and len(value)==n and
            all(type(x) in (int,float) and math.isfinite(x) and 0<=x<=1000 for x in value))
    for rec in result['cameras'].values():
        if not isinstance(rec,dict) or set(rec)!={'visible','box_xyxy_1000','positive_points_1000','negative_points_1000','occluded_by_robot'}:
            raise ValueError('Unexpected grounding fields')
        if type(rec['visible']) is not bool or type(rec['occluded_by_robot']) is not bool:
            raise ValueError('Grounding visibility must be boolean')
        box=rec['box_xyxy_1000']
        if not coordinates(box,4):raise ValueError('Grounding box is not finite image coordinates')
        if rec['visible'] and not (box[2]>box[0] and box[3]>box[1]):raise ValueError('Visible target box has no area')
        for field in ('positive_points_1000','negative_points_1000'):
            if not isinstance(rec[field],list) or not all(coordinates(point,2) for point in rec[field]):
                raise ValueError('Grounding points are not finite image coordinates')
        if rec['visible'] and not 1<=len(rec['positive_points_1000'])<=3:
            raise ValueError('Visible target requires one to three RGB points')
    return result
