"""Apply an audited RGB mask revision without changing replay pixels/poses."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image


def apply_review(calibration,inputs,review,mvs):
    inputs,review,mvs=Path(inputs),Path(review),Path(mvs)
    if json.loads((review/'status.json').read_text()).get('state')!='completed':raise ValueError('Mask review is incomplete')
    report=json.loads((review/'mask_review.json').read_text())
    if report.get('GT_read') is not False or report.get('sensor_depth_used') is not False:raise ValueError('Mask revision is not RGB-only')
    old_mvs=calibration.get('_measurement_io',{}).get('mvs')
    protocol=json.loads((mvs/'protocol.json').read_text())
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if (protocol.get('mask_only_rebind_from')!=old_mvs or protocol.get('stereo_recomputed') is not False
            or protocol.get('source_observations_sha256')!=digest(review/'observations.jsonl')):
        raise ValueError('Rebound stereo does not belong to the same RGB/pose prefix')
    records={(r['step'],r['camera']):r for r in map(json.loads,(review/'observations.jsonl').read_text().splitlines())}
    changes={(r['step'],r['camera']):r for r in report['rows']}
    revised=[]
    for view in calibration['views']:
        key=(view['capture_index'],view['source_camera'])
        if key not in changes:continue
        r=records[key];change=changes[key]
        if digest(r['rgb'])!=change['rgb_sha256'] or digest(r['mask_npy'])!=change['reviewed_mask_sha256']:
            raise ValueError('Reviewed input bytes changed')
        raw=Image.open(r['rgb']).convert('RGB')
        if not np.array_equal(np.asarray(raw),np.asarray(Image.open(inputs/view['raw_context']).convert('RGB'))):
            raise ValueError('Replay raw RGB differs from mask-review RGB')
        fx,fy,cx,cy=r['intrinsics'];vfx,vfy,vcx,vcy=view['intrinsics'];scale=vfx/fx
        shift=.5 if view.get('pixel_center_convention')=='integer_center_half_pixel_resize' else 0.
        x0=cx+shift-(vcx+shift)/scale;y0=cy+shift-(vcy+shift)/scale;size=view['width']/scale
        if (not np.isclose(vfy/fy,scale,atol=1e-8) or view['width']!=view['height']
                or not np.allclose([x0,y0,size],np.rint([x0,y0,size]),atol=1e-5)):
            raise ValueError('Replay crop transform cannot be reconstructed exactly')
        x0,y0,size=np.rint([x0,y0,size]).astype(int)
        mask=np.load(r['mask_npy']).astype(bool);rgb=np.array(raw);rgb[~mask]=255
        canvas=Image.new('RGB',(size,size),'white');canvas.paste(Image.fromarray(rgb),(-x0,-y0))
        canvas.resize((view['width'],view['height']),Image.Resampling.LANCZOS).save(inputs/view['image'])
        canvas=Image.new('L',(size,size),0);canvas.paste(Image.fromarray(mask.astype(np.uint8)*255),(-x0,-y0))
        canvas.resize((view['width'],view['height']),Image.Resampling.NEAREST).save(inputs/view['mask'])
        view['visible_pixels_original']=int(mask.sum());view['mask_review']=str(review/'mask_review.json')
        revised.append({'view_id':view['id'],'step':key[0],'camera':key[1],
            'crop_xy_size':[int(x0),int(y0),int(size)],'original_camera_unchanged':True})
    calibration['color_observations']=[dict(r,mask_npy=records[(r['step'],r['camera'])]['mask_npy'],
        mask_source='SAM2.1_RGB_prediction_API_reviewed') if (r['step'],r['camera']) in changes else r
        for r in calibration.get('color_observations',[])]
    calibration['_measurement_io'].update(mvs=str(mvs),snapshot=str(review))
    calibration['mask_revision']={'review':str(review),'review_sha256':digest(review/'mask_review.json'),
        'extra_mask_review_API_calls':report['api_calls'],'views':revised,'raw_RGB_and_calibration_unchanged':True,
        'scope':'Foreground masks and observed-color validity revised by API+SAM from the same acquired RGB; no new physical observations or GT. Stereo is reused unchanged.'}
    if not revised:raise ValueError('No selected replay view belongs to the mask review')
    return calibration['mask_revision']
