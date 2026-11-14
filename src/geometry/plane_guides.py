"""Associate RGB-derived plane equations with calibrated image locations."""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import minimum_filter


def projected_support(points,view):
    pc=(points-np.asarray(view['camera_position_object']))@np.asarray(view['camera_rotation_ros_to_object'])
    k=np.asarray(view['intrinsics']);uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-12)*k[:2]+k[2:]
    inside=(pc[:,2]>.005)&(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<view['width'])&(uv[:,1]<view['height'])
    ids=np.flatnonzero(inside);xy=np.floor(uv[ids]).astype(int)
    zbuffer=np.full((view['height'],view['width']),np.inf)
    np.minimum.at(zbuffer,(xy[:,1],xy[:,0]),pc[ids,2])
    nearest=minimum_filter(zbuffer,size=3,mode='constant',cval=np.inf)
    visible=np.zeros(len(points),bool)
    visible[ids]=pc[ids,2]<=nearest[xy[:,1],xy[:,0]]+.0015
    return uv,visible


def write_plane_guides(output, calibration):
    output=Path(output);evidence=calibration.get('rgb_plane_hypotheses',{})
    if evidence.get('GT_read') is not False or evidence.get('sensor_depth_used') is not False:
        raise ValueError('Plane guide requires audited RGB correspondence hypotheses')
    planes=evidence.get('planes',[])
    if not planes:raise ValueError('No acquired plane hypotheses to display')
    mvs=Path(calibration['_rgb_surface_evidence'])
    protocol=json.loads((mvs/'protocol.json').read_text())
    if protocol.get('GT_used_for_generation') is not False or protocol.get('sensor_depth_used') is not False:
        raise ValueError('Plane points require audited RGB-only provenance')
    pointfile=mvs/'target_points.npz'
    if hashlib.sha256(pointfile.read_bytes()).hexdigest()!=evidence.get('target_points_sha256'):
        raise ValueError('Plane guide point cloud differs from fitted evidence')
    points=np.load(pointfile)['xyz'];points=points[np.isfinite(points).all(axis=1)]
    root=output/'plane_guides';root.mkdir(exist_ok=True)
    colors=['#c62828','#1565c0','#168039','#9c27b0','#b65e00']
    font=ImageFont.load_default(size=13);rows=[]
    for view in [v for v in calibration['views'] if v.get('phase')=='pregrasp'][:3]:
        photo=Image.open(output/'inputs'/view['image']).convert('RGB')
        if photo.size!=(view['width'],view['height']):raise ValueError('Calibrated image size mismatch')
        annotated=photo.copy();draw=ImageDraw.Draw(annotated);shown=[]
        uv,visible=projected_support(points,view)
        for index,plane in enumerate(planes):
            projection=next((p for p in plane.get('calibrated_projections',[]) if p['view_id']==view['id']),None)
            if projection is None:continue
            center=np.asarray(projection['center_xy_pixels'],float)
            corners=np.asarray(projection['support_rectangle_xy_pixels'],float)
            equation=np.asarray(plane['plane_equation_n_dot_x_plus_d_equals_zero'],float)
            if center.shape!=(2,) or corners.shape!=(4,2) or equation.shape!=(4,) or not np.isfinite(np.r_[center,corners.ravel(),equation]).all():
                raise ValueError('Invalid projected plane hypothesis')
            color=colors[index%len(colors)]
            # Draw acquired correspondence locations, never the statistical
            # support rectangle as if it were an object/plate outline.
            membership=np.abs(points@equation[:3]+equation[3])<=evidence.get('distance_threshold_mm',.7)*.001
            ids=np.flatnonzero(membership&visible)
            if len(ids)>180:ids=ids[np.linspace(0,len(ids)-1,180,dtype=int)]
            for x,y in uv[ids]:draw.ellipse((x-1,y-1,x+1,y+1),fill=color)
            if len(ids):
                x,y=np.median(uv[ids],axis=0)
                draw.text((min(photo.width-35,x+7),max(0,y-15)),f"P{plane['plane_id']}",fill=color,font=font,stroke_width=1,stroke_fill='white')
            shown.append({'plane_id':plane['plane_id'],'equation_n_dot_x_plus_d_equals_zero':equation.tolist(),
                          'RGB_support_points':plane['sample_support_points'],'rms_residual_mm':plane['rms_residual_mm'],
                          'displayed_projected_points':len(ids)})
        footer=100+24*len(shown)
        canvas=Image.new('RGB',(photo.width*2,photo.height+footer),'white')
        canvas.paste(photo,(0,0));canvas.paste(annotated,(photo.width,0));draw=ImageDraw.Draw(canvas)
        y=photo.height+8
        labels=[f"View {view['id']}: unchanged RGB (left) | projected RGB-correspondence points (right)",
                'Point-cloud depth filtering is approximate; colored dots do NOT establish a full visible plate.',
                'Normals are unoriented. Use n dot (X,Y,Z) + d = 0; a center coordinate is NOT an offset.']
        for label in labels:draw.text((8,y),label,fill='black',font=font);y+=23
        for row in shown:
            e=row['equation_n_dot_x_plus_d_equals_zero']
            text=f"P{row['plane_id']}: {e[0]:+.4f} X {e[1]:+.4f} Y {e[2]:+.4f} Z {e[3]:+.5f} = 0 (metres); RGB points {row['RGB_support_points']}"
            draw.text((8,y),text,fill=colors[row['plane_id']%len(colors)],font=font);y+=24
        path=root/f"view_{view['id']}.png";canvas.save(path)
        rows.append({'view_id':view['id'],'image':str(path),'planes':shown,
                     'source_image_sha256':hashlib.sha256((output/'inputs'/view['image']).read_bytes()).hexdigest()})
    report={'views':rows,'GT_read':False,'sensor_depth_used':False,
            'plane_evidence_sha256':hashlib.sha256(json.dumps(evidence,sort_keys=True).encode()).hexdigest(),
            'point_visibility_proxy':'3x3 nearest projected RGB-cloud depth, 1.5 mm allowance; not sensor depth or visibility truth',
            'scope':'Only acquired RGB correspondence hypotheses and calibration. Original RGB preserved beside annotations. '
                    'A projected patch need not be visible or belong to a separate physical plate; point-cloud depth filtering is approximate. Inspect actual RGB. '
                    'Do not extrude the statistical support rectangle. Hidden thickness and through-status remain unknown.'}
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
