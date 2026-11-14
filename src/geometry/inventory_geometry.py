"""Read-only local candidate-geometry checks at RGB-localized feature boxes.

An exactly planar generated patch cannot substantiate a claimed concavity.
This checks a candidate, not reference geometry; image localization and relief
interpretation remain fallible, so nonplanarity is never a quality pass.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from geometry.model_ray_visibility import ModelRayVisibility


RELIEF_KINDS = {'convex', 'concave', 'aperture', 'relief_ambiguous'}


def flat_views_contradict(views):
    flat=[v for v in views if v.get('effectively_planar') and v.get('camera_direction_object')]
    for i,left in enumerate(flat):
        for right in flat[i+1:]:
            if left['view_id']==right['view_id']:continue
            cosine=np.clip(np.dot(left['camera_direction_object'],right['camera_direction_object']),-1,1)
            if np.degrees(np.arccos(cosine))>=5:return True
    return False


def box_pixels(view, normalized, expansion=1.35):
    box = np.asarray(normalized, float)
    if box.shape != (4,) or not np.isfinite(box).all() or np.any(box < 0) or np.any(box > 1000):
        raise ValueError('Invalid normalized region')
    box = box * np.array([view['width'], view['height']]*2)/1000
    if box[2] <= box[0] or box[3] <= box[1]: raise ValueError('Empty region')
    center = (box[:2]+box[2:])/2; half = (box[2:]-box[:2])*expansion/2
    lo = np.maximum(0, np.floor(center-half)); hi = np.minimum([view['width'],view['height']], np.ceil(center+half))
    if min(hi-lo) < 6: raise ValueError('Region too small to inspect reliably')
    return np.r_[lo, hi].astype(int)


def inspect_patch(scene, vertices, view, box, samples=25):
    rotation = np.asarray(view['camera_rotation_ros_to_object'], float)
    camera = np.asarray(view['camera_position_object'], float)
    fx, fy, cx, cy = view['intrinsics']
    if (rotation.shape != (3,3) or camera.shape != (3,) or not np.isfinite(rotation).all()
            or not np.isfinite(camera).all() or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5)
            or np.linalg.det(rotation)<.999 or min(fx,fy)<=0):
        raise ValueError('Invalid calibrated projection')
    if samples<5: raise ValueError('Insufficient inspection grid')
    u,v = np.meshgrid(np.linspace(box[0]+.5,box[2]-.5,samples), np.linspace(box[1]+.5,box[3]-.5,samples))
    directions = np.column_stack(((u.ravel()-cx)/fx,(v.ravel()-cy)/fy,np.ones(u.size))) @ rotation.T
    directions /= np.linalg.norm(directions,axis=1)[:,None]
    reach = float(np.linalg.norm(vertices-camera,axis=1).max()+.01)
    distance = scene.first_hit_distance(camera,camera+directions*reach,extra_distance_m=0)
    valid = np.isfinite(distance)&(distance>.001)
    report = {'sampled_rays':len(valid),'hit_fraction':float(valid.mean()),'box_xyxy_pixels':np.asarray(box).tolist(),
              'effectively_planar':False,'max_plane_residual_mm':None,'planar_span_mm':None}
    if valid.sum()<16:return report
    points = camera+directions[valid]*distance[valid,None]
    _,s,basis = np.linalg.svd(points-points.mean(axis=0),full_matrices=False)
    error = np.abs((points-points.mean(axis=0))@basis[-1])
    uv=(points-points.mean(axis=0))@basis[:2].T; span=np.ptp(uv,axis=0)
    # This is numerical planarity of the generated mesh, not an accuracy
    # threshold against truth. A miss, real relief, or discontinuity prevents
    # this narrow contradiction from being asserted.
    report.update(max_plane_residual_mm=float(error.max()*1000),planar_span_mm=(span*1000).tolist(),
                  effectively_planar=bool(valid.mean()>=.995 and min(span)>.0005 and error.max()<.00001),
                  numerical_planarity_tolerance_m=.00001)
    return report


def inspect_inventory_geometry(output, calibration, inventory, mesh_path, images):
    import trimesh
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    mesh_path=Path(mesh_path);mesh=trimesh.load(mesh_path,force='mesh',process=False)
    scene=ModelRayVisibility(mesh.vertices,mesh.faces,engine='embree')
    view_map={v['id']:v for v in calibration['views']}; image_map=dict(zip(view_map,images)); reports=[]
    inputs=mesh_path.parent/'inputs'
    for feature in inventory['features']:
        if feature['visible_geometry'] not in RELIEF_KINDS:continue
        row={'feature_id':feature['feature_id'],'hypothesized_relief':feature['visible_geometry'],'views':[]}
        for region in feature.get('image_regions',[]):
            view=view_map[region['view_id']]
            if view.get('phase')!='pregrasp':raise ValueError('Local relief check requires a clean observed view')
            try:box=box_pixels(view,region['bbox_xyxy_1000'])
            except ValueError:
                row['views'].append({'view_id':view['id'],'unavailable':'Image region too small or invalid','effectively_planar':False});continue
            report=inspect_patch(scene,np.asarray(mesh.vertices),view,box);report['view_id']=view['id']
            eye=np.asarray(view['camera_position_object']);report['camera_direction_object']=(eye/max(np.linalg.norm(eye),1e-12)).tolist()
            gray=Path(image_map[view['id']]).parent/'geometry'/Path(image_map[view['id']]).name
            observed=inputs/view['image']
            canvas=Image.new('RGB',(640,352),'white');draw=ImageDraw.Draw(canvas);font=ImageFont.load_default(size=14)
            for i,(path,label) in enumerate([(observed,'Observed RGB (predicted mask)'),(gray,'Current candidate: GEOMETRY ONLY')]):
                im=Image.open(path).convert('RGB')
                if im.size!=(view['width'],view['height']):raise ValueError('Region projection and image dimensions differ')
                crop=im.crop(tuple(box));scale=314/max(crop.size)
                crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.NEAREST)
                canvas.paste(crop,(i*320+(320-crop.width)//2,30+(320-crop.height)//2));draw.text((i*320+4,6),label,font=font,fill='black')
            path=output/f"{feature['feature_id']}_view_{view['id']}.png";canvas.save(path)
            report.update(image=str(path),observed_image_sha256=hashlib.sha256(observed.read_bytes()).hexdigest(),
                          gray_image_sha256=hashlib.sha256(gray.read_bytes()).hexdigest())
            row['views'].append(report)
        # One flat view can be caused by an imprecise box or ambiguous
        # feature localization. Require two independently cited clean views.
        row['flat_patch_contradiction']=flat_views_contradict(row['views'])
        reports.append(row)
    report={'features':reports,'candidate_mesh_sha256':hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
            'GT_read':False,'sensor_depth_used':False,'quality_pass':None,'minimum_view_separation_deg':5,
            'scope':'First-hit rays into the CURRENT GENERATED mesh at API-localized clean-RGB feature regions. Two numerically flat patches contradict an asserted relief hypothesis; inspect crop localization. A nonflat patch does not prove correct geometry, through-depth, or the original RGB interpretation. Geometry is never edited by this check.'}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
