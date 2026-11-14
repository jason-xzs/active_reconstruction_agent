"""Localize RGB feature boxes on current measured triangles, without GT labels.

Boxes are model hypotheses, not segmentation. The report exposes which objects
actually occupy a cited feature and supplies metric first-hit locations; it
does not choose component membership or change any triangle.
"""
import hashlib
import json
from pathlib import Path
import numpy as np


def summarize_hits(points, object_ids, names):
    points=np.asarray(points,float);object_ids=np.asarray(object_ids,int)
    if len(points)!=len(object_ids):raise ValueError('Mismatched ray hits')
    if not len(points):return {'hits':0,'objects':[],'surface_bbox_m':None,'surface_median_m':None}
    ids,counts=np.unique(object_ids,return_counts=True)
    rows=[{'name':names[int(i)],'hit_fraction':float(n/len(points)),'hits':int(n)} for i,n in zip(ids,counts)]
    rows.sort(key=lambda r:(-r['hits'],r['name']))
    return dict(hits=len(points),objects=rows,
        surface_bbox_m=np.quantile(points,[.05,.95],axis=0).tolist(),
        surface_median_m=np.median(points,axis=0).tolist())


def inspect_feature_membership(archive_path, calibration, inventory, destination, samples=17):
    from geometry.model_ray_visibility import ModelRayVisibility
    archive_path=Path(archive_path);destination=Path(destination)
    signature=hashlib.sha256(archive_path.read_bytes()).hexdigest()
    evidence=hashlib.sha256(json.dumps([calibration['views'],inventory],sort_keys=True).encode()).hexdigest()
    if destination.exists():
        cached=json.loads(destination.read_text())
        if cached['geometry_sha256']==signature and cached['evidence_sha256']==evidence:return cached
    triangles=[];object_ids=[];names=[]
    with np.load(archive_path,allow_pickle=False) as data:
        objects=json.loads(str(data['manifest']))['objects']
        for i,row in enumerate(objects):
            prefix=row['array_prefix'];v=data[prefix+'_vertices'];f=data[prefix+'_faces']
            matrix=np.array(row['matrix_world']);world=v@matrix[:3,:3].T+matrix[:3,3]
            triangles.append(world[f]);object_ids.extend([i]*len(f));names.append(row['name'])
    tri=np.concatenate(triangles);object_ids=np.array(object_ids)
    rays=ModelRayVisibility(tri.reshape(-1,3),np.arange(len(tri)*3).reshape(-1,3),engine='embree')
    views={v['id']:v for v in calibration['views']};features=[]
    for feature in inventory['features']:
        reports=[]
        for region in feature.get('image_regions',[]):
            view=views[region['view_id']];box=np.asarray(region['bbox_xyxy_1000'],float)
            if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box<0) or np.any(box>1000) or np.any(box[2:]<=box[:2]):
                raise ValueError('Invalid observed feature region')
            box=box*np.array([view['width'],view['height']]*2)/1000
            # Interior grid avoids sampling neighboring surfaces at box edges.
            lo=box[:2]+.15*(box[2:]-box[:2]);hi=box[2:]-.15*(box[2:]-box[:2])
            u,v=np.meshgrid(np.linspace(lo[0],hi[0],samples),np.linspace(lo[1],hi[1],samples))
            fx,fy,cx,cy=view['intrinsics'];eye=np.array(view['camera_position_object'])
            directions=np.column_stack(((u.ravel()-cx)/fx,(v.ravel()-cy)/fy,np.ones(u.size)))@np.array(view['camera_rotation_ros_to_object']).T
            directions/=np.linalg.norm(directions,axis=1)[:,None]
            origins=np.broadcast_to((eye-rays.origin)*rays.scale,directions.shape).copy().astype(np.float32)
            reach=float(np.linalg.norm(tri.reshape(-1,3)-eye,axis=1).max()+.01)
            hits=rays.surface.run(origins,directions.astype(np.float32),
                dists=np.full(len(directions),reach*rays.scale,np.float32),output=1)
            valid=hits['primID']>=0;points=eye+directions[valid]*(hits['tfar'][valid]/rays.scale)[:,None]
            report=summarize_hits(points,object_ids[hits['primID'][valid]],names)
            report.update(view_id=view['id'],sampled_rays=int(u.size),box_xyxy_1000=region['bbox_xyxy_1000'])
            reports.append(report)
        features.append(dict(feature_id=feature['feature_id'],views=reports))
    report=dict(geometry_sha256=signature,evidence_sha256=evidence,features=features,GT_read=False,API_calls=0,
        scope='First-hit intersections of CURRENT generated geometry inside observation-only RGB feature boxes. Boxes can include background or adjacent parts. Metric quantiles are localization hypotheses, not feature boundaries or part counts. Use cross-view agreement and membership images before splitting. Connected scan fragments are not automatically independent physical parts.')
    destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(json.dumps(report,indent=2))
    return report


def membership_for_model(report):
    """Keep all features/views but avoid repeating tiny island rows in prompts."""
    import copy
    result=copy.deepcopy(report)
    names=sorted({row['name'] for f in result['features'] for v in f['views'] for row in v['objects']})
    lookup={name:i for i,name in enumerate(names)};result['object_ids']=dict(enumerate(names))
    for feature in result['features']:
        for view in feature['views']:
            rows=view['objects'];view['objects']=rows[:5]
            view['other_objects_count']=len(rows[5:])
            view['other_objects_hit_fraction']=sum(r['hit_fraction'] for r in rows[5:])
            for row in view['objects']:
                row['object_id']=lookup[row.pop('name')];row['hit_fraction']=round(row['hit_fraction'],4)
            for key in ('surface_bbox_m','surface_median_m'):
                if view[key] is not None:view[key]=np.round(view[key],6).tolist()
    result['summary_scope']='Five largest hit contributors per feature/view; full smaller-fragment list retained in feature_hits.json. No feature or view omitted.'
    return result
