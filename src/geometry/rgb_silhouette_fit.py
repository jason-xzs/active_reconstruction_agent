"""Small global mesh corrections from clean calibrated RGB silhouettes only.

No object-specific primitive, source mesh, GT pose, or depth enters this module.
The same scale/translation applies to every part; shape and topology stay fixed.
"""
import cv2
import numpy as np
from scipy.optimize import minimize


def associate_part_edges(observed_xy,projected_xy,active_samples,max_distance_px=12.,margin_px=.5):
    """Freeze local edge ownership before fitting a named component.

    Nearby flange/rail edges are not constraints for a bolt just because they
    fall inside its rectangular crop. Ambiguous observations are left unused.
    This is conditional geometric association, not semantic recognition.
    """
    from scipy.spatial import cKDTree
    observed_xy=np.asarray(observed_xy,float);projected_xy=np.asarray(projected_xy,float)
    active=np.asarray(active_samples,bool)
    if not len(observed_xy) or not active.any():return np.zeros(len(observed_xy),bool)
    own=cKDTree(projected_xy[active]).query(observed_xy)[0]
    other=cKDTree(projected_xy[~active]).query(observed_xy)[0] if (~active).any() else np.full(len(own),np.inf)
    return (own<=max_distance_px)&(other-own>margin_px)


def fitting_calibration(source):
    """Include declared frozen fixture holdouts without altering generator input.

    Every added image and the fixture calibration must match generation-time
    hashes. No reference geometry or pose alignment is accessed.
    """
    import hashlib,json
    from pathlib import Path
    source=Path(source);meta=json.loads((source/'metadata.json').read_text())
    cal=json.loads((source/'inputs/cameras.json').read_text())
    protocol=meta.get('input_protocol',{})
    if not meta.get('heldout_view_ids') or not isinstance(protocol,dict) or not protocol.get('static_fixture_calibration'):
        return cal
    original=Path(meta['source'])/'inputs/cameras.json'
    if hashlib.sha256(original.read_bytes()).hexdigest()!=meta['source_observations_sha256']:
        raise ValueError('Frozen fixture calibration changed')
    frozen=json.loads(original.read_text());lookup={v['id']:v for v in frozen['views']}
    if any(lookup.get(v['id'])!=v for v in cal['views']):raise ValueError('Generation cameras changed')
    for view in frozen['views']:
        if view['id'] not in meta['heldout_view_ids']:continue
        image=source/'inputs'/view['image']
        if hashlib.sha256(image.read_bytes()).hexdigest()!=meta['input_files_sha256']['inputs/'+view['image']]:
            raise ValueError('Frozen held-out RGB changed')
        if view['id'] not in {v['id'] for v in cal['views']}:cal['views'].append(view)
    return cal


def fit_mesh_edges(parts, views, images, *, iterations=240, holdout_ids=(), device=None, active_parts=None,axial_rotation=False,part_masks=None):
    """Fit named REAL mesh creases, including interior boundaries, to RGB edges.

    Cameras stay fixed. Geometry comes only from the current generated asset;
    observed edges come only from RGB. Smooth per-part XYZ/scale transforms keep
    holes and topology. Visibility is recomputed against the complete candidate.
    This proposal still requires actual rendering and attachment checks.
    """
    import torch
    import trimesh
    from geometry.model_ray_visibility import ModelRayVisibility
    if not 3<=len(views)==len(images)<=8 or not parts:
        raise ValueError('Need named current mesh parts and 3..8 RGB views')
    if any(v.get('phase') not in ('pregrasp','pregrasp_auxiliary') for v in views):
        raise ValueError('Held image constraints require a separate pose/occlusion model')
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    dtype=torch.float64
    tensor=lambda a:torch.as_tensor(np.asarray(a),dtype=dtype,device=device)
    names=list(parts);centers=[];samples=[];groups=[];meshes=[];points_by_part=[];sampling_report={}
    active=np.array([active_parts is None or n in active_parts for n in names])
    if not active.any() or (active_parts is not None and set(active_parts)-set(names)):raise ValueError('Unknown/empty active part set')
    for group,name in enumerate(names):
        m=trimesh.Trimesh(parts[name]['vertices'],parts[name]['faces'],process=False)
        m.merge_vertices();meshes.append(m);centers.append((m.bounds[0]+m.bounds[1])*.5)
        edges=m.face_adjacency_edges[m.face_adjacency_angles>np.radians(22)]
        boundary=m.edges_unique[np.bincount(m.edges_unique_inverse,minlength=len(m.edges_unique))==1]
        edges=np.unique(np.vstack((edges,boundary)),axis=0)
        if part_masks is not None and active[group]:
            # Smooth cylindrical sides have apparent contours without any
            # sharp crease. Sample their mesh edges too, then retain only
            # visible projected outlines in visibility(). Cap-only samples
            # cannot explain a complete observed cylinder silhouette.
            edges=m.edges_unique
        if not len(edges):raise ValueError('No manufactured creases in '+name)
        points=[]
        # Fixed 0.8 mm sampling leaves 8 px gaps in a close-up. Reverse
        # distances to those sparse points then penalize the CORRECT edge,
        # and the 2 px coverage check rejects useful edits. Resolve the
        # projected curve at <=0.75 px under every supplied camera instead.
        center=(m.bounds[0]+m.bounds[1])*.5
        metric_steps=[.75*max(.01,np.linalg.norm(np.asarray(v['camera_position_object'])-center)-np.linalg.norm(m.extents)*.5)/max(v['intrinsics'][:2]) for v in views]
        spacing=max(.00001,min(.0008,min(metric_steps)))
        for edge in edges:
            a,b=m.vertices[edge];n=max(2,int(np.ceil(np.linalg.norm(a-b)/spacing))+1)
            points.extend(a+(b-a)*np.linspace(0,1,n)[:,None])
        points=np.unique(np.round(points,8),axis=0)
        count=len(points);budget=8000 if active_parts is not None and active[group] else 2000
        if len(points)>budget:points=points[np.linspace(0,len(points)-1,budget).astype(int)]
        sampling_report[name]={'requested_spacing_m':spacing,'samples_before_cap':count,'samples_used':len(points),'capped':count>budget,
            'mode':'all_edges_filtered_to_visible_contour' if part_masks is not None and active[group] else 'manufactured_creases'}
        points_by_part.append(points);samples.extend(points);groups.extend([group]*len(points))
    centers=np.array(centers);samples=np.array(samples);groups=np.array(groups)
    bounds=np.array([m.bounds for m in meshes]);axial=[];mates=[];coaxial=[]
    for m in meshes:
        variance=np.var(m.vertices,axis=0)
        pairs=[(abs(variance[a]-variance[b])/max(variance[a],variance[b],1e-12),a,b) for a,b in ((0,1),(0,2),(1,2))]
        error,a,b=min(pairs);axial.append((a,b) if error<.035 else None)
    for i in range(len(names)):
        for j in range(i):
            if axial[i] is not None and axial[i]==axial[j]:
                aa=list(axial[i])
                if np.linalg.norm(centers[i,aa]-centers[j,aa])<.00015:coaxial.append((i,j,aa))
            for axis in range(3):
                other=[a for a in range(3) if a!=axis]
                overlap=np.minimum(bounds[i,1,other],bounds[j,1,other])-np.maximum(bounds[i,0,other],bounds[j,0,other])
                if np.min(overlap)<.001:continue
                for upper,lower in ((i,j),(j,i)):
                    gap=bounds[lower,0,axis]-bounds[upper,1,axis]
                    if abs(gap)<.00015:mates.append((upper,lower,axis,float(gap)))
    base=tensor(samples);pivot=tensor(centers)[groups];raw=torch.zeros((len(names),7 if axial_rotation else 6),device=device,dtype=dtype,requires_grad=True)
    # Circular cross-section scale alone cannot align a hex head's orientation.
    # Rotate only around its existing symmetry axis; side-contacting parts stay
    # frozen in angle because their mating constraints are not rotation-aware.
    rotation_axes=[]
    for i,pair in enumerate(axial):
        axis=next((a for a in range(3) if pair is not None and a not in pair),None)
        if any(i in (u,l) and a!=axis for u,l,a,_ in mates):axis=None
        rotation_axes.append(axis if axial_rotation and active[i] else None)
    fields=[];targets=[];edge_association=[]
    source_union=trimesh.util.concatenate(meshes)
    source_rays=ModelRayVisibility(source_union.vertices,source_union.faces) if active_parts is not None else None
    for view_index,(v,im) in enumerate(zip(views,images)):
        if im.shape[:2]!=(v['height'],v['width']):raise ValueError('Image/calibration size mismatch')
        edge=cv2.Canny(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),45,100)>0
        if edge.sum()<20:raise ValueError('Too few RGB edges')
        if part_masks is not None:
            mask=np.asarray(part_masks[view_index],bool)
            if active_parts is None or len(active_parts)!=1 or mask.shape!=edge.shape:raise ValueError('Part masks require one named part and matching camera size')
            # A part silhouette is a different objective from all visible
            # creases. Pair its outline with the MODEL outline, not its
            # internal hex-face edges or view-dependent shading boundaries.
            inner=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            edge=mask&~inner
        y,x=np.where(edge);xy=np.c_[x,y]
        if active_parts is not None:
            pc=(samples-v['camera_position_object'])@np.asarray(v['camera_rotation_ros_to_object'])
            k=np.asarray(v['intrinsics']);uv=pc[:,:2]/np.maximum(pc[:,2,None],.005)*k[:2]+k[2:]
            lo=uv[active[groups]].min(0)-12;hi=uv[active[groups]].max(0)+12
            xy=xy[np.all((xy>=lo)&(xy<=hi),axis=1)]
            visible=source_rays.visible(v['camera_position_object'],samples,tolerance_m=.00035)&(pc[:,2]>.005)
            belongs=np.ones(len(xy),bool) if part_masks is not None else associate_part_edges(xy,uv[visible],active[groups][visible])
            edge_association.append({'view_id':v['id'],'crop_edge_pixels':len(xy),
                'assigned_edge_pixels':int(belongs.sum()),'unassigned_or_other_part':int((~belongs).sum())})
            xy=xy[belongs];edge=np.zeros_like(edge);edge[xy[:,1],xy[:,0]]=True
        fields.append(tensor(cv2.distanceTransform((~edge).astype(np.uint8),cv2.DIST_L2,5))[None,None])
        if len(xy)>1400:xy=xy[np.linspace(0,len(xy)-1,1400).astype(int)]
        targets.append(tensor(xy))
    def parameters():
        enabled=tensor(active)[:,None]
        delta=.006*torch.tanh(raw[:,:3])*enabled;logs=.5*torch.tanh(raw[:,3:6])*enabled
        # Preserve circular/symmetric cross-sections already present in the
        # authored mesh; independent XY stretching turns round bolts into ovals.
        rows=[]
        for k,pair in enumerate(axial):
            row=logs[k]
            if pair is not None:
                avg=(row[pair[0]]+row[pair[1]])*.5
                row=torch.stack([avg if a in pair else row[a] for a in range(3)])
            rows.append(row)
        return delta,torch.exp(torch.stack(rows))
    def rotations():
        rows=[]
        for i,axis in enumerate(rotation_axes):
            identity=torch.eye(3,device=device,dtype=dtype)
            if axis is None:rows.append(identity);continue
            unit=np.eye(3)[axis];x,y,z=unit
            cross=tensor([[0,-z,y],[z,0,-x],[-y,x,0]])
            angle=(np.pi/6)*torch.tanh(raw[i,6])
            rows.append(identity+torch.sin(angle)*cross+(1-torch.cos(angle))*(cross@cross))
        return torch.stack(rows)
    def assembly_penalty():
        delta,scale=parameters();values=[]
        for upper,lower,axis,gap in mates:
            hi=(bounds[upper,1,axis]-centers[upper,axis])*scale[upper,axis]+centers[upper,axis]+delta[upper,axis]
            lo=(bounds[lower,0,axis]-centers[lower,axis])*scale[lower,axis]+centers[lower,axis]+delta[lower,axis]
            values.append(((lo-hi-gap)/.0005)**2)
        for i,j,axes in coaxial:
            values.extend(((delta[i,axes]-delta[j,axes])/.0005)**2)
        return torch.stack(values).mean() if values else raw.sum()*0
    def transform():
        delta,scale=parameters()
        scaled=(base-pivot)*scale[groups]
        return torch.einsum('nij,nj->ni',rotations()[groups],scaled)+pivot+delta[groups]
    def visibility():
        delta,scale=parameters();delta=delta.detach().cpu().numpy();scale=scale.detach().cpu().numpy()
        rotation=rotations().detach().cpu().numpy()
        mm=[]
        for k,m in enumerate(meshes):
            copy=m.copy();copy.vertices=((m.vertices-centers[k])*scale[k])@rotation[k].T+centers[k]+delta[k];mm.append(copy)
        union=trimesh.util.concatenate(mm);rays=ModelRayVisibility(union.vertices,union.faces)
        xyz=transform().detach().cpu().numpy()
        result=[]
        for v in views:
            seen=rays.visible(v['camera_position_object'],xyz,tolerance_m=.00035)
            if part_masks is not None:
                k=int(np.flatnonzero(active)[0]);mask=silhouette(mm[k].vertices,mm[k].faces,v).astype(np.uint8)
                contour=mask.astype(bool)&~cv2.erode(mask,np.ones((3,3),np.uint8)).astype(bool)
                distance=cv2.distanceTransform((~contour).astype(np.uint8),cv2.DIST_L2,5)
                pc=(xyz-v['camera_position_object'])@np.asarray(v['camera_rotation_ros_to_object']);intr=np.asarray(v['intrinsics'])
                uv=np.rint(pc[:,:2]/np.maximum(pc[:,2,None],.005)*intr[:2]+intr[2:]).astype(int)
                inside=(uv[:,0]>=0)&(uv[:,0]<v['width'])&(uv[:,1]>=0)&(uv[:,1]<v['height'])
                ids=np.flatnonzero(inside);near=np.zeros(len(xyz),bool);near[ids]=distance[uv[ids,1],uv[ids,0]]<=2.
                seen&=near
            result.append(torch.as_tensor(seen,device=device))
        return result
    visible=visibility();reference_visible=[v.clone() for v in visible]
    optimizer=torch.optim.Adam([raw],lr=.025);history=[];support_counts=[];observed_coverage=[]
    def errors():
        xyz=transform();values=[];support_counts.clear();observed_coverage.clear()
        for i,v in enumerate(views):
            pc=(xyz-tensor(v['camera_position_object']))@tensor(v['camera_rotation_ros_to_object']);k=tensor(v['intrinsics'])
            uv=pc[:,:2]/pc[:,2,None].clamp(min=.005)*k[:2]+k[2:]
            use=visible[i]&(pc[:,2]>.005)&torch.as_tensor(active[groups],device=device)
            support_counts.append(int(use.sum()) if len(targets[i])>=4 else 0)
            if use.any() and len(targets[i]):
                measured_distance=torch.cdist(targets[i][None],uv[use][None]).squeeze(0).min(dim=1).values
                observed_coverage.append(float((measured_distance<=2.).double().mean().detach()))
            else:observed_coverage.append(0.)
            # Keep initial projected evidence in the objective. A candidate
            # cannot improve its score by moving behind another part. Actual
            # visibility remains separately reported and checked at acceptance.
            if active_parts is not None:
                use=use|(reference_visible[i]&(pc[:,2]>.005)&torch.as_tensor(active[groups],device=device))
            if active_parts is not None and (use.sum()<12 or len(targets[i])<4):
                values.append(raw.sum()*0);continue
            if use.sum()<12:raise ValueError('Insufficient visible generated edges')
            uv=uv[use];grid=2*(uv+.5)/tensor([v['width'],v['height']])-1
            forward=torch.nn.functional.grid_sample(fields[i],grid[None,None],align_corners=False,padding_mode='border').flatten()
            # Reverse distance prevents shrinking onto a few easy target edges.
            reverse=torch.cdist(targets[i][None],uv[None]).squeeze(0).min(dim=1).values
            outside=torch.relu(-grid-1).sum(1)+torch.relu(grid-1).sum(1)
            values.append(torch.mean(torch.sqrt(forward**2+1)-1)+.5*torch.mean(torch.sqrt(reverse**2+1)-1)+10*outside.mean())
        return values
    initial=[float(v.detach()) for v in errors()];initial_support=list(support_counts);initial_coverage=list(observed_coverage)
    supported=np.asarray(initial_support)>=12
    training_views=np.asarray([v['id'] not in holdout_ids for v in views])
    insufficient=active_parts is not None and ((supported&training_views).sum()<2 or
        (bool(holdout_ids) and (supported&~training_views).sum()<1))
    if insufficient:iterations=0
    best=raw.detach().clone();best_loss=float('inf');candidates=[best.clone()]
    for step in range(iterations):
        if step and step%40==0:
            visible=visibility();candidates.append(raw.detach().clone())
        optimizer.zero_grad();values=errors();training=[v for v,view in zip(values,views) if view['id'] not in holdout_ids]
        if len(training)<2:raise ValueError('Need at least two training views')
        loss=torch.stack(training).mean()+.01*torch.mean(raw**2)+assembly_penalty()
        if float(loss.detach())<best_loss:best_loss=float(loss.detach());best=raw.detach().clone()
        loss.backward();optimizer.step()
        if step%40==0:history.append({'iteration':step,'loss':float(loss.detach())})
    feasible_checks=[]
    if active_parts is not None and not insufficient:
        # The optimizer's lowest loss may have lost visible constraints. Keep
        # the best *feasible* iterate instead of returning it for inevitable
        # post-hoc rejection. Feasibility uses generated visibility only;
        # held-out RGB errors never select an iterate.
        candidates.extend([best,raw.detach().clone()]);feasible_best=None;feasible_loss=float('inf')
        candidates.extend([best*fraction for fraction in (.125,.25,.5,.75)])
        for candidate in candidates:
            with torch.no_grad():raw.copy_(candidate)
            visible=visibility();values=errors()
            current=np.asarray(support_counts)
            enough=bool(np.all(current[supported]>=12) and np.all(
                np.asarray(observed_coverage)[supported&training_views]>=np.asarray(initial_coverage)[supported&training_views]-.02))
            train_loss=float((torch.stack([v for v,train in zip(values,training_views) if train]).mean()
                +.01*torch.mean(raw**2)+assembly_penalty()).detach())
            feasible_checks.append({'training_loss':train_loss,'visible_samples':current.tolist(),
                'training_edge_coverage':[c if t else None for c,t in zip(observed_coverage,training_views)],'feasible':enough})
            if enough and train_loss<feasible_loss:
                feasible_loss=train_loss;feasible_best=candidate.clone()
        best=candidates[0] if feasible_best is None else feasible_best
    with torch.no_grad():raw.copy_(best)
    visible=visibility();final=[float(v.detach()) for v in errors()];delta,scale=parameters()
    rotation=rotations().detach().cpu().numpy()
    return {'parts':{n:{'translation_m':delta[k].detach().cpu().tolist(),'scale_xyz':scale[k].detach().cpu().tolist(),'pivot_m':centers[k].tolist(),
        'rotation_matrix':rotation[k].tolist(),'axial_rotation_axis':rotation_axes[k]} for k,n in enumerate(names)},
        'baseline_edge_error_px':initial,'candidate_edge_error_px':final,'view_ids':[v['id'] for v in views],
        'heldout_view_ids':list(holdout_ids),'history':history,'GT_read':False,'sensor_depth_used':False,'API_calls':0,
        'active_parts':list(active_parts) if active_parts is not None else names,
        'edge_association':edge_association,
        'edge_sampling':sampling_report,
        'RGB_predicted_part_masks_used':part_masks is not None,
        'feasible_iterate_checks':feasible_checks,
        'observed_edge_coverage_before':initial_coverage,'observed_edge_coverage_after':list(observed_coverage),
        'support_gate':'At least 12 visible model edge samples and no >2 percentage point loss of fixed observed edge coverage within 2 px; generated edge count may fall when an oversized part is corrected',
        'status':'needs_additional_part_observations' if insufficient else 'candidate_requires_validation',
        'optimization_iterations':iterations,
        'frozen_parts':[n for n,enabled in zip(names,active) if not enabled],
        'visible_edge_samples_before':initial_support,'visible_edge_samples_after':list(support_counts),
        'assembly_constraints':{'symmetric_cross_sections':{n:axial[k] for k,n in enumerate(names) if axial[k] is not None},
            'coincident_face_mates':[(names[u],names[l],a,g) for u,l,a,g in mates],
            'coaxial_pairs':[(names[i],names[j],axes) for i,j,axes in coaxial],
            'final_penalty':float(assembly_penalty().detach()),'source':'Current generated geometry only; not CAD target constraints'},
        'scope':'Current mesh crease alignment to RGB, including interior boundaries; fixed topology, no new holes, no calibration fitting, actual Blender render and connections still require review.'}


def silhouette(vertices, faces, view):
    points=(vertices-np.asarray(view['camera_position_object']))@np.asarray(view['camera_rotation_ros_to_object'])
    if np.any(points[:,2]<=.005):raise ValueError('Mesh crosses a calibrated camera near plane')
    fx,fy,cx,cy=view['intrinsics']
    uv=points[:,:2]/points[:,2,None]*[fx,fy]+[cx,cy]
    # Fixed-point vertices keep rasterization subpixel precision, without
    # changing either the calibrated camera or observed segmentation.
    polygons=np.rint(uv[faces]*256).astype(np.int32)
    mask=np.zeros((view['height'],view['width']),np.uint8)
    for polygon in polygons:cv2.fillConvexPoly(mask,polygon,1,shift=8)
    return mask.astype(bool)


def fit(vertices,faces,views,masks,table_z_m,max_evaluations=600):
    vertices=np.asarray(vertices,float);faces=np.asarray(faces,int)
    if len(views)!=len(masks):raise ValueError('Each calibrated view requires its own mask')
    if not np.isfinite(vertices).all() or not np.isfinite(table_z_m):raise ValueError('Nonfinite geometry or table calibration')
    clean=[(v,np.asarray(m,bool)) for v,m in zip(views,masks) if v.get('phase')=='pregrasp']
    if len(clean)<2:raise ValueError('Need at least two clean pregrasp silhouettes')
    for v,m in clean:
        if m.shape!=(v['height'],v['width']) or m.sum()<30:raise ValueError('Invalid calibrated mask')
        if m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any():raise ValueError('Truncated clean silhouette')
    eyes=np.array([v['camera_position_object'] for v,_ in clean])
    if np.linalg.norm(eyes[:,None]-eyes[None,:],axis=2).max()<.025:raise ValueError('Need distinct calibrated camera positions')
    pivot=(vertices.min(0)+vertices.max(0))/2
    def transformed(x):return (vertices-pivot)*x[0]+pivot+x[1:]*.01
    def scores(x):
        points=transformed(x);values=[]
        for view,observed in clean:
            rendered=silhouette(points,faces,view)
            values.append(float((observed&rendered).sum()/max(1,(observed|rendered).sum())))
        return values
    calls=0
    def objective(x):
        nonlocal calls
        calls+=1
        support_gap=transformed(x)[:,2].min()-table_z_m
        return 1-float(np.mean(scores(x)))+.02*(support_gap/.002)**2
    identity=np.array([1.,0.,0.,0.]);baseline=scores(identity)
    candidates=[]
    # Starts are fixed in advance, never picked from GT scores.
    for scale in (1.,.9,1.1):
        start=identity.copy();start[0]=scale
        result=minimize(objective,start,method='Powell',bounds=[(.8,1.2),(-1.5,1.5),(-1.5,1.5),(-1.5,1.5)],
            options={'maxiter':12,'maxfev':max_evaluations,'xtol':1e-4,'ftol':1e-6})
        candidates.append(result)
    chosen=min(candidates,key=lambda r:r.fun);candidate=scores(chosen.x)
    support_gap=float(transformed(chosen.x)[:,2].min()-table_z_m)
    accepted=bool(np.mean(candidate)>np.mean(baseline)+.005 and min(np.array(candidate)-baseline)>=-.02 and support_gap>=-.002)
    x=chosen.x if accepted else identity
    matrix=np.eye(4);matrix[:3,:3]*=x[0];matrix[:3,3]=pivot*(1-x[0])+x[1:]*.01
    return matrix,{'accepted':accepted,'optimizer':'Powell; three fixed scale starts; fixed cameras',
        'max_evaluations_per_start':max_evaluations,'objective_evaluations':calls,
        'clean_view_ids':[v['id'] for v,_ in clean],'baseline_iou':baseline,'candidate_iou':candidate,
        'candidate_support_gap_m':support_gap,'candidate_scale':float(chosen.x[0]),
        'candidate_translation_about_pivot_m':(chosen.x[1:]*.01).tolist(),'pivot_m':pivot.tolist(),
        'applied_transform':matrix.tolist(),'gt_used_for_fitting':False,
        'scope':'Global uniform scale and translation only; no deformation, held-view pose correction, or unseen-surface recovery.'}
