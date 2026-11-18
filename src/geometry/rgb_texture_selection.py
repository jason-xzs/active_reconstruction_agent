"""Optional surface-coherent RGB selection, conditional on generated geometry.

Inspired by MVS-Texturing's outlier costs and adjacent-face labels. This small
NumPy implementation is not its mapMAP solver or intrinsic-material recovery.
"""
import numpy as np
from sensing.measurement_validity import is_initial_depth_anchor,depth_pose_rejected


def sample_repeat_image(image, uv):
    """Bilinear byte-image samples at Blender UV pixel centers, no gamma warp."""
    image=np.asarray(image);uv=np.asarray(uv,float)
    if image.ndim!=3 or image.shape[2]!=3 or uv.ndim!=2 or uv.shape[1]!=2 or not np.isfinite(uv).all():
        raise ValueError('Expected RGB image and finite UV coordinates')
    h,w=image.shape[:2];q=uv*[w,h]-.5;ij=np.floor(q).astype(np.int64);dx,dy=(q-ij).T;x,y=ij.T
    return (image[y%h,x%w]*(1-dx[:,None])*(1-dy[:,None])+
        image[y%h,(x+1)%w]*dx[:,None]*(1-dy[:,None])+
        image[(y+1)%h,x%w]*(1-dx[:,None])*dy[:,None]+
        image[(y+1)%h,(x+1)%w]*dx[:,None]*dy[:,None])


def texture_observation_allowed(record):
    """An explicitly rejected registration cannot supply measured appearance."""
    return not depth_pose_rejected(record)


def depth_coherent_records(records):
    """Explicit alternative to a hard pregrasp-photo priority in RGB-D runs.

    Select recorded RGB-D registration or a measured initial anchor, then retain ordinary confidence,
    projected resolution, depth, masks and visibility. This does not create an
    independent pose certificate or remove captured illumination differences.
    """
    supported=[(i,r) for i,r in enumerate(records) if r.get('sensor_mode')=='rgbd'
        and (r.get('registration_valid') is True or is_initial_depth_anchor(r))
        and r.get('depth_npy') and r.get('target_visible') is not False]
    if not supported:
        raise ValueError('Depth-coherent sources require explicitly registered RGB-D records')
    return [dict(r,clean_geometry_reference=False,
        original_source_record_index=i,
        original_clean_geometry_reference=r.get('clean_geometry_reference',r.get('phase')=='pregrasp'),
        texture_source_policy='registered_RGBD_soft_confidence_without_hard_pregrasp_priority') for i,r in supported]


def texture_source_indices(count,source_index,surface_labels=None,texel_sources=None,*,has_depth=False):
    """Cull only sources whose final label weight would be identically zero.

    Depth-backed unassigned texels remain eligible for every source. Explicit
    texel overrides have the same precedence as in the original weight gate.
    This changes computation volume, never visibility or source selection.
    """
    if surface_labels is None:return np.arange(count)
    labels=np.asarray(surface_labels)
    if labels.shape!=(count,):raise ValueError('Invalid surface-source labels')
    possible=labels==source_index
    if has_depth:possible|=labels<0
    if texel_sources is not None:
        override=np.asarray(texel_sources)
        if override.shape!=(count,):raise ValueError('Invalid texel-source overrides')
        possible=np.where(override>=0,override==source_index,possible)
    return np.flatnonzero(possible)


def measured_reference_correspondence(points,reference,maximum_displacement_m=.002):
    """Bind appearance to a nearby measured surface on a reference-image ray.

    The returned points are color-sampling correspondences only. Geometry is
    never edited. Invalid/occluded depth cannot create a correspondence.
    """
    points=np.asarray(points,float);_,depth,mask,k,t_c,r_c,t_o,r_o,*_=reference
    if depth is None or not 0<maximum_displacement_m<=.002:raise ValueError('Need bounded independent reference depth')
    pc=(points@r_o.T+t_o-t_c)@r_c;uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:]
    valid=measured_texture_support(depth,mask,uv,pc[:,2],tolerance_m=maximum_displacement_m);ids=np.flatnonzero(valid)
    result=points.copy()
    if len(ids):
        xy=np.floor(uv[ids]).astype(int);dx,dy=(uv[ids]-xy).T;x,y=xy.T
        z=depth[y,x]*(1-dx)*(1-dy)+depth[y,x+1]*dx*(1-dy)+depth[y+1,x]*(1-dx)*dy+depth[y+1,x+1]*dx*dy
        candidate=pc[ids]*(z/pc[ids,2])[:,None];candidate=(candidate@r_c.T+t_c-t_o)@r_o
        near=np.linalg.norm(candidate-points[ids],axis=1)<=maximum_displacement_m;valid[ids[~near]]=False;result[ids[near]]=candidate[near]
    return result,valid


def anchor_texel_sources(points,normals,data,visibility,anchors,robot_visibility=None,reference_correspondences=None):
    """Rescue individually measured texels across partially supported faces.

    Optional explicit source patches retain depth, eroded masks, first-hit and
    robot vetoes. An invalid source never suppresses the ordinary face source.
    Each source must have depth here; RGB-only anchors still use face labels.
    """
    points=np.asarray(points,float);normals=np.asarray(normals,float)
    if points.shape!=normals.shape or points.ndim!=2 or points.shape[1]!=3:raise ValueError('Invalid texture surface samples')
    selected=np.full(len(points),-1,np.int32);best_resolution=np.zeros(len(points));reports=[]
    for anchor in anchors:
        if not anchor.get('texel_priority'):continue
        view=int(anchor['source_index']);box=np.asarray(anchor['box_xyxy'],float)
        if not 0<=view<len(data) or box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[2:]<=box[:2]):raise ValueError('Invalid acquired-image texel patch')
        _,depth,mask,k,t_c,r_c,t_o,r_o,*_=data[view]
        if min(box)<0 or box[2]>mask.shape[1] or box[3]>mask.shape[0]:raise ValueError('Texel patch outside source image')
        if depth is None:raise ValueError('Texel patches require independent measured depth')
        minimum_facing=float(anchor.get('minimum_facing',.6))
        if not .15<=minimum_facing<=1:raise ValueError('Texel patch facing must retain the ordinary texture-quality floor')
        policy=anchor.get('selection_policy','ordered_priority')
        if policy not in ('ordered_priority','projected_resolution'):raise ValueError('Unknown measured patch selection policy')
        count=0;eye=(t_c-t_o)@r_o
        for start in range(0,len(points),65536):
            stop=min(start+65536,len(points));p=points[start:stop];sample_points=p
            mapping=(reference_correspondences or {}).get(view)
            if mapping is not None:sample_points=mapping[0][start:stop]
            pc=(sample_points@r_o.T+t_o-t_c)@r_c
            uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:];toward=eye-p;toward/=np.maximum(np.linalg.norm(toward,axis=1,keepdims=True),1e-12)
            valid=(pc[:,2]>.01)&(uv[:,0]>=box[0])&(uv[:,0]<=box[2])&(uv[:,1]>=box[1])&(uv[:,1]<=box[3])
            valid&=(normals[start:stop]*toward).sum(axis=1)>=minimum_facing
            if mapping is not None:valid&=mapping[1][start:stop]
            ids=np.flatnonzero(valid)
            if not len(ids):continue
            ids=ids[measured_texture_support(depth,mask,uv[ids],pc[ids,2])]
            ids=ids[visibility.visible(eye,p[ids])]
            if robot_visibility is not None and robot_visibility[view] is not None:
                ids=ids[robot_visibility[view].unoccluded(t_c,p[ids]@r_o.T+t_o)]
            if policy=='projected_resolution':
                # Prefer a well-resolved frontal measurement without allowing
                # source order to choose the final colour. Every veto above
                # applies before this score; no hidden source is resurrected.
                facing=(normals[start:stop]*toward).sum(axis=1)
                resolution=k[0]*k[1]/np.maximum(pc[:,2]**2,1e-12)*np.maximum(facing,0)**4
                ids=ids[resolution[ids]>best_resolution[start+ids]]
                best_resolution[start+ids]=resolution[ids]
            selected[start+ids]=view;count+=len(ids)
        reports.append(dict(source_index=view,depth_verified_texels=count,minimum_facing=minimum_facing,selection_policy=policy,visibility_depth_and_robot_veto_preserved=True))
    return selected,reports


def anchor_face_labels(labels,scores,triangles,data,anchors):
    """Explicit acquired-image source patches; never revive invalid visibility."""
    labels=np.array(labels,copy=True);triangles=np.asarray(triangles,float);centres=triangles.mean(axis=1)
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]);normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    reports=[]
    for anchor in anchors:
        view=int(anchor['source_index']);box=np.asarray(anchor['box_xyxy'],float)
        if not 0<=view<len(data) or box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[2:]<=box[:2]):raise ValueError('Invalid acquired-image anchor')
        rgb,_,mask,k,t_c,r_c,t_o,r_o,*_=data[view]
        if min(box)<0 or box[2]>mask.shape[1] or box[3]>mask.shape[0]:raise ValueError('Anchor outside source image')
        pc=(centres@r_o.T+t_o-t_c)@r_c;uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:]
        eye=(t_c-t_o)@r_o;direction=eye-centres;direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-12)
        eligible=(scores[view]>0)&(pc[:,2]>.01)&(uv[:,0]>=box[0])&(uv[:,0]<=box[2])&(uv[:,1]>=box[1])&(uv[:,1]<=box[3])
        eligible&=(normals*direction).sum(axis=1)>=.6
        changed=eligible&(labels!=view);labels[eligible]=view
        reports.append(dict(source_index=view,box_xyxy=box.tolist(),supported_faces=int(eligible.sum()),changed_faces=int(changed.sum()),
            visibility_depth_and_robot_veto_preserved=True))
    return labels,reports


def independent_pose_validation(record):
    """Read the declared modality's certificate, without upgrading a hand prior."""
    if is_initial_depth_anchor(record):
        return {'status':'initial_measured_frame_anchor','independent_holdout_pass':False,'modality':'RGB-D'}
    if record.get('registration_valid') is False:
        return {'status':'registration_rejected','independent_holdout_pass':False}
    depth=record.get('RGBD_pose_validation',{})
    if (record.get('sensor_mode')=='rgbd' and record.get('registration_valid') is True
            and depth.get('accepted') is True and depth.get('sensor_depth_used') is True
            and depth.get('GT_used') is False and depth.get('independent_holdout_pass') is True):
        return dict(depth,modality='RGB-D')
    if record.get('sensor_mode')=='rgbd':
        return dict(status=depth.get('status','RGBD_certificate_missing_or_not_independently_passed'),
            independent_holdout_pass=False,modality='RGB-D')
    return dict(record.get('RGB_pose_validation',{'status':'certificate_not_embedded','independent_holdout_pass':False}),modality='RGB')


def measured_texture_support(depth,mask,uv,camera_z,tolerance_m=.002):
    """Require the entire interpolation footprint to lie on this measured surface.

    A coarse triangle may straddle a gripper or silhouette. Such a face cannot
    get one coherent label, but its individually depth-verified texels remain
    usable; they need not inherit the old model's guessed material.
    """
    uv=np.asarray(uv,float);camera_z=np.asarray(camera_z,float);h,w=mask.shape
    xy=np.floor(uv).astype(int);x,y=xy.T
    valid=(x>=0)&(x<w-1)&(y>=0)&(y<h-1)&(camera_z>.01)
    ids=np.flatnonzero(valid);xx=x[ids];yy=y[ids]
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        measured=depth[yy+dy,xx+dx]
        valid[ids]&=mask[yy+dy,xx+dx]&np.isfinite(measured)&(abs(measured-camera_z[ids])<tolerance_m)
    return valid


def face_neighbors(triangles):
    xyz=np.asarray(triangles,float)
    _,inverse=np.unique(xyz.reshape(-1,3),axis=0,return_inverse=True)
    faces=inverse.reshape(-1,3);edges=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
    _,ids,counts=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
    order=np.argsort(ids,kind='stable');starts=np.r_[0,np.cumsum(counts)[:-1]];first=starts[counts==2]
    owners=np.tile(np.arange(len(faces)),3);pairs=np.sort(np.c_[owners[order[first]],owners[order[first+1]]],axis=1)
    pairs=np.unique(pairs[pairs[:,0]!=pairs[:,1]],axis=0)
    neighbors=np.full((len(faces),3),-1,int);degree=np.zeros(len(faces),int)
    for a,b in pairs:
        if degree[a]>=3 or degree[b]>=3:raise ValueError('Expected triangle edge adjacency')
        neighbors[a,degree[a]]=b;neighbors[b,degree[b]]=a;degree[a]+=1;degree[b]+=1
    return neighbors,pairs


def coherent_labels(scores,colours,neighbors,pairs,clean,penalty=.2,iterations=6,label_optimizer=None):
    """Choose visible sources with outlier rejection and monotone Potts ICM."""
    scores=np.asarray(scores,float).copy();colours=np.asarray(colours,float);neighbors=np.asarray(neighbors,int);pairs=np.asarray(pairs,int)
    if scores.ndim!=2 or colours.shape!=(*scores.shape,3) or neighbors.shape!=(scores.shape[1],3):raise ValueError('Invalid face/source evidence')
    if not np.isfinite(scores).all() or not np.isfinite(colours).all() or (scores<0).any() or (colours<0).any() or (colours>1).any():raise ValueError('Unbounded source evidence')
    clean=np.asarray(clean,bool)
    if clean.shape!=(len(scores),) or not 0<=penalty<=1 or not 1<=iterations<=12:raise ValueError('Invalid selection controls')
    count=(scores>0).sum(axis=0);eligible=count>=3
    # A median is only used when a strict majority agrees. No brightest-view
    # heuristic, no invented colours and no vote when only one/two views exist.
    ids=np.flatnonzero(eligible);outliers=0;consensus_faces=0
    if len(ids):
        observed=np.where((scores[:,ids]>0)[...,None],colours[:,ids],np.nan)
        median=np.nanmedian(observed,axis=0)
        agrees=(np.linalg.norm(colours[:,ids]-median,axis=2)<.12)&(scores[:,ids]>0)
        supported=agrees.sum(axis=0)>count[ids]/2
        bad=(scores[:,ids]>0)&~agrees&supported[None,:]&~clean[:,None]
        scores[:,ids]=np.where(bad,0,scores[:,ids]);outliers=int(bad.sum());consensus_faces=int(supported.sum())
    # A validated unobstructed source remains preferred when present; graph
    # smoothing cannot propagate an invisible label or override that contract.
    protected=(scores[clean]>0).any(axis=0) if clean.any() else np.zeros(scores.shape[1],bool)
    scores[~clean]=np.where(protected[None,:],0,scores[~clean])
    valid=scores>0;unary=1-scores/np.maximum(scores.max(axis=0),1e-12)
    unary[~valid]=np.inf;labels=np.argmin(unary,axis=0);labels[~valid.any(axis=0)]=-1;initial=labels.copy()
    # Degree <= 3 admits four deterministic independent sets; updates within
    # a set do not interact, unlike unconstrained synchronous label changes.
    color=np.full(len(labels),-1,int)
    for i,adj in enumerate(neighbors):
        prior=adj[(adj>=0)&(adj<i)];used=set(color[prior]);color[i]=next(c for c in range(4) if c not in used)
    active=labels>=0;edges=pairs[active[pairs].all(axis=1)]
    def energy():return float(unary[labels[active],np.flatnonzero(active)].sum()+penalty*(labels[edges[:,0]]!=labels[edges[:,1]]).sum())
    energies=[energy()]
    for _ in range(iterations):
        changed=0
        for group in range(4):
            ids=np.flatnonzero(active&(color==group));adj=neighbors[ids];seen=(adj>=0)&(labels[np.maximum(adj,0)]>=0)
            adjacent=labels[np.maximum(adj,0)];cost=unary[:,ids].copy()
            for label in range(len(scores)):cost[label]+=penalty*((adjacent!=label)&seen).sum(axis=1)
            proposed=np.argmin(cost,axis=0);current=labels[ids]
            improve=cost[proposed,np.arange(len(ids))]<cost[current,np.arange(len(ids))]-1e-10
            labels[ids[improve]]=proposed[improve];changed+=int(improve.sum())
        energies.append(energy())
        if energies[-1]>energies[-2]+1e-6:raise ValueError('Surface selection energy increased')
        if not changed:break
    global_report=None
    if label_optimizer is not None:
        proposed,global_report=label_optimizer(unary,pairs,labels,penalty)
        proposed=np.asarray(proposed,int)
        if (proposed.shape!=labels.shape or not np.array_equal(proposed<0,labels<0)
                or (proposed < -1).any() or (proposed>=len(scores)).any() or not valid[proposed[active],np.flatnonzero(active)].all()):
            raise ValueError('Global source optimizer violated measured visibility')
        old=labels.copy();labels=proposed
        if energy()>energies[-1]+1e-6:
            labels=old;raise ValueError('Global source optimizer increased the original energy')
        energies.append(energy())
    assert np.all(valid[labels[active],np.flatnonzero(active)])
    return labels,{'photometric_outlier_candidates':outliers,'majority_supported_faces':consensus_faces,
        'faces_with_fewer_than_three_sources':int((count<3).sum()),'protected_clean_faces':int(protected.sum()),
        'changed_labels':int((labels!=initial).sum()),'unassigned_faces':int((labels<0).sum()),
        'label_boundaries_before':int((initial[edges[:,0]]!=initial[edges[:,1]]).sum()),
        'label_boundaries_after':int((labels[edges[:,0]]!=labels[edges[:,1]]).sum()),
        'energy':energies,'global_optimizer':global_report,'GT_read':False,'scope':'Generated-surface face labels and conditional colour consensus; not pose validation, true coverage, seam colour leveling or albedo.'}


def select_surface_views(triangles,data,visibility,robot_visibility=None,return_evidence=False,depth_tolerance_m=.002,
                         colour_transform=None,photometric_anchors=None,source_anchors=None,label_optimizer=None):
    """Collect four visible in-mask samples per face before discrete selection."""
    if not 0<depth_tolerance_m<=.008:raise ValueError('Invalid measured-depth tolerance')
    triangles=np.asarray(triangles,float);count=len(triangles)
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]);normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    centres=triangles.mean(axis=1);scores=np.zeros((len(data),count));colours=np.zeros((len(data),count,3));tested=0
    depth_rejected=0
    for view,(rgb,depth,mask,k,t_c,r_c,t_o,r_o,confidence,clean) in enumerate(data):
        if depth is not None and np.shape(depth)!=mask.shape:raise ValueError('Unaligned measured depth')
        eye=(t_c-t_o)@r_o;h,w=mask.shape
        for start in range(0,count,32768):
            stop=min(start+32768,count);ids=np.arange(start,stop)
            points=np.concatenate([centres[ids,None,:],.8*triangles[ids]+.2*centres[ids,None,:]],axis=1)
            pc=((points@r_o.T+t_o)-t_c)@r_c;uv=pc[...,:2]/np.maximum(pc[...,2,None],1e-9)*k[:2]+k[2:]
            xy=np.floor(uv).astype(int);x,y=xy[...,0],xy[...,1]
            valid=((pc[...,2]>.01)&(x>=0)&(x<w-1)&(y>=0)&(y<h-1)).all(axis=1)
            toward=eye-centres[ids];toward/=np.maximum(np.linalg.norm(toward,axis=1,keepdims=True),1e-12)
            facing=(normals[ids]*toward).sum(axis=1);valid&=facing>.15
            local=np.flatnonzero(valid)
            if not len(local):continue
            xx,yy=x[local],y[local];inside=(mask[yy,xx]&mask[yy+1,xx]&mask[yy,xx+1]&mask[yy+1,xx+1]).all(axis=1);local=local[inside]
            if not len(local):continue
            if depth is not None:
                # All bilinear footprint depths must agree with the proposed
                # surface. Foreground occluders, background and invalid depth
                # cannot supply colour just because the current mesh says visible.
                xx,yy=x[local],y[local]
                measured=np.stack([depth[yy,xx],depth[yy+1,xx],depth[yy,xx+1],depth[yy+1,xx+1]],axis=-1)
                supported=(np.isfinite(measured)&(measured>.03)&(np.abs(measured-pc[local,:,2,None])<depth_tolerance_m)).all(axis=(1,2))
                depth_rejected+=int((~supported).sum());local=local[supported]
                if not len(local):continue
            visible=visibility.visible(eye,points[local].reshape(-1,3)).reshape(-1,4).all(axis=1);tested+=4*len(local);local=local[visible]
            if robot_visibility is not None and robot_visibility[view] is not None and len(local):
                world=points[local].reshape(-1,3)@r_o.T+t_o
                visible=robot_visibility[view].unoccluded(t_c,world).reshape(-1,4).all(axis=1);local=local[visible]
            if not len(local):continue
            xx,yy=x[local],y[local];fraction=uv[local]-xy[local];dx,dy=fraction[...,0,None],fraction[...,1,None]
            sampled=rgb[yy,xx]*(1-dx)*(1-dy)+rgb[yy,xx+1]*dx*(1-dy)+rgb[yy+1,xx]*(1-dx)*dy+rgb[yy+1,xx+1]*dx*dy
            if colour_transform is not None:
                # Source selection and the final atlas must compare the SAME
                # radiometric domain. Raw shadow colours cannot reject a view
                # whose validated illumination correction is applied later.
                shape=sampled.shape
                sampled=colour_transform(view,points[local].reshape(-1,3),
                    np.repeat(normals[ids[local]],4,axis=0),sampled.reshape(-1,3)).reshape(shape)
            colours[view,ids[local]]=sampled.mean(axis=1)
            scores[view,ids[local]]=facing[local]**2*(k[0]/np.maximum(pc[local,0,2],.03)/2000.)**2*float(confidence)
    anchors=[d[-1] for d in data] if photometric_anchors is None else photometric_anchors
    neighbors,pairs=face_neighbors(triangles);labels,report=coherent_labels(scores,colours,neighbors,pairs,anchors,label_optimizer=label_optimizer)
    if source_anchors:
        labels,applied=anchor_face_labels(labels,scores,triangles,data,source_anchors)
        report['explicit_image_source_anchors']=applied
        report['anchor_scope']='Acquired-image source anchors after automatic label optimization; their caller records selection provenance. No changed geometry or relaxed evidence veto. Energy history describes pre-anchor labels.'
    report.update(visibility_samples_tested=tested,face_samples=4,projected_resolution_used=True,
        measured_depth_views=sum(d[1] is not None for d in data),depth_rejected_face_sources=depth_rejected,depth_tolerance_m=depth_tolerance_m,
        selection_colour_domain='corrected' if colour_transform is not None else 'input_RGB',
        anchor_basis='explicit_photometric' if photometric_anchors is not None else 'legacy_clean_geometry')
    if return_evidence:return labels,report,{'colours':colours,'neighbors':neighbors}
    return labels,report


def extend_surface_colours(labels,colours,neighbors,eligible,max_iterations=1200,tolerance=1e-6):
    """Dirichlet colour extension into explicitly inferred, unassigned faces.

    Observed faces are fixed anchors. Unsupported disconnected components keep
    their old material. This is a material prior, not new observed coverage,
    intrinsic albedo, pose correction, or texture recovery.
    """
    from collections import deque
    labels=np.asarray(labels,int);colours=np.asarray(colours,float);neighbors=np.asarray(neighbors,int);eligible=np.asarray(eligible,bool)
    n=len(labels)
    if colours.ndim!=3 or colours.shape[1:]!=(n,3) or neighbors.shape!=(n,3) or eligible.shape!=(n,):raise ValueError('Invalid material extension arrays')
    if not np.isfinite(colours).all() or (colours<0).any() or (colours>1).any() or (labels<-1).any() or (labels>=len(colours)).any():raise ValueError('Invalid material colour/source')
    if (neighbors<-1).any() or (neighbors>=n).any():raise ValueError('Invalid surface adjacency')
    observed=labels>=0;unknown=eligible&~observed;active=np.zeros(n,bool)
    boundary=unknown&((neighbors>=0)&observed[np.maximum(neighbors,0)]).any(axis=1)
    queue=deque(np.flatnonzero(boundary).tolist());active[boundary]=True
    while queue:
        for j in neighbors[queue.popleft()]:
            if j>=0 and unknown[j] and not active[j]:active[j]=True;queue.append(int(j))
    result=np.zeros((n,3));ids=np.flatnonzero(observed);result[ids]=colours[labels[ids],ids]
    ids=np.flatnonzero(active);report={'inferred_faces':len(ids),'disconnected_unassigned_faces':int((unknown&~active).sum()),
        'observed_faces_changed':0,'GT_read':False,'scope':'Inferred smooth material from fixed observed colour anchors; no new evidence or albedo claim.'}
    if not len(ids):return result,active,dict(report,iterations=0,relative_residual=0.)
    lookup=np.full(n,-1,int);lookup[ids]=np.arange(len(ids));adj=neighbors[ids];valid=adj>=0;safe=np.maximum(adj,0)
    pinned=valid&observed[safe];inner=valid&active[safe];degree=(pinned|inner).sum(axis=1).astype(float)
    mapped=np.maximum(lookup[safe],0);rhs=(result[safe]*pinned[...,None]).sum(axis=1)
    def multiply(x):return degree[:,None]*x-(x[mapped]*inner[...,None]).sum(axis=1)
    # Jacobi-preconditioned conjugate gradients, independently per RGB channel.
    x=np.broadcast_to(result[safe[pinned]].mean(axis=0),(len(ids),3)).copy()
    residual=rhs-multiply(x);scale=np.maximum(np.linalg.norm(rhs,axis=0),1e-12)
    z=residual/degree[:,None];direction=z.copy();rz=(residual*z).sum(axis=0);iterations=0
    for iterations in range(max_iterations):
        if np.max(np.linalg.norm(residual,axis=0)/scale)<=tolerance:break
        ad=multiply(direction);denominator=(direction*ad).sum(axis=0)
        alpha=np.divide(rz,denominator,out=np.zeros(3),where=np.abs(denominator)>1e-30)
        x+=direction*alpha;residual-=ad*alpha;z=residual/degree[:,None];new=(residual*z).sum(axis=0)
        beta=np.divide(new,rz,out=np.zeros(3),where=np.abs(rz)>1e-30);direction=z+direction*beta;rz=new
    relative=float(np.max(np.linalg.norm(rhs-multiply(x),axis=0)/scale))
    if relative>tolerance*2 or not np.isfinite(x).all():raise ValueError('Inferred material solve did not converge')
    result[ids]=np.clip(x,0,1)
    return result,active,dict(report,iterations=iterations+1,relative_residual=relative)


def sample_visible_colours(view, points, normals, data, visibility, robot_visibility=None, colour_transform=None):
    """Sample identical 3D points in a source, retaining all capture vetoes."""
    rgb,depth,mask,k,t_c,r_c,t_o,r_o,_,_=data[view]
    points=np.asarray(points,float);normals=np.asarray(normals,float)
    pc=(points@r_o.T+t_o-t_c)@r_c
    uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:]
    xy=np.floor(uv).astype(int);x,y=xy.T;h,w=mask.shape
    valid=(pc[:,2]>.01)&(x>=0)&(x<w-1)&(y>=0)&(y<h-1)
    eye=(t_c-t_o)@r_o;toward=eye-points;toward/=np.maximum(np.linalg.norm(toward,axis=1,keepdims=True),1e-12)
    valid&=(normals*toward).sum(1)>.15
    ids=np.flatnonzero(valid)
    if depth is not None:valid[ids]&=measured_texture_support(depth,mask,uv[ids],pc[ids,2])
    else:
        xx,yy=x[ids],y[ids]
        valid[ids]&=mask[yy,xx]&mask[yy+1,xx]&mask[yy,xx+1]&mask[yy+1,xx+1]
    ids=np.flatnonzero(valid)
    if len(ids):valid[ids]&=visibility.visible(eye,points[ids])
    ids=np.flatnonzero(valid)
    if robot_visibility is not None and robot_visibility[view] is not None and len(ids):
        valid[ids]&=robot_visibility[view].unoccluded(t_c,points[ids]@r_o.T+t_o)
    ids=np.flatnonzero(valid);out=np.zeros((len(points),3))
    xx,yy=x[ids],y[ids];dx,dy=(uv[ids]-xy[ids]).T
    out[ids]=(rgb[yy,xx]*(1-dx[:,None])*(1-dy[:,None])+rgb[yy,xx+1]*dx[:,None]*(1-dy[:,None])+
              rgb[yy+1,xx]*(1-dx[:,None])*dy[:,None]+rgb[yy+1,xx+1]*dx[:,None]*dy[:,None])
    if colour_transform is not None and len(ids):out[ids]=colour_transform(view,points[ids],normals[ids],out[ids])
    return out,valid


def solve_seam_offsets(corners, seam_nodes, differences, smoothness=.1, damping=.01, max_iterations=1200):
    """Per (vertex, source) offsets: seam agreement + within-source smoothness.

    Adaptation of Moehrle et al., Let There Be Color!, ECCV 2014, global seam
    leveling; see docs/third_party.md. Zero-mean gauge and a small zero prior
    keep disconnected regions with no seam evidence unchanged. Offsets only,
    so the photographed high-frequency signal is not blurred.
    """
    corners=np.asarray(corners,int);pairs=np.asarray(seam_nodes,int).reshape(-1,2)
    differences=np.asarray(differences,float).reshape(-1,3)
    if corners.ndim!=2 or corners.shape[1]!=3 or len(pairs)!=len(differences):raise ValueError('Invalid seam system')
    if not len(corners):return np.zeros((0,3)),{'iterations':0,'relative_residual':0.}
    count=int(corners.max()+1)
    regular=np.sort(np.concatenate([corners[:,[0,1]],corners[:,[1,2]],corners[:,[2,0]]]),axis=1)
    regular=np.unique(regular,axis=0);regular=regular[(regular>=0).all(1)&(regular[:,0]!=regular[:,1])]
    if not len(pairs):return np.zeros((count,3)),{'iterations':0,'relative_residual':0.}
    if (pairs<0).any() or (pairs>=count).any() or not np.isfinite(differences).all():raise ValueError('Invalid seam evidence')
    edges=np.concatenate([pairs,regular]);weights=np.r_[np.ones(len(pairs)),np.full(len(regular),smoothness**2)]
    a,b=edges.T
    diagonal=np.bincount(a,weights,minlength=count)+np.bincount(b,weights,minlength=count)+damping**2
    rhs=np.stack([np.bincount(pairs[:,0],differences[:,c],minlength=count)-np.bincount(pairs[:,1],differences[:,c],minlength=count) for c in range(3)],axis=1)
    def multiply(x):
        d=(x[a]-x[b])*weights[:,None]
        return np.stack([np.bincount(a,d[:,c],minlength=count)-np.bincount(b,d[:,c],minlength=count) for c in range(3)],axis=1)+damping**2*x
    x=np.zeros_like(rhs);residual=rhs.copy();z=residual/diagonal[:,None];direction=z.copy();rz=(residual*z).sum(0)
    scale=np.maximum(np.linalg.norm(rhs,axis=0),1e-12)
    for iteration in range(max_iterations):
        if np.max(np.linalg.norm(residual,axis=0)/scale)<1e-5:break
        ad=multiply(direction);den=(direction*ad).sum(0)
        alpha=np.divide(rz,den,out=np.zeros(3),where=np.abs(den)>1e-30)
        x+=direction*alpha;residual-=ad*alpha;z=residual/diagonal[:,None];new=(residual*z).sum(0)
        beta=np.divide(new,rz,out=np.zeros(3),where=np.abs(rz)>1e-30);direction=z+direction*beta;rz=new
    relative=float(np.max(np.linalg.norm(rhs-multiply(x),axis=0)/scale))
    if relative>2e-5 or not np.isfinite(x).all():raise ValueError(f'Seam leveling did not converge: residual={relative:.6g}')
    return x,{'iterations':iteration+1,'relative_residual':relative,'variables':count,'regularization_edges':len(regular)}


def level_surface_seams(triangles,labels,data,visibility,robot_visibility=None,colour_transform=None,max_offset=.15):
    """Compare the SAME shared edge under both cameras, never adjacent colors.

    No fill across missing geometry or unseen texels. Sharp object markings are
    retained because only cross-camera disagreement at identical points enters
    the solve. Independent edge positions validate interpolation after fitting.
    """
    triangles=np.asarray(triangles,float);labels=np.asarray(labels,int)
    vertices,inverse=np.unique(triangles.reshape(-1,3),axis=0,return_inverse=True);faces=inverse.reshape(-1,3)
    valid=labels>=0
    keys=np.c_[faces[valid].ravel(),np.repeat(labels[valid],3)]
    nodes,node_ids=np.unique(keys,axis=0,return_inverse=True)
    corners=np.full_like(faces,-1);corners[valid]=node_ids.reshape(-1,3)
    edges=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
    unique,edge_ids,counts=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
    order=np.argsort(edge_ids,kind='stable');starts=np.r_[0,np.cumsum(counts)[:-1]];chosen=np.flatnonzero(counts==2)
    owners=np.tile(np.arange(len(faces)),3);pairs=np.c_[owners[order[starts[chosen]]],owners[order[starts[chosen]+1]]]
    okay=valid[pairs].all(1)&(labels[pairs[:,0]]!=labels[pairs[:,1]])
    pairs=pairs[okay];shared=unique[chosen[okay]]
    report={'method':'MVS-Texturing-style global seam leveling','source':'https://github.com/nmoehrle/mvs-texturing',
            'candidate_seams':len(pairs),'GT_read':False,'changes_geometry':False,'scope':'Cross-camera additive appearance offsets, not recovered albedo or missing texture.'}
    result=np.zeros((len(faces),3,3))
    if not len(pairs):return result,dict(report,accepted=False,reason='No visible source boundaries')
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]);normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    normal=normals[pairs].mean(1);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
    fractions=np.array([.1,.5,.9,.3,.7])
    xyz=vertices[shared[:,0],None]*(1-fractions)[None,:,None]+vertices[shared[:,1],None]*fractions[None,:,None]
    colours=np.zeros((len(pairs),2,len(fractions),3));supported=np.zeros((len(pairs),2,len(fractions)),bool)
    for view in np.unique(labels[pairs]):
        for side in range(2):
            ids=np.flatnonzero(labels[pairs[:,side]]==view)
            if not len(ids):continue
            c,v=sample_visible_colours(view,xyz[ids].reshape(-1,3),np.repeat(normal[ids],len(fractions),axis=0),data,visibility,robot_visibility,colour_transform)
            colours[ids,side]=c.reshape(-1,len(fractions),3);supported[ids,side]=v.reshape(-1,len(fractions))
    usable=supported.all(axis=(1,2))
    report['supported_seams']=int(usable.sum())
    if not usable.any():return result,dict(report,accepted=False,reason='No independently visible seam samples')
    pairs=pairs[usable];shared=shared[usable];colours=colours[usable]
    # Weighted samples along each edge yield one difference for each endpoint.
    delta=colours[:,1,:3]-colours[:,0,:3]
    weights=np.c_[1-fractions[:3],fractions[:3]];weights/=weights.sum(0)
    rhs=np.einsum('esc,sv->evc',delta,weights).reshape(-1,3)
    lookup={tuple(k):i for i,k in enumerate(nodes)}
    seam_nodes=np.array([[[lookup[(v,labels[f])] for f in pair] for v in edge] for pair,edge in zip(pairs,shared)]).reshape(-1,2)
    offsets,solver=solve_seam_offsets(corners[valid],seam_nodes,rhs)
    # One scalar bound preserves the solved relative field; no channel-wise
    # clipping of offsets that would introduce a fresh hue seam.
    peak=float(np.abs(offsets).max());scale=min(1.,max_offset/max(peak,1e-12));offsets*=scale
    report.update(solver,maximum_unbounded_offset=peak,offset_scale=scale,max_allowed_offset=max_offset)
    vertex_delta=(offsets[seam_nodes[:,0]]-offsets[seam_nodes[:,1]]).reshape(-1,2,3)
    correction=vertex_delta[:,0,None]*(1-fractions)[None,:,None]+vertex_delta[:,1,None]*fractions[None,:,None]
    error=colours[:,0]-colours[:,1];after=error+correction
    for key,ids in (('fit',[0,1,2]),('held_edge_positions',[3,4])):
        report[key]={'before_MAE':float(np.abs(error[:,ids]).mean()),'after_MAE':float(np.abs(after[:,ids]).mean()),
                     'before_p90':float(np.quantile(np.abs(error[:,ids]),.9)),'after_p90':float(np.quantile(np.abs(after[:,ids]),.9))}
    hold=report['held_edge_positions'];accepted=hold['after_MAE']<hold['before_MAE']*.95 and hold['after_p90']<=hold['before_p90']
    report['accepted']=bool(accepted)
    if accepted:result[valid]=offsets[corners[valid]]
    return result,report


def rasterize_uv_triangle(uv, width, height):
    """Return texel centers and barycentric weights, including float32 UV edges.

    Blender stores UV coordinates as float32. An intended pixel center can
    therefore land slightly outside its triangle after scaling to atlas pixels.
    Bound that error in pixel units; a fixed 1e-8 barycentric tolerance loses
    nearly 40% of samples in the dense eight-pixel triangle atlases.
    """
    uv=np.asarray(uv,dtype=float)*[width,height]
    empty=(np.empty((0,2),dtype=int),np.empty((0,3),dtype=float))
    if uv.shape!=(3,2) or not np.isfinite(uv).all() or min(width,height)<1:
        raise ValueError('Expected three finite UV coordinates and a positive atlas size')
    e0=uv[1]-uv[0];e1=uv[2]-uv[0];det=e0[0]*e1[1]-e0[1]*e1[0]
    if abs(det)<1e-12:return empty
    lo=np.maximum(np.floor(uv.min(0)).astype(int),[0,0])
    hi=np.minimum(np.ceil(uv.max(0)).astype(int),[width-1,height-1])
    if (hi<lo).any():return empty
    yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
    qx=xx+.5-uv[0,0];qy=yy+.5-uv[0,1]
    u=(qx*e1[1]-qy*e1[0])/det;v=(e0[0]*qy-e0[1]*qx)/det
    pixel_error=2*np.finfo(np.float32).eps*max(width,height)
    tolerance=pixel_error*np.array([np.linalg.norm(e1-e0),np.linalg.norm(e1),np.linalg.norm(e0)])/abs(det)
    bary=np.stack((1-u-v,u,v),axis=-1)
    inside=(bary>=-tolerance).all(axis=-1)
    bary=np.clip(bary[inside],0,1)
    bary/=bary.sum(axis=1,keepdims=True)
    return np.column_stack((xx[inside],yy[inside])),bary


def transfer_correspondence_weights(distance,normal_dot,max_distance_m=.0015,max_normal_angle_deg=60.):
    """Conservative local appearance inheritance, including a smooth boundary.

    Close, parallel patches are locked to the donor. Opposite surfaces and
    unmatched/new patches are never painted from the closest unrelated face.
    """
    if not 0<max_distance_m<=.01 or not 0<max_normal_angle_deg<90:
        raise ValueError('Invalid surface correspondence bounds')
    distance=np.asarray(distance,float);normal_dot=np.asarray(normal_dot,float)
    if distance.shape!=normal_dot.shape:raise ValueError('Correspondence arrays must match')
    angle=np.arccos(np.clip(normal_dot,-1,1))*180/np.pi
    def smooth_cutoff(value,limit):
        t=np.clip((limit-value)/(.5*limit),0,1)
        return t*t*(3-2*t)
    weight=smooth_cutoff(distance,max_distance_m)*smooth_cutoff(angle,max_normal_angle_deg)
    return np.where(np.isfinite(distance)&np.isfinite(normal_dot)&(distance>=0),weight,0.)
