"""Fit a declared smooth convex part to calibrated RGB silhouettes, never GT."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.spatial.transform import Rotation
from sensing.vision_geometry import transform,native_pixel_noise_scale


def match_surface_landmarks(views, images, masks, *, ratio=.72, max_std_m=.0015, matcher='sift', device='cpu'):
    """Find three-view RGB tracks, with a third view withheld from triangulation.

    Mutual descriptor matching is only a proposal. Fixed calibrated epipolar
    geometry, unambiguous tracks, ray baseline, uncertainty and third-view
    prediction all have to agree. Silhouette and robot-edge pixels are excluded.
    Only clean static views are supported; this is not a held-pose estimator.
    """
    import cv2
    from itertools import combinations
    if not 3 <= len(views) == len(images) == len(masks) <= 8:
        raise ValueError('Need 3..8 clean calibrated RGB views and masks')
    if any(v.get('phase') not in ('pregrasp', 'pregrasp_auxiliary') for v in views):
        raise ValueError('Surface matching requires static clean views')
    if matcher not in ('sift','lightglue'):raise ValueError('Unknown RGB matcher')
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=.015)
    learned=None
    if matcher=='lightglue':
        from sensing.rgb_correspondence import RGBCorrespondence
        learned=RGBCorrespondence(device)
    features=[];valid_masks=[]
    for v, image, mask in zip(views, images, masks):
        if image.shape[:2] != mask.shape or mask.shape != (v['height'],v['width']):
            raise ValueError('RGB/mask/calibration raster mismatch')
        valid=cv2.erode(np.asarray(mask,np.uint8),np.ones((7,7),np.uint8))*255
        valid_masks.append(valid>0)
        if learned is None:
            kp,desc=sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),valid)
            features.append((np.array([p.pt for p in kp]).reshape(-1,2),desc))
        else:
            q=Rotation.from_matrix(v['camera_rotation_ros_to_object']).as_quat()[[3,0,1,2]]
            record={'camera_pos_xyz':v['camera_position_object'],'camera_quat_wxyz':q.tolist(),'intrinsics':v['intrinsics']}
            with learned.torch.inference_mode():desc,pix=learned.extract(image,valid>0,record)
            features.append((pix,desc))
    parent={};edges=[];pair_counts=[]
    def root(n):
        parent.setdefault(n,n)
        if parent[n]!=n:parent[n]=root(parent[n])
        return parent[n]
    for i,j in combinations(range(len(views)),2):
        count_before=len(edges)
        pi,di=features[i];pj,dj=features[j]
        if di is None or dj is None or min(len(pi),len(pj))<2:continue
        if learned is None:
            bf=cv2.BFMatcher()
            def pairs(a,b):
                return {m.queryIdx:m.trainIdx for m,n in bf.knnMatch(a,b,k=2) if m.distance<ratio*n.distance}
            forward,back=pairs(di,dj),pairs(dj,di)
        else:
            with learned.torch.inference_mode():matches=learned.matcher({'image0':di,'image1':dj})['matches'][0].cpu().numpy()
            forward={int(a):int(b) for a,b in matches};back={int(b):int(a) for a,b in matches}
        vi,vj=views[i],views[j];ri=np.asarray(vi['camera_rotation_ros_to_object']);rj=np.asarray(vj['camera_rotation_ros_to_object'])
        baseline=np.asarray(vj['camera_position_object'])-vi['camera_position_object']
        if np.linalg.norm(baseline)<.01:continue
        for ai,aj in forward.items():
            if back.get(aj)!=ai:continue
            xi,yi=np.rint(pi[ai]).astype(int);xj,yj=np.rint(pj[aj]).astype(int)
            if not (valid_masks[i][yi,xi] and valid_masks[j][yj,xj]):continue
            ki,kj=np.asarray(vi['intrinsics']),np.asarray(vj['intrinsics'])
            ray_i=ri@np.r_[(pi[ai]-ki[2:])/ki[:2],1.]
            ray_j=rj@np.r_[(pj[aj]-kj[2:])/kj[:2],1.]
            plane=np.cross(baseline,ray_i)
            epipolar=abs(ray_j@plane)/max(np.linalg.norm(plane)*np.linalg.norm(ray_j),1e-12)
            if epipolar*min(kj[:2])>1.5:continue
            a,b=(i,ai),(j,aj);parent[root(a)]=root(b);edges.append((a,b))
        pair_counts.append({'views':[views[i]['id'],views[j]['id']],'matches':len(edges)-count_before})
    groups={}
    for n in parent:groups.setdefault(root(n),[]).append(n)
    rows=[];ambiguous=0;third_rejected=0;triangulation_rejected=[]
    for nodes in groups.values():
        if len(nodes)<3:continue
        if len(set(i for i,_ in nodes))!=len(nodes):ambiguous+=1;continue
        obs=[{'view_id':views[i]['id'],'uv':features[i][0][k].tolist()} for i,k in sorted(nodes)]
        # The widest camera pair fits the point; ALL other views independently
        # predict its image location before the final all-view refinement.
        pairs=list(combinations(range(len(obs)),2));lookup={v['id']:v for v in views}
        proposals=[]
        for a,b in pairs:
            mark={'name':'RGB_track_'+str(len(rows)),'observations':[obs[a],obs[b]]}
            pair=triangulate_landmarks(views,[mark],max_reprojection_px=1.5,max_std_m=max_std_m)['landmarks'][0]
            proposals.append((not pair['accepted'],pair.get('conditional_max_std_m',float('inf')),a,b,pair))
        # Euclidean camera separation is misleading when distances differ:
        # nearly parallel rays can still have a long camera-to-camera baseline.
        _,_,a,b,row=min(proposals,key=lambda p:p[:2])
        mark={'name':'RGB_track_'+str(len(rows)),'observations':[obs[a],obs[b]]}
        if not row['accepted']:
            triangulation_rejected.append({k:v for k,v in row.items() if k not in ('observations','covariance_m2')});continue
        predicted=[]
        for k,o in enumerate(obs):
            if k in (a,b):continue
            v=lookup[o['view_id']];pc=(np.array(row['xyz_object_m'])-v['camera_position_object'])@np.array(v['camera_rotation_ros_to_object'])
            intr=np.array(v['intrinsics']);uv=pc[:2]/max(pc[2],1e-9)*intr[:2]+intr[2:]
            predicted.append(float(np.linalg.norm(uv-o['uv'])) if pc[2]>0 else 1e9)
        if max(predicted)>1.5:third_rejected+=1;continue
        mark['observations']=obs
        row=triangulate_landmarks(views,[mark],max_reprojection_px=1.5,max_std_m=max_std_m)['landmarks'][0]
        if row['accepted']:
            row['third_view_prediction_error_px']=predicted;rows.append(row)
    # Neighboring SIFT scales can describe the same patch; never count those
    # duplicates as independent surface evidence.
    unique=[]
    for row in sorted(rows,key=lambda r:r['conditional_max_std_m']):
        x=np.array(row['xyz_object_m'])
        if not any(np.linalg.norm(x-np.array(r['xyz_object_m']))<.001 for r in unique):unique.append(row)
    return {'landmarks':unique,'accepted_count':len(unique),'descriptor_features':[len(f[0]) for f in features],
        'mutual_epipolar_edges':len(edges),'ambiguous_tracks':ambiguous,'third_view_rejected':third_rejected,
        'pair_counts':pair_counts,'track_lengths':[len(nodes) for nodes in groups.values()],
        'triangulation_rejected':triangulation_rejected,
        'GT_read':False,'sensor_depth_used':False,'API_calls':0,'matcher':matcher,
        'scope':'Three-view descriptor tracks with withheld-view prediction; calibration uncertainty and repeated-pattern semantic mistakes remain possible.'}


def fit_surface_warp(source_points, target_points, *, radius_m=.010, max_displacement_m=.006):
    """Bounded smooth XYZ displacement field on actual surface correspondences.

    Centers are first-surface points on the current generated mesh; targets are
    calibrated RGB landmarks. It preserves topology, does not create holes, and
    requires independent withheld-point and actual-render checks before commit.
    """
    from scipy.spatial.distance import cdist
    source=np.asarray(source_points,float);target=np.asarray(target_points,float)
    if source.shape!=target.shape or source.ndim!=2 or source.shape[1]!=3 or not 6<=len(source)<=1000:
        raise ValueError('Need 6..1000 paired metric surface constraints')
    if not np.isfinite(np.r_[source,target]).all() or not 0<radius_m<=.03 or not 0<max_displacement_m<=.01:
        raise ValueError('Invalid finite metric warp constraints')
    delta=target-source
    if np.max(np.linalg.norm(delta,axis=1))>max_displacement_m:
        raise ValueError('Surface correspondence exceeds local-edit bound; replace the component')
    kernel=np.exp(-cdist(source,source,'sqeuclidean')/(2*radius_m**2))
    # Ridge damps conflicting nearby constraints instead of exact interpolation.
    weights=np.linalg.solve(kernel+.02*np.eye(len(source)),delta)
    return {'centers':source.tolist(),'weights':weights.tolist(),'radius_m':radius_m,
        'max_displacement_m':max_displacement_m,'GT_read':False,'actual_render_required':True}


def apply_surface_warp(vertices, warp):
    from scipy.spatial.distance import cdist
    v=np.asarray(vertices,float);centers=np.asarray(warp['centers']);weights=np.asarray(warp['weights'])
    result=v.copy()
    for start in range(0,len(v),4096):
        delta=np.exp(-cdist(v[start:start+4096],centers,'sqeuclidean')/(2*warp['radius_m']**2))@weights
        if np.any(np.linalg.norm(delta,axis=1)>warp['max_displacement_m']):
            raise ValueError('Interpolated field exceeds local-edit bound; candidate rejected')
        result[start:start+len(delta)]+=delta
    return result


def fit_component_transforms(views,masks,groups,proxies,*,translation_bound_m=.006,log_scale_bound=.28,
                             stages=((128,180,.12),(224,140,.07)),device=None,valid_masks=None):
    """Propose free XYZ/scale edits of named groups from clean RGB silhouettes.

    Proxies are explicitly declared ellipsoids of the CURRENT generated parts,
    never target geometry. All children follow the same group transform. This
    returns a proposal, not an accuracy certificate: execute the real mesh and
    inspect image fit, connections, semantic parts and occluded regions next.
    """
    import torch,time
    from PIL import Image
    if not 2<=len(views)==len(masks)<=8:raise ValueError('Use 2..8 clean calibrated masks')
    valid_masks=[np.ones_like(m,dtype=bool) for m in masks] if valid_masks is None else valid_masks
    if len(valid_masks)!=len(masks):raise ValueError('One validity mask per RGB silhouette required')
    if any(v.get('phase') not in ('pregrasp','pregrasp_auxiliary') for v in views):
        raise ValueError('Occluded held masks cannot constrain complete part silhouettes')
    if not 1<=len(groups)<=64 or not 1<=len(proxies)<=128:raise ValueError('Bounded semantic part list required')
    if not 0<translation_bound_m<=.02 or not 0<log_scale_bound<=.5:raise ValueError('Invalid edit bounds')
    if not stages or any(not 32<=s<=320 or not 1<=n<=500 or not .01<=t<=.5 for s,n,t in stages):
        raise ValueError('Invalid optimization schedule')
    names=list(groups);gc=np.array([groups[n]['center'] for n in names],float)
    centres=np.array([p['center'] for p in proxies],float);axes=np.array([p['axes'] for p in proxies],float)
    if gc.shape!=(len(names),3) or centres.shape!=(len(proxies),3) or axes.shape!=(len(proxies),3,3):
        raise ValueError('Invalid proxy dimensions')
    if not np.isfinite(np.r_[gc.ravel(),centres.ravel(),axes.ravel()]).all() or np.any(np.linalg.svd(axes,compute_uv=False)[:,-1]<1e-5):
        raise ValueError('Non-finite or degenerate proxy')
    for p,axis in zip(proxies,axes):
        padding=float(p.get('fur_padding_m',0))
        if not 0<=padding<=.002:raise ValueError('Invalid explicit proxy padding')
        length=np.linalg.norm(axis,axis=0);axis*=(length+padding)/length
    for view,mask,valid in zip(views,masks,valid_masks):
        r=np.asarray(view['camera_rotation_ros_to_object']);k=np.asarray(view['intrinsics']);eye=np.asarray(view['camera_position_object'])
        if (r.shape!=(3,3) or k.shape!=(4,) or eye.shape!=(3,) or not np.isfinite(np.r_[r.ravel(),k,eye]).all()
            or np.any(k[:2]<=0) or not np.allclose(r.T@r,np.eye(3),atol=1e-5) or np.linalg.det(r)<.999):
            raise ValueError('Invalid camera calibration')
        if np.shape(mask)!=(view['height'],view['width']) or np.count_nonzero(mask)<20:raise ValueError('Invalid clean mask')
        if np.shape(valid)!=np.shape(mask) or np.count_nonzero(valid)<20:raise ValueError('Invalid silhouette validity mask')
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    def tensor(x):return torch.as_tensor(x,device=device,dtype=torch.float64)
    gc=tensor(gc);centres=tensor(centres);axes=tensor(axes)
    index=torch.tensor([names.index(p['group']) for p in proxies],device=device)
    parameter=torch.nn.Parameter(torch.zeros((len(names),6),device=device,dtype=torch.float64))
    optimizer=torch.optim.Adam([parameter],lr=.045)
    def transformed():
        delta=translation_bound_m*torch.tanh(parameter[:,:3]);scale=torch.exp(log_scale_bound*torch.tanh(parameter[:,3:]))
        return gc[index]+delta[index]+scale[index]*(centres-gc[index]),scale[index,:,None]*axes,delta,scale
    def raster(cs,ms,eye,rays,temperature):
        inverse=torch.linalg.inv(ms);origin=torch.einsum('nij,nj->ni',inverse,eye[None]-cs)
        rays=torch.einsum('nij,pj->npi',inverse,rays)
        t=-(rays*origin[:,None]).sum(-1)/(rays*rays).sum(-1)
        q=((origin[:,None]+t[...,None]*rays)**2).sum(-1)
        p=torch.sigmoid((1-q)/temperature)*(t>0)
        return 1-torch.prod(1-p.clamp(max=1-1e-8),dim=0)
    def observations(size):
        result=[];y,x=np.mgrid[:size,:size]
        for view,mask,valid in zip(views,masks,valid_masks):
            fx,fy,cx,cy=view['intrinsics'];sx,sy=size/view['width'],size/view['height']
            fx,fy,cx,cy=fx*sx,fy*sy,(cx+.5)*sx-.5,(cy+.5)*sy-.5
            rays=np.stack([(x-cx)/fx,(y-cy)/fy,np.ones_like(x)],-1).reshape(-1,3)@np.array(view['camera_rotation_ros_to_object']).T
            target=np.asarray(Image.fromarray(np.asarray(mask,bool).astype('uint8')*255).resize((size,size),Image.Resampling.NEAREST))>127
            keep=np.asarray(Image.fromarray(np.asarray(valid,bool).astype('uint8')*255).resize((size,size),Image.Resampling.NEAREST))>127
            result.append((tensor(view['camera_position_object']),tensor(rays[keep.ravel()]),tensor(target[keep])))
        return result
    started=time.monotonic();history=[]
    for size,steps,temp in stages:
        obs=observations(size)
        for iteration in range(steps):
            cs,ms,delta,scale=transformed();losses=[]
            for eye,rays,target in obs:
                pred=raster(cs,ms,eye,rays,temp)
                losses.append(1-(2*(pred*target).sum()+1)/(pred.sum()+target.sum()+1)+.4*((pred-target)**2).mean())
            prior=.002*(delta/translation_bound_m).square().mean()+.004*(torch.log(scale)/log_scale_bound).square().mean()
            loss=torch.stack(losses).mean()+prior
            if not torch.isfinite(loss):raise ValueError('Non-finite part fit')
            optimizer.zero_grad();loss.backward();optimizer.step()
        history.append({'resolution':size,'iterations':steps,'loss':loss.item()})
    with torch.no_grad():
        cs,ms,delta,scale=transformed();ious=[]
        for eye,rays,target in observations(320):
            pred=raster(cs,ms,eye,rays,.04)>.5;target=target>.5
            ious.append(((pred&target).sum()/(pred|target).sum().clamp(min=1)).item())
    return {'parts':{n:{'translation_m':delta[i].tolist(),'scale_xyz':scale[i].tolist()} for i,n in enumerate(names)},
        'proxy_silhouette_iou':ious,'history':history,'elapsed_s':time.monotonic()-started,
        'translation_bound_m':translation_bound_m,'log_scale_bound':log_scale_bound,
        'valid_pixel_fractions':[float(np.asarray(v,bool).mean()) for v in valid_masks],
        'GT_read':False,'sensor_depth_used':False,'actual_render_required':True,
        'scope':'Image-fitted ellipsoid proxy proposal; free XYZ and group scale, no topology repair or whole-asset quality claim.'}


def triangulate_landmarks(views,landmarks,pixel_sigma=1.,max_reprojection_px=2.,max_std_m=.002):
    """Triangulate named RGB correspondences; uncertainty assumes fixed calibration.

    Small reprojection error is not a semantic match certificate. The caller
    must identify the same visible marking, not a view-dependent silhouette.
    No generated mesh or sensor depth participates in the position estimate.
    """
    if not 0<pixel_sigma<=5 or not 0<max_reprojection_px<=5 or not 0<max_std_m<=.01:
        raise ValueError('Invalid triangulation thresholds')
    if not 1<=len(landmarks)<=16:raise ValueError('Provide 1..16 named landmarks')
    lookup={v['id']:v for v in views};rows=[]
    for landmark in landmarks:
        observations=landmark['observations'];ids=[r['view_id'] for r in observations]
        if not 2<=len(ids)<=8 or len(set(ids))!=len(ids):raise ValueError('Use 2..8 distinct calibrated views per landmark')
        cameras=[];directions=[];pixels=[];noise=[];provenance=[]
        for obs in observations:
            if obs['view_id'] not in lookup:raise ValueError('Unknown calibrated view')
            v=lookup[obs['view_id']];uv=np.asarray(obs['uv'],float)
            if uv.shape!=(2,) or not np.isfinite(uv).all() or not (0<=uv[0]<v['width'] and 0<=uv[1]<v['height']):
                raise ValueError('Landmark outside the supplied RGB raster')
            eye=np.asarray(v['camera_position_object'],float);R=np.asarray(v['camera_rotation_ros_to_object'],float)
            k=np.asarray(v['intrinsics'],float)
            if eye.shape!=(3,) or R.shape!=(3,3) or k.shape!=(4,) or not np.isfinite(np.r_[eye,R.ravel(),k]).all() or np.any(k[:2]<=0):
                raise ValueError('Invalid calibration')
            if not np.allclose(R.T@R,np.eye(3),atol=1e-5) or np.linalg.det(R)<.999:raise ValueError('Invalid optical rotation')
            ray=R@np.r_[(uv-k[2:])/k[:2],1.];ray/=np.linalg.norm(ray)
            cameras.append((eye,R,k));directions.append(ray);pixels.append(uv)
            scale,known=native_pixel_noise_scale(v);noise.append(scale*pixel_sigma);provenance.append(known)
        directions=np.array(directions);pixels=np.array(pixels)
        projectors=np.eye(3)[None]-directions[:,:,None]*directions[:,None,:]
        normal=projectors.sum(0);rhs=np.einsum('nij,nj->i',projectors,np.array([c[0] for c in cameras]))
        angle=float(np.degrees(np.arccos(np.clip(directions@directions.T,-1,1))).max())
        row={'name':landmark['name'],'observations':observations,'maximum_ray_angle_deg':angle,'accepted':False}
        if angle<5 or np.linalg.cond(normal)>1e8:
            row['reason']='insufficient_triangulation_baseline';rows.append(row);continue
        def residual(x):
            result=[]
            for (eye,R,k),uv in zip(cameras,pixels):
                pc=(x-eye)@R
                z=pc[2] if abs(pc[2])>1e-9 else 1e-9
                result.extend(pc[:2]/z*k[:2]+k[2:]-uv)
            return np.array(result)
        noise=np.asarray(noise)
        fit=least_squares(lambda x:residual(x)/noise.ravel(),np.linalg.solve(normal,rhs),max_nfev=50)
        error=np.linalg.norm(residual(fit.x).reshape(-1,2),axis=1)
        covariance=np.linalg.pinv(fit.jac.T@fit.jac)
        std=float(np.sqrt(max(0,np.linalg.eigvalsh(covariance).max())))
        positive=all(((fit.x-eye)@R)[2]>.001 for eye,R,k in cameras)
        okay=bool(fit.success and positive and error.max()<=max_reprojection_px and std<=max_std_m)
        row.update(xyz_object_m=fit.x.tolist(),reprojection_error_px=error.tolist(),conditional_max_std_m=std,
            covariance_m2=covariance.tolist(),camera_positions_object=[c[0].tolist() for c in cameras],accepted=okay,
            effective_pixel_sigma_by_view=noise.tolist(),native_resolution_provenance_known=provenance,
            reason='consistent_pixel_correspondence' if okay else 'reprojection_depth_or_uncertainty_failed')
        rows.append(row)
    return {'landmarks':rows,'accepted_count':sum(r['accepted'] for r in rows),'GT_read':False,'sensor_depth_used':False,
        'pixel_sigma':pixel_sigma,'max_reprojection_px':max_reprojection_px,'max_conditional_std_m':max_std_m,
        'scope':'Conditional sparse RGB geometry assuming correct semantic correspondences and fixed calibration. Noise is at least one display pixel and scales with native-pixel upsampling where provenance exists; missing provenance retains the legacy display-pixel assumption explicitly. Pose/calibration uncertainty is not included. Not dense depth, semantic identity certification or whole-part accuracy.'}


def inspect_part_visibility(mesh,part,records,max_samples=4096):
    """Compare the staged union's first surface with the fitted, uncertain prior."""
    from geometry.model_ray_visibility import ModelRayVisibility
    if not isinstance(max_samples,int) or not 16<=max_samples<=16384:raise ValueError('Use 16..16384 whole-part samples')
    rays=ModelRayVisibility(mesh.vertices,mesh.faces)
    center=np.asarray(part['center_object_m']);rotation=np.asarray(part['rotation_part_to_object'])
    radii=np.asarray(part['radii_m']);inverse=rotation@np.diag(radii**-2)@rotation.T
    rng=np.random.default_rng(17);rows=[]
    for rec in records:
        mask=np.load(rec['mask_npy'],allow_pickle=False).astype(bool);v,u=np.where(mask)
        if not len(u):continue
        left,right,top,bottom=u.min(),u.max(),v.min(),v.max();pixels=len(u)
        chosen=rng.choice(len(u),min(max_samples,len(u)),replace=False);u=u[chosen];v=v[chosen]
        if not len(u):continue
        pose=np.linalg.inv(transform(rec['object_pos_xyz'],rec['object_quat_wxyz']))@transform(rec['camera_pos_xyz'],rec['camera_quat_wxyz'])
        eye=pose[:3,3];fx,fy,cx,cy=rec['intrinsics']
        direction=np.c_[(u-cx)/fx,(v-cy)/fy,np.ones(len(u))]@pose[:3,:3].T
        direction/=np.linalg.norm(direction,axis=1)[:,None]
        offset=eye-center;a=np.einsum('ni,ij,nj->n',direction,inverse,direction);b=direction@inverse@offset
        discriminant=b*b-a*(offset@inverse@offset-1);valid=discriminant>=0
        depth=np.full(len(u),np.nan);depth[valid]=(-b[valid]-np.sqrt(discriminant[valid]))/a[valid]
        valid&=depth>0
        row={'step':rec['step'],'camera':rec['camera'],'mask_pixels':pixels,'mask_samples':len(u),
             'all_mask_pixels_evaluated':bool(pixels==len(u)),
             'fitted_prior_intersection_fraction':float(valid.mean()),'intersection_samples':int(valid.sum())}
        agreement=np.zeros(len(u),bool)
        if valid.any():
            points=eye+direction[valid]*depth[valid,None]
            hit=rays.first_hit_distance(eye,points);error=hit-depth[valid];finite=np.isfinite(error)
            agreement[valid]=finite&(np.abs(error)<=.001)
            row.update(generated_surface_hit_fraction=float(finite.mean()),
                existing_surface_over_1mm_in_front_of_prior_fraction=float((finite&(error<-.001)).mean()),
                surface_within_1mm_of_prior_fraction=float((finite&(np.abs(error)<=.001)).mean()),
                median_signed_difference_mm=float(np.median(error[finite])*1000) if finite.any() else None)
        # Do not hide unsupported mask areas by conditioning every statistic
        # on rays that intersect the fitted primitive. A few matching points
        # or one successful lobe cannot stand in for the whole visible part.
        row['whole_mask_surface_within_1mm_of_prior_fraction']=float(agreement.mean())
        bx=np.minimum(3,4*(u-left)//max(1,right-left+1));by=np.minimum(3,4*(v-top)//max(1,bottom-top+1))
        row['spatial_regions']=[{'row':y,'column':x,'samples':int(((bx==x)&(by==y)).sum()),
            'whole_mask_prior_agreement_fraction':float(agreement[(bx==x)&(by==y)].mean())}
            for y in range(4) for x in range(4) if ((bx==x)&(by==y)).any()]
        row['worst_sampled_region_prior_agreement_fraction']=min(r['whole_mask_prior_agreement_fraction'] for r in row['spatial_regions'])
        rows.append(row)
    return {'GT_read':False,'sensor_depth_used':False,'rows':rows,
        'scope':'Staged mesh versus a fitted ellipsoid hypothesis at predicted part-mask pixels, NOT ground-truth part geometry or a repair-quality pass. A union may leave the old surface in front. Execute and inspect fresh gray renders before acceptance.'}


def fit_ellipsoid(records,masks,initial_mesh,bounds,surface_constraints=None):
    points=np.asarray(initial_mesh.vertices);center=points.mean(0)
    _,vectors=np.linalg.eigh(np.cov((points-center).T));vectors[:,0]*=np.linalg.det(vectors)
    local=(points-center)@vectors;radii=np.maximum(np.ptp(local,axis=0)*.5,.0015)
    datasets=[]
    for rec,mask in zip(records,masks):
        y,x=np.where(mask);margin=max(8,int(.15*max(np.ptp(x),np.ptp(y))))
        xs=np.linspace(max(0,x.min()-margin),min(mask.shape[1]-1,x.max()+margin),72)
        ys=np.linspace(max(0,y.min()-margin),min(mask.shape[0]-1,y.max()+margin),72)
        u,v=np.meshgrid(xs,ys);uv=np.c_[u.ravel(),v.ravel()];xy=np.rint(uv).astype(int)
        t=np.linalg.inv(transform(rec['object_pos_xyz'],rec['object_quat_wxyz']))@transform(rec['camera_pos_xyz'],rec['camera_quat_wxyz'])
        fx,fy,cx,cy=rec['intrinsics'];rays=np.c_[(uv[:,0]-cx)/fx,(uv[:,1]-cy)/fy,np.ones(len(uv))]@t[:3,:3].T
        datasets.append((t[:3,3],rays,mask[xy[:,1],xy[:,0]].astype(float)))
    def unpack(x):
        rotation=Rotation.from_rotvec(x[6:9]).as_matrix();radius=np.exp(x[3:6]);inverse=rotation@np.diag(radius**-2)@rotation.T
        return x[:3],radius,rotation,inverse
    def predictions(x):
        c,r,rotation,inverse=unpack(x);values=[]
        for eye,rays,target in datasets:
            offset=eye-c;a=np.einsum('ni,ij,nj->n',rays,inverse,rays);b=rays@inverse@offset
            closest=offset@inverse@offset-b*b/a
            values.append(np.where(b<0,1-closest,-1.))
        return values
    constraints=[r for r in (surface_constraints or []) if r.get('accepted')]
    if surface_constraints is not None and len(constraints)<3:
        raise ValueError('Surface-constrained part fit needs at least three accepted RGB landmarks')
    if constraints:
        samples=np.array([r['xyz_object_m'] for r in constraints]);sigma=np.array([max(.0003,r['conditional_max_std_m']) for r in constraints])
        if np.linalg.svd(samples-samples.mean(0),compute_uv=False)[1]<.001:
            raise ValueError('Surface landmarks need non-collinear spatial support')
    def surface_error(x):
        c,r,rotation,inverse=unpack(x);delta=samples-c
        gradient=delta@inverse
        return (np.einsum('ni,ni->n',gradient,delta)-1)/(2*np.maximum(np.linalg.norm(gradient,axis=1),1e-9))
    def residual(x):
        values=np.concatenate([expit(32*v)-data[2] for v,data in zip(predictions(x),datasets)])
        # Equalize the sparse depth term against the raster sample count; this
        # is an explicit engineering weight, not a calibrated likelihood.
        if constraints:values=np.r_[values,surface_error(x)/sigma*np.sqrt(len(values)*.1/len(constraints))]
        return values
    low=np.r_[bounds[0],np.log([.0005]*3),[-np.inf]*3];high=np.r_[bounds[1],np.log([max(np.ptp(bounds,axis=0))]*3),[np.inf]*3]
    initial=np.r_[np.clip(center,bounds[0]+1e-6,bounds[1]-1e-6),np.log(radii),Rotation.from_matrix(vectors).as_rotvec()]
    fit=least_squares(residual,np.clip(initial,low+1e-8,high-1e-8),bounds=(low,high),loss='soft_l1',f_scale=.2,max_nfev=180,x_scale='jac')
    c,r,rotation,_=unpack(fit.x);ious=[]
    for prediction,data in zip(predictions(fit.x),datasets):
        estimated=prediction>0;observed=data[2]>0
        ious.append(float((estimated&observed).sum()/max(1,(estimated|observed).sum())))
    constraint_audit=None;surface_ok=True
    if constraints:
        errors=surface_error(fit.x);normals=(samples-c)@unpack(fit.x)[3]
        facing=[all(np.dot(n,np.asarray(eye)-point)>0 for eye in row['camera_positions_object'])
                for n,point,row in zip(normals,samples,constraints)]
        surface_ok=bool(np.all(np.abs(errors)<=np.maximum(.001,3*sigma)) and all(facing))
        constraint_audit={'landmarks':len(constraints),'signed_surface_residual_mm':(errors*1000).tolist(),
            'visible_side_consistent':facing,'accepted':surface_ok,'raster_relative_weight':.1,
            'scope':'Sparse visible-surface constraints on a convex prior; unobserved shape remains inferred.'}
    return {'center_object_m':c.tolist(),'radii_m':r.tolist(),'rotation_part_to_object':rotation.tolist(),
        'silhouette_iou_by_view':ious,'optimizer_success':bool(fit.success),'optimizer_evaluations':int(fit.nfev),
        'accepted_observation_fit':bool(fit.success and min(ious)>=.7 and np.mean(ious)>=.8 and surface_ok),
        'surface_constraint_audit':constraint_audit,
        'geometry_prior':'One smooth convex ellipsoid for an API-selected visible part; not a measured full surface or hidden geometry certificate',
        'GT_read':False,'sensor_depth_used':False}


def part_edit_region(records,masks,bounds,*,support_mesh,max_inward_m=.004,max_outward_m=.0005,voxel_m=.0004,margin_pixels=1.):
    """Closed local editing volume inside every calibrated semantic mask.

    This is a mask-supported edit domain, not an estimate of a solid part.
    Its bounds and mask margin are explicit editing priors. Occluded masks
    must not be used as complete part silhouettes.
    """
    import cv2,trimesh
    from scipy.ndimage import map_coordinates
    from skimage.measure import marching_cubes
    bounds=np.asarray(bounds,float)
    if bounds.shape!=(2,3) or not np.isfinite(bounds).all() or np.any(bounds[1]<=bounds[0]):raise ValueError('Invalid local bounds')
    if not .0002<=voxel_m<=.002 or not 0<=margin_pixels<=5 or len(records)!=len(masks) or len(records)<2:
        raise ValueError('Invalid multi-view edit region')
    if not 0<max_inward_m<=.01 or not 0<=max_outward_m<=.002:raise ValueError('Invalid visible-surface editing band')
    from geometry.model_ray_visibility import ModelRayVisibility
    surface=ModelRayVisibility(support_mesh.vertices,support_mesh.faces)
    shape=np.ceil((bounds[1]-bounds[0])/voxel_m).astype(int)+1
    if np.prod(shape)>4_000_000:raise ValueError('Local edit domain exceeds bounded voxel budget')
    xyz=np.indices(shape,dtype=np.float32).reshape(3,-1).T*voxel_m+bounds[0]
    field=np.full(len(xyz),np.inf,np.float32)
    for rec,mask in zip(records,masks):
        mask=np.asarray(mask,dtype=np.uint8)
        signed=cv2.distanceTransform(mask,cv2.DIST_L2,5)-cv2.distanceTransform(1-mask,cv2.DIST_L2,5)-margin_pixels
        t=np.linalg.inv(transform(rec['object_pos_xyz'],rec['object_quat_wxyz']))@transform(rec['camera_pos_xyz'],rec['camera_quat_wxyz'])
        pc=(xyz-t[:3,3])@t[:3,:3];fx,fy,cx,cy=rec['intrinsics']
        uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*[fx,fy]+[cx,cy]
        value=map_coordinates(signed,[uv[:,1],uv[:,0]],order=1,mode='constant',cval=-100.)
        value*=np.maximum(pc[:,2],.001)/max(fx,fy);value[pc[:,2]<=.001]=-1
        field=np.minimum(field,value)
        # A semantic-mask cone also includes unrelated hidden surfaces. Only
        # permit a shallow band around the current first visible surface.
        selected=np.where(field>0)[0]
        if len(selected):
            depth=surface.first_hit_distance(t[:3,3],xyz[selected])
            delta=np.linalg.norm(xyz[selected]-t[:3,3],axis=1)-depth
            band=np.minimum(delta+max_outward_m,max_inward_m-delta)
            band[~np.isfinite(band)]=-1
            field[selected]=np.minimum(field[selected],band)
    field=field.reshape(shape)
    for axis in range(3):
        selection=[slice(None)]*3;selection[axis]=0;field[tuple(selection)]=-voxel_m
        selection[axis]=-1;field[tuple(selection)]=-voxel_m
    if field.max()<=0:raise ValueError('No common mask-supported editing region')
    vertices,faces,_,_=marching_cubes(field,level=0,spacing=(voxel_m,)*3)
    mesh=trimesh.Trimesh(vertices+bounds[0],faces,process=False)
    if mesh.volume<0:mesh.invert()
    if not mesh.is_watertight:raise ValueError('Editing domain is not closed')
    return mesh,{'GT_read':False,'sensor_depth_used':False,'views':len(records),'voxel_m':voxel_m,
        'mask_margin_pixels':margin_pixels,'bounds_m':bounds.tolist(),'volume_m3':float(mesh.volume),
        'max_inward_m':max_inward_m,'max_outward_m':max_outward_m,
        'scope':'Intersection of calibrated semantic-mask cones and shallow bands around current GENERATED first surfaces. Edit support only, not sensor depth or reconstructed part geometry.'}
