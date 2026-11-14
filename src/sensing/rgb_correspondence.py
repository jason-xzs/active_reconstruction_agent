"""Calibrated RGB matching: SuperPoint/LightGlue and a causal SIFT/LK chain.

Predicted masks only select image regions. Metric points are triangulated from
matched pixels and calibrated cameras, never from learned/renderer depth.
Upstream code and component license notices are retained in vendor/LightGlue.
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from sensing.vision_geometry import camera,project


def roll_normalized_crop(image,mask,record=None,object_rotation=None):
    """Remove calibrated image roll; return crop and its inverse pixel transform.

    The reference is initial object-frame +Y (world +Y before initialization).
    During tracking it is propagated by the estimated pose, never a GT pose.
    This only normalizes feature appearance; triangulation still uses raw pixels.
    """
    y,x=np.where(mask)
    if len(x)<40:return None,None
    h,w=mask.shape
    lo=np.maximum([x.min()-16,y.min()-16],0)
    hi=np.minimum([x.max()+17,y.max()+17],[w,h])
    crop=image[lo[1]:hi[1],lo[0]:hi[0]];ch,cw=crop.shape[:2]
    angle=0.
    if record is not None:
        pose,_=camera(record)
        reference=np.array([0.,1.,0.])
        if object_rotation is not None:reference=np.asarray(object_rotation)@reference
        direction=pose[:3,:3].T@reference
        if np.linalg.norm(direction[:2])>.15:
            angle=float(np.degrees(np.arctan2(direction[1],direction[0]))+90.)
    affine=cv2.getRotationMatrix2D(((cw-1)/2,(ch-1)/2),angle,1.)
    c,s=abs(affine[0,0]),abs(affine[0,1])
    rw=int(np.ceil(cw*c+ch*s));rh=int(np.ceil(ch*c+cw*s))
    affine[0,2]+=(rw-cw)/2;affine[1,2]+=(rh-ch)/2
    crop=cv2.warpAffine(crop,affine,(rw,rh),borderMode=cv2.BORDER_REPLICATE)
    source_from_crop=cv2.invertAffineTransform(affine)
    source_from_crop[:,2]+=lo
    return crop,source_from_crop


class RGBCorrespondence:
    def __init__(self,device,motion_guard=False):
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'vendor/LightGlue'))
        import torch
        from lightglue import SuperPoint,LightGlue
        self.torch=torch;self.device=device
        self.extractor=SuperPoint(max_num_keypoints=2048,detection_threshold=.001).eval().to(device)
        self.matcher=LightGlue(features='superpoint',depth_confidence=-1,width_confidence=-1,filter_threshold=.1).eval().to(device)
        self.anchors=[];self.frame=None;self.last_method=None
        self.motion_guard=motion_guard;self.last_pose_checks=[]

    def extract(self,image,mask,record=None,object_rotation=None):
        crop,source_from_crop=roll_normalized_crop(image,mask,record,object_rotation)
        if crop is None:return None,None
        h,w=mask.shape
        scale=512/max(crop.shape[:2]);size=np.maximum(8,np.rint(np.array(crop.shape[:2][::-1])*scale).astype(int))
        resized=cv2.resize(crop,tuple(size));actual_scale=size/np.array(crop.shape[:2][::-1])
        tensor=self.torch.from_numpy(resized.copy()).permute(2,0,1).float().to(self.device)/255.
        feat=self.extractor.extract(tensor,resize=None)
        normalized=(feat['keypoints'][0].cpu().numpy()+.5)/actual_scale-.5
        pixels=np.c_[normalized,np.ones(len(normalized))]@source_from_crop.T
        pixels[:,0]=np.clip(pixels[:,0],0,w-1)
        pixels[:,1]=np.clip(pixels[:,1],0,h-1)
        return feat,pixels

    def triangulate(self,records,images,masks,coarse_origin):
        features=[];pixels=[];points=[];audit=[];anchors=[];uncertainties=[]
        with self.torch.inference_mode():
            for rec,image,mask in zip(records,images,masks):
                feat,pix=self.extract(image,mask,rec);features.append(feat);pixels.append(pix);anchors.append({});uncertainties.append({})
            for a in range(len(records)):
                for b in range(a+1,len(records)):
                    if features[a] is None or features[b] is None:continue
                    ta,ka=camera(records[a]);tb,kb=camera(records[b])
                    if np.linalg.norm(ta[:3,3]-tb[:3,3])<.025:continue
                    result=self.matcher({'image0':features[a],'image1':features[b]})
                    pair=result['matches'][0].cpu().numpy()
                    if len(pair)==0:continue
                    ua=pixels[a][pair[:,0]];ub=pixels[b][pair[:,1]]
                    ia=np.rint(ua).astype(int);ib=np.rint(ub).astype(int)
                    selected=masks[a][ia[:,1],ia[:,0]]&masks[b][ib[:,1],ib[:,0]]
                    ua=ua[selected];ub=ub[selected]
                    if not len(ua):continue
                    pa=ka@np.linalg.inv(ta)[:3];pb=kb@np.linalg.inv(tb)[:3]
                    h=cv2.triangulatePoints(pa,pb,ua.T,ub.T);world=(h[:3]/h[3]).T
                    va,za=project(world,records[a]);vb,zb=project(world,records[b])
                    good=np.isfinite(world).all(1)&(za>.03)&(zb>.03)
                    good&=(np.linalg.norm(va-ua,axis=1)<2)&(np.linalg.norm(vb-ub,axis=1)<2)
                    good&=(np.linalg.norm(world-coarse_origin,axis=1)<.16)&(world[:,2]>.75)&(world[:,2]<1.)
                    ray_a=world-ta[:3,3];ray_b=world-tb[:3,3]
                    ray_a/=np.maximum(np.linalg.norm(ray_a,axis=1,keepdims=True),1e-9)
                    ray_b/=np.maximum(np.linalg.norm(ray_b,axis=1,keepdims=True),1e-9)
                    parallax=np.arccos(np.clip(np.sum(ray_a*ray_b,axis=1),-1,1))
                    uncertainty=(za/ka[0,0]+zb/kb[0,0])/np.maximum(np.sin(parallax),1e-6)
                    good&=(parallax>np.radians(3))&(uncertainty<.006)
                    points.extend(world[good])
                    for indices,point,error in zip(pair[selected][good],world[good],uncertainty[good]):
                        for view,index in ((a,int(indices[0])),(b,int(indices[1]))):
                            if error<uncertainties[view].get(index,np.inf):
                                anchors[view][index]=point;uncertainties[view][index]=float(error)
                    audit.append({'cameras':[records[a]['camera'],records[b]['camera']],
                        'masked_matches':len(ua),'triangulated_inliers':int(good.sum()),
                        'median_parallax_deg':float(np.degrees(np.median(parallax[good]))) if good.any() else None,
                        'median_one_pixel_uncertainty_mm':float(np.median(uncertainty[good])*1000) if good.any() else None,
                        'pixels_a':ua[good].tolist(),'pixels_b':ub[good].tolist()})
        self.anchors=[{'features':f,'world_points':m} for f,m in zip(features,anchors) if len(m)>=6]
        return np.asarray(points).reshape(-1,3),audit

    def add_depth_anchors(self,records,images,masks,depths):
        with self.torch.inference_mode():
            for r,im,mask,depth in zip(records,images,masks,depths):
                if depth is None:continue
                features,pixels=self.extract(im,mask,r)
                if features is None:continue
                xy=np.rint(pixels).astype(int);z=depth[xy[:,1],xy[:,0]]
                eroded=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0
                good=eroded[xy[:,1],xy[:,0]]&np.isfinite(z)&(z>.03)
                t,k=camera(r);uv=pixels[good];zz=z[good]
                pc=np.c_[(uv[:,0]-k[0,2])*zz/k[0,0],(uv[:,1]-k[1,2])*zz/k[1,1],zz]
                world=pc@t[:3,:3].T+t[:3,3]
                self.anchors.append({'features':features,'world_points':{int(i):p for i,p in zip(np.where(good)[0],world)}})

    def set_frame(self,pose):self.frame=np.array(pose)

    def track(self,records,images,masks,prior,depths=None):
        self.last_method=None
        self.last_pose_checks=[]
        self.last_registered_object_points=np.empty((0,3))
        if self.frame is None or not self.anchors:return None
        best=None;best_method=None;multiview=[]
        with self.torch.inference_mode():
            for rec,im,mask,depth in zip(records,images,masks,depths or [None]*len(records)):
                current,pixels=self.extract(im,mask,rec,prior[:3,:3])
                if current is None:continue
                correspondences={}
                for anchor in self.anchors:
                    result=self.matcher({'image0':anchor['features'],'image1':current})
                    for a,b in result['matches'][0].cpu().numpy():
                        if int(a) not in anchor['world_points']:continue
                        x,y=np.rint(pixels[b]).astype(int)
                        if mask[y,x]:correspondences[int(b)]=anchor['world_points'][int(a)]
                if len(correspondences)<6:continue
                ids=np.array(list(correspondences));world=np.array(list(correspondences.values()))
                local=(world-self.frame[:3,3])@self.frame[:3,:3];uv=pixels[ids]
                # Duplicate near-identical triangulations cannot establish six
                # independent constraints. Keep spatially distinct landmarks.
                _,unique=np.unique(np.round(local/.0005),axis=0,return_index=True)
                local=local[unique];uv=uv[unique]
                if len(local)<6:continue
                t,k=camera(rec)
                multiview.append((rec,local,uv))
                if depth is not None:
                    xy=np.rint(uv).astype(int);z=depth[xy[:,1],xy[:,0]]
                    good=np.isfinite(z)&(z>.03)
                    local3=local[good];uv3=uv[good];z=z[good]
                    pc=np.c_[(uv3[:,0]-k[0,2])*z/k[0,0],(uv3[:,1]-k[1,2])*z/k[1,1],z]
                    target=pc@t[:3,:3].T+t[:3,3]
                    if len(local3)>=6:
                        def rigid(a,b):
                            ac=a-a.mean(0);bc=b-b.mean(0);u,_,vt=np.linalg.svd(ac.T@bc)
                            r=vt.T@u.T
                            if np.linalg.det(r)<0:vt[-1]*=-1;r=vt.T@u.T
                            result=np.eye(4);result[:3,:3]=r;result[:3,3]=b.mean(0)-r@a.mean(0)
                            return result
                        rng=np.random.default_rng(11);consensus=None
                        for _ in range(120):
                            ids=rng.choice(len(local3),3,replace=False)
                            if np.linalg.norm(np.cross(local3[ids[1]]-local3[ids[0]],local3[ids[2]]-local3[ids[0]]))<1e-5:continue
                            pose=rigid(local3[ids],target[ids]);errors=np.linalg.norm(local3@pose[:3,:3].T+pose[:3,3]-target,axis=1)
                            keep=errors<.0035
                            if consensus is None or keep.sum()>consensus.sum():consensus=keep
                        if consensus is not None and consensus.sum()>=10 and consensus.mean()>=.5:
                            pose=rigid(local3[consensus],target[consensus]);delta=np.linalg.inv(prior)@pose
                            spread=np.linalg.svd(local3[consensus]-local3[consensus].mean(0),compute_uv=False)
                            error=np.linalg.norm(local3[consensus]@pose[:3,:3].T+pose[:3,3]-target[consensus],axis=1)
                            if (spread[1]>.008 and np.median(error)<.0025
                                    and np.linalg.norm(delta[:3,3])<.025 and Rotation.from_matrix(delta[:3,:3]).magnitude()<.35):
                                self.last_method='measured_top_RGBD_3D_registration' if rec['camera']=='top' else 'measured_RGBD_3D_registration'
                                self.last_registered_object_points=local3[consensus].copy()
                                return pose,int(consensus.sum())
                ok,rv,tv,inliers=cv2.solvePnPRansac(local,uv,k,None,iterationsCount=300,reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
                if not ok or inliers is None or len(inliers)<6:continue
                ii=inliers.ravel();rv,tv=cv2.solvePnPRefineLM(local[ii],uv[ii],k,None,rv,tv)
                pose=np.eye(4);pose[:3,:3]=cv2.Rodrigues(rv)[0];pose[:3,3]=tv.ravel();pose=t@pose
                delta=np.linalg.inv(prior)@pose
                reprojected,_=project(local[ii]@pose[:3,:3].T+pose[:3,3],rec)
                error=float(np.median(np.linalg.norm(reprojected-uv[ii],axis=1)))
                spread=np.linalg.svd(local[ii]-local[ii].mean(0),compute_uv=False)
                strong=(len(ii)>=10 and len(ii)>=.5*len(local) and np.linalg.norm(np.ptp(uv[ii],axis=0))>=80 and spread[1]>.008 and spread[2]>.0005 and error<1.5)
                # Single-camera PnP on a small/planar patch poorly constrains
                # depth. It may validate a nearby hand prior, not walk it by
                # centimetres each frame. Large corrections need 3D evidence.
                if np.linalg.norm(delta[:3,3])>(.03 if strong else .005) or Rotation.from_matrix(delta[:3,:3]).magnitude()>(.4 if strong else .08):continue
                if self.motion_guard:
                    from sensing.rgb_pose_guard import check_innovation
                    check=check_innovation(prior,pose);check.update(method='single_camera_RGB_PnP',camera=rec['camera'])
                    self.last_pose_checks.append(check)
                    if not check['accepted']:continue
                if best is None or len(inliers)>best[1]:
                    best=(pose,len(inliers));best_method='RGB_PnP_supported_3D_landmarks' if strong else 'RGB_PnP_validated_near_measured_hand_prior'
                    best_points=local[ii].copy()
        # Fit one object transform to independent calibrated camera rays. This
        # can observe slip that a single-view PnP depth estimate cannot resolve.
        if len(multiview)>=2:
            def unpack(x):
                pose=prior.copy();pose[:3,:3]=Rotation.from_rotvec(x[3:]).as_matrix()@prior[:3,:3];pose[:3,3]+=x[:3]
                return pose
            def residual(x,groups):
                pose=unpack(x);values=[]
                for rec,points,pixels in groups:
                    uv,z=project(points@pose[:3,:3].T+pose[:3,3],rec)
                    values.extend(((uv-pixels)/2.).ravel())
                return np.r_[values,x[:3]/.025,x[3:]/.35]
            fitted=least_squares(residual,np.zeros(6),args=(multiview,),bounds=([-0.035]*3+[-.4]*3,[.035]*3+[.4]*3),loss='huber',f_scale=2,max_nfev=70)
            pose=unpack(fitted.x);inliers=[]
            for rec,points,pixels in multiview:
                uv,z=project(points@pose[:3,:3].T+pose[:3,3],rec)
                keep=(np.linalg.norm(uv-pixels,axis=1)<3)&(z>.03)
                if keep.sum()>=4:inliers.append((rec,points[keep],pixels[keep]))
            if len(inliers)>=2 and sum(len(r[1]) for r in inliers)>=12:
                fitted=least_squares(residual,fitted.x,args=(inliers,),bounds=([-0.035]*3+[-.4]*3,[.035]*3+[.4]*3),loss='huber',f_scale=1.5,max_nfev=50)
                if np.median(np.abs(residual(fitted.x,inliers)[:-6]))<1.:
                    accepted=True
                    if self.motion_guard:
                        from sensing.rgb_pose_guard import check_innovation
                        check=check_innovation(prior,unpack(fitted.x));check.update(method='calibrated_multiview_RGB_registration')
                        self.last_pose_checks.append(check);accepted=check['accepted']
                        if not accepted and getattr(self,'allow_relocalization',False):
                            from sensing.rgb_pose_guard import check_multiview_relocalization
                            recovery=check_multiview_relocalization(prior,unpack(fitted.x),inliers,
                                {r['camera']:len(points) for r,points,_ in multiview})
                            recovery['method']='independently_grounded_multiview_RGB_relocalization'
                            self.last_pose_checks.append(recovery)
                            if recovery['accepted']:
                                self.last_method=recovery['method']
                                self.last_registered_object_points=np.concatenate([r[1] for r in inliers])
                                return unpack(fitted.x),sum(len(r[1]) for r in inliers)
                    if accepted:
                        self.last_method='calibrated_multiview_RGB_registration'
                        self.last_registered_object_points=np.concatenate([r[1] for r in inliers])
                        return unpack(fitted.x),sum(len(r[1]) for r in inliers)
        if best is not None:
            self.last_method=best_method
            if best_method=='RGB_PnP_supported_3D_landmarks':self.last_registered_object_points=best_points
        return best



def stationary_evidence(a,b,cache=None):
    from sensing.vision_geometry import transform
    cache={} if cache is None else cache
    ta=transform(a['camera_pos_xyz'],a['camera_quat_wxyz']);tb=transform(b['camera_pos_xyz'],b['camera_quat_wxyz'])
    translation=float(np.linalg.norm(ta[:3,3]-tb[:3,3]));angle=float(Rotation.from_matrix(ta[:3,:3].T@tb[:3,:3]).magnitude())
    result={'camera':a['camera'],'camera_translation_m':translation,'camera_rotation_rad':angle,'accepted':False}
    if translation>.0005 or angle>.002:return result
    sift=cv2.SIFT_create(nfeatures=2000,contrastThreshold=.01)
    def features(r):
        key=(r['rgb'],r['mask_npy'])
        if key in cache:return cache[key]
        image=cv2.imread(r['rgb'],cv2.IMREAD_GRAYSCALE);mask=np.load(r['mask_npy']).astype('uint8')*255
        cache[key]=sift.detectAndCompute(image,mask)
        return cache[key]
    ka,da=features(a);kb,db=features(b)
    if da is None or db is None or min(len(da),len(db))<2:return result
    matches=[m for m,n in cv2.BFMatcher().knnMatch(da,db,k=2) if m.distance<.7*n.distance]
    if len(matches)<20:return result
    motion=np.linalg.norm([np.array(ka[m.queryIdx].pt)-kb[m.trainIdx].pt for m in matches],axis=1)
    median,p90=map(float,np.quantile(motion,[.5,.9]))
    result.update(matches=len(matches),median_pixel_motion=median,p90_pixel_motion=p90,accepted=median<=.35 and p90<=.8)
    return result



def initialize_static_map(source,observations,output):
    """Relocalize selected held views using additional static pregrasp RGB.

    Keeps unregistered views unchanged and explicitly lists them. This is an
    offline proposal; a partial fit must not be treated as global registration.
    """
    import cv2,time,hashlib,json
    from pathlib import Path
    from sensing.vision_geometry import transform
    from sensing.rgb_pose_guard import fit_static_landmark_pose
    source=Path(source).resolve();observations=Path(observations).resolve();output=Path(output).resolve()
    protocol=json.loads((source/'protocol.json').read_text());records=protocol['records']
    if protocol.get('sensor_depth_used') is not False or protocol.get('GT_used_for_generation') is not False:
        raise ValueError('Static map requires RGB-only provenance')
    for record in records:
        if hashlib.sha256(Path(record['source_record']['rgb']).read_bytes()).hexdigest()!=record['rgb_sha256']:
            raise ValueError('Selected RGB changed since MVS input preparation')
    data=(observations/'observations.jsonl').read_bytes()
    if hashlib.sha256(data).hexdigest()!=protocol.get('source_observations_sha256'):
        raise ValueError('Static map observations differ from selected MVS source')
    stationarity=json.loads((observations/'stationarity.json').read_text())
    if stationarity.get('GT_used') is not False or stationarity.get('sensor_depth_used') is not False:
        raise ValueError('Unaudited static references')
    raw=[json.loads(l) for l in data.decode().splitlines() if l.strip()]
    for r in raw:
        if r.get('depth_npy') or r.get('mask_source')!='SAM2.1_RGB_prediction':
            raise ValueError('Static map rejects sensor depth and non-predicted masks')
    output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(4);cv2.setRNGSeed(41);start=time.monotonic()
    refs,extract,matches=build_static_rgb_map(raw)
    return refs,extract,matches,raw,records,protocol,data,start


def build_static_rgb_map(raw,max_views=None):
    """Triangulate a validated static RGB group; no MVS or asset prerequisite."""
    from sensing.vision_geometry import transform
    refs=[];initial_pose=None
    for r in sorted(raw,key=lambda r:(r['step'],r['camera'])):
        if r['phase']!='pregrasp' or r['object_pose_source']!='visual_static_reference_consensus':continue
        object_pose=transform(r['object_pos_xyz'],r['object_quat_wxyz'])
        if initial_pose is None:initial_pose=object_pose
        if not np.allclose(object_pose,initial_pose,atol=1e-8):continue
        t=np.linalg.inv(object_pose)@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
        if any(np.linalg.norm(t[:3,3]-x['T'][:3,3])<.003 and Rotation.from_matrix(t[:3,:3].T@x['T'][:3,:3]).magnitude()<np.radians(2) for x in refs):continue
        refs.append({'record':r,'T':t})
    if max_views is not None and len(refs)>max_views:
        refs=[refs[i] for i in np.linspace(0,len(refs)-1,max_views).round().astype(int)]
    sift=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.01);matcher=cv2.BFMatcher(cv2.NORM_L2)
    def K(k):
        fx,fy,cx,cy=k;return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    def extract(r):
        mask=np.load(r['mask_npy']).astype(bool);y,x=np.where(mask)
        if len(x)<40:return np.empty((0,2)),None
        x0=max(0,x.min()-24);y0=max(0,y.min()-24);x1=min(mask.shape[1],x.max()+25);y1=min(mask.shape[0],y.max()+25)
        image=cv2.imread(r['rgb'],0)[y0:y1,x0:x1];eroded=cv2.erode(mask[y0:y1,x0:x1].astype('uint8'),np.ones((3,3),np.uint8))*255
        kp,desc=sift.detectAndCompute(image,eroded);xy=np.array([k.pt for k in kp]).reshape(-1,2)+[x0,y0];return xy,desc
    def matches(da,db):
        if da is None or db is None or min(len(da),len(db))<2:return np.empty((0,2),int)
        a={m.queryIdx:m.trainIdx for pair in matcher.knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance};b={m.queryIdx:m.trainIdx for pair in matcher.knnMatch(db,da,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance};return np.array([(i,j) for i,j in a.items() if b.get(j)==i],int).reshape(-1,2)
    for r in refs:r['xy'],r['desc']=extract(r['record']);r['landmarks']={}
    for i,a in enumerate(refs):
        for b in refs[i+1:]:
            pair=matches(a['desc'],b['desc'])
            if len(pair)<8:continue
            ua=a['xy'][pair[:,0]];ub=b['xy'][pair[:,1]];ta=a['T'];tb=b['T'];ka=K(a['record']['intrinsics']);kb=K(b['record']['intrinsics'])
            h=cv2.triangulatePoints(ka@np.linalg.inv(ta)[:3],kb@np.linalg.inv(tb)[:3],ua.T,ub.T);xyz=(h[:3]/h[3]).T;ca=(xyz-ta[:3,3])@ta[:3,:3];cb=(xyz-tb[:3,3])@tb[:3,:3]
            va=ca@ka.T;va=va[:,:2]/va[:,2,None];vb=cb@kb.T;vb=vb[:,:2]/vb[:,2,None];error=np.maximum(np.linalg.norm(va-ua,axis=1),np.linalg.norm(vb-ub,axis=1));ra=xyz-ta[:3,3];rb=xyz-tb[:3,3];ra/=np.maximum(np.linalg.norm(ra,axis=1)[:,None],1e-12);rb/=np.maximum(np.linalg.norm(rb,axis=1)[:,None],1e-12);parallax=np.arccos(np.clip((ra*rb).sum(1),-1,1));uncertainty=(ca[:,2]/ka[0,0]+cb[:,2]/kb[0,0])/np.maximum(np.sin(parallax),1e-6)
            good=(error<1.)&(ca[:,2]>.03)&(cb[:,2]>.03)&(parallax>np.radians(3))&(uncertainty<.002)&(np.linalg.norm(xyz,axis=1)<.15)
            for indices,p,sigma in zip(pair[good],xyz[good],uncertainty[good]):
                for view,k in ((a,indices[0]),(b,indices[1])):view['landmarks'].setdefault(int(k),[]).append((p,sigma))
    for r in refs:
        filtered={}
        for key,values in r['landmarks'].items():
            p=np.array([v[0] for v in values]);center=np.median(p,axis=0)
            # At least two independent stereo partners, consistent at 2 mm.
            if len(p)>=2 and np.max(np.linalg.norm(p-center,axis=1))<=.002:filtered[key]=center
        r['landmarks']=filtered

    return refs,extract,matches


def bootstrap_episode_rgb_map(records,frame):
    """Build anchors solely from this episode's pre-contact RGB prefix.

    Two calibrated stationary cameras must verify each later packet against
    the FIRST packet. A rejected packet never establishes another gauge.
    """
    from sensing.rgb_pose_guard import check_innovation
    from sensing.vision_geometry import pose_fields
    check_innovation(frame,frame)
    if not records or any(r.get('phase')!='pregrasp' or r.get('depth_npy') or
            r.get('mask_source')!='SAM2.1_RGB_prediction' for r in records):
        raise ValueError('Episode map requires pre-contact RGB and predicted masks')
    groups={}
    for r in records:groups.setdefault(r['step'],{})[r['camera']]=r
    first_step=min(groups);first=groups[first_step];accepted=[first_step];audits=[];cache={}
    for step,group in sorted(groups.items()):
        if step==first_step:continue
        checks=[stationary_evidence(first[name],r,cache) for name,r in group.items() if name in first]
        valid=sum(c['accepted'] for c in checks)>=2
        audits.append({'step':step,'accepted':valid,'checks':checks})
        if valid:accepted.append(step)
    selected=[dict(r,**pose_fields(frame),object_pose_source='visual_static_reference_consensus')
        for step in accepted for r in groups[step].values()]
    report={'accepted':False,'source':'Current-episode pre-contact RGB only','GT_read':False,'sensor_depth_used':False,
        'initial_step':first_step,'cutoff_step':max(groups),'stationary_steps':accepted,'stationarity':audits,
        'prior_instance_map_used':False,'initial_object_frame':np.asarray(frame).tolist()}
    if len(accepted)<2:return None,{**report,'reason':'insufficient_verified_stationary_packets'}
    refs,extract,match=build_static_rgb_map(selected,max_views=24)
    points=np.array([p for r in refs for p in r['landmarks'].values()]).reshape(-1,3)
    count=len(np.unique(np.floor(points/.001).astype(int),axis=0))
    report.update(static_views=len(refs),distinct_metric_landmarks=count)
    if count<20:return None,{**report,'reason':'insufficient_metric_landmarks'}
    chain=RGBLandmarkChain(refs,extract,match,optimize_every=8,bridge_keyframes=16)
    return chain,{**report,'accepted':True,'reason':'current_episode_static_RGB_map_ready'}


class RGBLandmarkChain:
    """Bounded causal SIFT/LK chain in an externally validated metric RGB map.

    Initial references must share a fixed, calibrated, static object frame.
    Withheld reprojection tests reject weak proposals; grown map points remain
    correlated with accepted poses. This does not authorize hand-prior updates.
    """
    def __init__(self,references,extract,match,recent_views=24,*,optimize_every=0,bridge_keyframes=0):
        import copy
        if not references or recent_views<1:raise ValueError('Need static RGB references and a bounded view cache')
        self.refs=copy.deepcopy(references);self.static_count=len(self.refs)
        for i,r in enumerate(self.refs):r['id']=i
        self.extract=extract;self.match=match;self.recent_views=recent_views
        self.cache={};self.previous={};self.steps={};self.next_id=len(self.refs)
        self.static_step=max(r['record']['step'] for r in self.refs)
        self.optimize_every=int(optimize_every);self.accepted_frames=0;self.optimizations=[]
        self.bridge_limit=int(bridge_keyframes);self.bridges=[]
        # These landmarks, unlike subsequently triangulated points, never move.
        self.fixed_landmarks={(r['id'],k):p.copy() for r in self.refs for k,p in r['landmarks'].items()}

    def track_object_packet(self,records,world_prior):
        """Compare wrist-camera proposals before committing one map branch.

        A rejected or conflicting camera must not contaminate the shared map.
        Independent camera hypotheses share the same pre-packet anchor state.
        """
        import copy
        from sensing.vision_geometry import transform
        candidates=[];checks=[]
        # Bundle adjustment depends on the pre-packet map, not the camera.
        # Solve once on a provisional map; a rejected packet commits none of it.
        base=self
        new_steps=[r['step'] for r in records if r['camera'] in ('wrist_left','wrist_right')
                   and r['step']>max(self.static_step,self.steps.get(r['camera'],-1))]
        if new_steps and self.optimize_every and self.accepted_frames and self.accepted_frames%self.optimize_every==0:
            base=copy.deepcopy(self)
            optimization=base.optimize_map();optimization['before_step']=min(new_steps)
            base.optimizations.append(optimization);base.accepted_frames=0
        for record in records:
            if record['camera'] not in ('wrist_left','wrist_right'):continue
            branch=copy.deepcopy(base)
            camera=transform(record['camera_pos_xyz'],record['camera_quat_wxyz'])
            relative,audit=branch.track(record,np.linalg.inv(world_prior)@camera,revalidate=True)
            checks.append({'camera':record['camera'],**audit})
            if relative is not None:candidates.append((camera@np.linalg.inv(relative),audit,branch,record))
        agreement=[]
        for i,(a,_,_,ra) in enumerate(candidates):
            for b,_,_,rb in candidates[i+1:]:
                distance=float(np.linalg.norm(a[:3,3]-b[:3,3]))
                angle=float(np.degrees(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude()))
                agreement.append({'cameras':[ra['camera'],rb['camera']],
                    'translation_m':distance,'rotation_deg':angle,'accepted':distance<=.002 and angle<=1.5})
        if not candidates or any(not row['accepted'] for row in agreement):
            for r in records:
                self.steps[r['camera']]=max(self.steps.get(r['camera'],-1),r['step'])
                self.previous.pop(r['camera'],None)
            return None,{'accepted':False,'reason':'wrist_pose_disagreement' if candidates else 'no_registered_wrist',
                'per_camera':checks,'cross_camera_agreement':agreement,'map_updated':False}
        pose,audit,branch,record=min(candidates,key=lambda c:(c[1].get('after_p90_px',float('inf')),
                                                           -c[1].get('distinct_landmarks',0)))
        self.__dict__.update(branch.__dict__)
        for r in records:self.steps[r['camera']]=max(self.steps.get(r['camera'],-1),r['step'])
        return pose,{**audit,'selected_camera':record['camera'],'per_camera':checks,
            'cross_camera_agreement':agreement,'wrist_proposals':len(candidates),
            'scope':'Single accepted wrist hypothesis after cross-camera consistency; no averaging or double-counted map updates.'}

    def optimize_map(self):
        """Jointly fit recent SIFT tracks with the initial metric gauge fixed.

        LK pixels are deliberately excluded: their points are correlated copies,
        not additional independent landmarks. A disconnected recent component
        cannot define a new anchor. Whole-map updates are transactional.
        """
        from scipy.sparse import lil_matrix
        views=self.refs;by_id={r['id']:r for r in views};parent={}
        def find(a):
            parent.setdefault(a,a)
            while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
            return a
        for n,a in enumerate(views):
            for b in views[n+1:]:
                for i,j in self.pairs(a,b):
                    i,j=int(i),int(j)
                    if i not in a['landmarks'] or j not in b['landmarks']:continue
                    if np.linalg.norm(a['landmarks'][i]-b['landmarks'][j])>.004:continue
                    x,y=find((a['id'],i)),find((b['id'],j))
                    if x!=y:parent[y]=x
        groups={}
        for key in parent:groups.setdefault(find(key),[]).append(key)
        tracks=[]
        for keys in groups.values():
            if len(keys)<3 or len({i for i,k in keys})!=len(keys):continue
            fixed=[self.fixed_landmarks[key] for key in keys if key in self.fixed_landmarks]
            points=np.array(fixed or [by_id[i]['landmarks'][k] for i,k in keys]);point=np.median(points,axis=0)
            if np.max(np.linalg.norm(points-point,axis=1))>.002:continue
            # Fix one actual initial landmark, not the mean of movable points.
            tracks.append({'keys':sorted(keys),'point':fixed[0].copy() if fixed else point,'fixed':bool(fixed)})
        tracks.sort(key=lambda t:(not t['fixed'],-len(t['keys']),t['keys'][0]))
        tracks=tracks[:500]
        connected={r['id'] for r in views[:self.static_count]}
        while True:
            expanded=connected|{i for t in tracks if any(j in connected for j,k in t['keys']) for i,k in t['keys']}
            if expanded==connected:break
            connected=expanded
        variable=[r for r in views[self.static_count:] if r['id'] in connected]
        tracks=[t for t in tracks if all(i in connected for i,k in t['keys'])]
        report={'accepted':False,'fixed_initial_views':self.static_count,'fixed_landmarks':sum(t['fixed'] for t in tracks),
            'variable_views':len(variable),'tracks':len(tracks),'GT_read':False,'sensor_depth_used':False}
        if len(variable)<2 or report['fixed_landmarks']<12:
            report['reason']='insufficient_connection_to_initial_metric_anchors';return report
        vi={r['id']:n for n,r in enumerate(variable)};pi={n:k for k,n in enumerate(n for n,t in enumerate(tracks) if not t['fixed'])}
        base=np.array([r['T'] for r in views]);view_index={r['id']:n for n,r in enumerate(views)}
        points=np.array([t['point'] for t in tracks]);observed=[];heldout=[]
        for n,t in enumerate(tracks):
            # One observation in sufficiently long tracks is withheld from BA.
            mutable=[k for k,(i,j) in enumerate(t['keys']) if i in vi]
            hold=mutable[n%len(mutable)] if len(t['keys'])>=4 and mutable else -1
            for k,(i,j) in enumerate(t['keys']):
                item=(view_index[i],n,by_id[i]['xy'][j])
                (heldout if k==hold else observed).append(item)
        if len(heldout)<20:report['reason']='insufficient_withheld_observations';return report
        size=6*len(variable)+3*len(pi)
        def unpack(x):
            poses=base.copy();p=points.copy()
            for i,n in vi.items():
                pose=poses[view_index[i]];pose[:3,:3]=Rotation.from_rotvec(x[6*n+3:6*n+6]).as_matrix()@pose[:3,:3];pose[:3,3]+=x[6*n:6*n+3]
            for n,k in pi.items():p[n]+=x[6*len(variable)+3*k:6*len(variable)+3*k+3]
            return poses,p
        intrinsic=np.array([self.K(r['record']['intrinsics']) for r in views])
        def errors(x,rows):
            poses,p=unpack(x);ids=np.array([r[0] for r in rows]);pts=np.array([r[1] for r in rows]);uv=np.array([r[2] for r in rows])
            pc=np.einsum('ni,nij->nj',p[pts]-poses[ids,:3,3],poses[ids,:3,:3]);pred=np.einsum('nij,nj->ni',intrinsic[ids],pc)
            return pred[:,:2]/np.maximum(pred[:,2,None],1e-6)-uv
        sparse=lil_matrix((2*len(observed),size),dtype=int)
        for j,(view,n,uv) in enumerate(observed):
            i=views[view]['id']
            if i in vi:sparse[2*j:2*j+2,6*vi[i]:6*vi[i]+6]=1
            if n in pi:
                offset=6*len(variable)+3*pi[n];sparse[2*j:2*j+2,offset:offset+3]=1
        zero=np.zeros(size);before=np.linalg.norm(errors(zero,heldout),axis=1)
        limits=np.r_[np.tile([.01]*3+[.08]*3,len(variable)),np.full(3*len(pi),.004)]
        fit=least_squares(lambda x:errors(x,observed).ravel(),zero,jac_sparsity=sparse.tocsr(),bounds=(-limits,limits),
            loss='huber',f_scale=1.,max_nfev=25,ftol=1e-5,xtol=1e-5)
        after=np.linalg.norm(errors(fit.x,heldout),axis=1)
        poses,p=unpack(fit.x)
        # An improved aggregate cannot hide a deteriorating individual view.
        per_view=[]
        for i in set(r[0] for r in heldout):
            selected=np.array([r[0]==i for r in heldout])
            if selected.sum()>=8:per_view.append(float(np.quantile(after[selected],.9)-np.quantile(before[selected],.9)))
        accepted=bool(np.isfinite(fit.x).all() and np.median(after)<np.median(before) and np.quantile(after,.9)<=min(3.,np.quantile(before,.9))
            and max(per_view,default=0)<.25 and np.max(np.abs(fit.x)/limits)<.98)
        report.update(accepted=accepted,reason='withheld_checks_passed' if accepted else 'withheld_or_boundary_check_failed',
            before_median_px=float(np.median(before)),after_median_px=float(np.median(after)),before_p90_px=float(np.quantile(before,.9)),
            after_p90_px=float(np.quantile(after,.9)),heldout=len(heldout),evaluations=fit.nfev,
            gauge='Initial calibrated camera poses and initial triangulated landmarks fixed; intrinsics fixed.',
            scope='Withheld optimization residuals, not independent physical pose accuracy.')
        if accepted:
            for r,T in zip(views,poses):r['T']=T
            for n,t in enumerate(tracks):
                for i,k in t['keys']:
                    if (i,k) not in self.fixed_landmarks:by_id[i]['landmarks'][k]=p[n].copy()
            self.previous.clear()  # Flow carries old coordinates; reseed after BA.
        return report

    @staticmethod
    def K(intrinsics):
        fx,fy,cx,cy=intrinsics;return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])

    def pairs(self,a,b):
        key=(a['id'],b['id'])
        if key in self.cache:return self.cache[key]
        if key[::-1] in self.cache:return self.cache[key[::-1]][:,::-1]
        pair=self.match(a['desc'],b['desc']);self.cache[key]=pair;return pair

    @staticmethod
    def inside(pixels,mask):
        xy=np.rint(np.nan_to_num(pixels)).astype(int);h,w=mask.shape
        good=np.isfinite(pixels).all(1)&(xy[:,0]>=1)&(xy[:,0]<w-1)&(xy[:,1]>=1)&(xy[:,1]<h-1)
        ids=np.flatnonzero(good);good[ids]&=mask[xy[ids,1],xy[ids,0]]>0;return good

    def grow(self,query):
        pending={};views=self.refs+[query]
        for a in self.refs:
            b=query;pair=self.pairs(a,b)
            if len(pair)<8:continue
            ua=a['xy'][pair[:,0]];ub=b['xy'][pair[:,1]];ta=a['T'];tb=b['T']
            ka=self.K(a['record']['intrinsics']);kb=self.K(b['record']['intrinsics'])
            h=cv2.triangulatePoints(ka@np.linalg.inv(ta)[:3],kb@np.linalg.inv(tb)[:3],ua.T,ub.T)
            with np.errstate(invalid='ignore',divide='ignore'):xyz=(h[:3]/h[3]).T
            ca=(xyz-ta[:3,3])@ta[:3,:3];cb=(xyz-tb[:3,3])@tb[:3,:3];va=ca@ka.T;vb=cb@kb.T
            with np.errstate(invalid='ignore',divide='ignore'):va=va[:,:2]/va[:,2,None];vb=vb[:,:2]/vb[:,2,None]
            error=np.maximum(np.linalg.norm(va-ua,axis=1),np.linalg.norm(vb-ub,axis=1))
            ra=xyz-ta[:3,3];rb=xyz-tb[:3,3]
            ra/=np.maximum(np.linalg.norm(ra,axis=1)[:,None],1e-12);rb/=np.maximum(np.linalg.norm(rb,axis=1)[:,None],1e-12)
            parallax=np.arccos(np.clip((ra*rb).sum(1),-1,1))
            sigma=(ca[:,2]/ka[0,0]+cb[:,2]/kb[0,0])/np.maximum(np.sin(parallax),1e-6)
            good=np.isfinite(xyz).all(1)&(error<1)&(ca[:,2]>.03)&(cb[:,2]>.03)&(parallax>np.radians(3))&(sigma<.002)&(np.linalg.norm(xyz,axis=1)<.15)
            for indices,point in zip(pair[good],xyz[good]):
                for view,key,partner in ((a,int(indices[0]),b),(b,int(indices[1]),a)):
                    pending.setdefault((view['id'],key),{})[partner['id']]=point
        for view in views:
            for (index,key),partners in pending.items():
                if index!=view['id'] or key in view['landmarks'] or len(partners)<2:continue
                points=np.array(list(partners.values()));center=np.median(points,axis=0)
                if np.max(np.linalg.norm(points-center,axis=1))<=.002:view['landmarks'][key]=center
        self.refs.append(query)
        if self.bridge_limit and len(self.bridges)<self.bridge_limit:
            previous=self.bridges[-1] if self.bridges else None
            if previous is None or (np.linalg.norm(query['T'][:3,3]-previous['T'][:3,3])>.015
                    or Rotation.from_matrix(query['T'][:3,:3].T@previous['T'][:3,:3]).magnitude()>np.radians(5)):
                self.bridges.append(query)
        recent=self.refs[self.static_count:][-self.recent_views:]
        keep={r['id']:r for r in self.bridges+recent}
        self.refs=self.refs[:self.static_count]+sorted(keep.values(),key=lambda r:r['id'])
        retained={v['id'] for v in self.refs}
        self.cache={k:v for k,v in self.cache.items() if set(k)<=retained}

    def track(self,record,prior,*,revalidate=False):
        from scipy.spatial import cKDTree
        from sensing.rgb_pose_guard import fit_static_landmark_pose
        name=record['camera'];step=record['step']
        repeated=step==self.steps.get(name,-1) and revalidate
        if step<=self.static_step or step<self.steps.get(name,-1) or (step==self.steps.get(name,-1) and not repeated):
            raise ValueError('RGB chain requires strictly causal frames after static acquisition')
        if record.get('depth_npy') or record.get('mask_source')!='SAM2.1_RGB_prediction':raise ValueError('Only RGB and predicted masks enter the RGB chain')
        self.steps[name]=step
        if not repeated and self.optimize_every and self.accepted_frames and self.accepted_frames%self.optimize_every==0:
            optimization=self.optimize_map();optimization['before_step']=step;self.optimizations.append(optimization)
            self.accepted_frames=0
        xy,desc=self.extract(record);gray=cv2.imread(record['rgb'],0)
        mask=cv2.erode(np.load(record['mask_npy']).astype('uint8'),np.ones((3,3),np.uint8))
        if gray is None or gray.shape!=mask.shape:raise ValueError('RGB chain image and mask dimensions differ')
        q={'id':self.next_id,'record':record,'xy':xy,'desc':desc,'T':np.asarray(prior),'landmarks':{}}
        self.next_id+=1;links={}
        for ref in self.refs:
            if repeated and ref['record']['step']>=step:continue
            for i,j in self.pairs(ref,q):
                if int(i) in ref['landmarks']:links.setdefault(int(j),[]).append(ref['landmarks'][int(i)])
        valid={k:np.median(v,axis=0) for k,v in links.items() if np.max(np.linalg.norm(v-np.median(v,axis=0),axis=1))<=.002}
        points=np.array(list(valid.values())).reshape(-1,3);pixels=np.array([xy[k] for k in valid]).reshape(-1,2)
        sift_points=len(points);flow_points=0;previous=None if repeated else self.previous.get(name)
        if previous is not None and len(previous['points']):
            a=np.float32(previous['pixels']).reshape(-1,1,2)
            b,ok,err=cv2.calcOpticalFlowPyrLK(previous['gray'],gray,a,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
            if b is not None:
                back,ok2,_=cv2.calcOpticalFlowPyrLK(gray,previous['gray'],b,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
                if back is not None:
                    good=ok.ravel().astype(bool)&ok2.ravel().astype(bool)&(err.ravel()<20)&(np.linalg.norm(a-back,axis=(1,2))<.5)&self.inside(b.reshape(-1,2),mask)
                    flowed=b.reshape(-1,2)[good]
                    keep=cKDTree(pixels).query(flowed)[0]>2 if len(points) else np.ones(len(flowed),bool)
                    flow_points=int(keep.sum());points=np.concatenate((points,previous['points'][good][keep]));pixels=np.concatenate((pixels,flowed[keep]))
        candidate,audit=fit_static_landmark_pose(points,pixels,record['intrinsics'],prior,accept_supported_prior=True)
        if candidate is not None and not repeated:
            self.accepted_frames+=1
            q['T']=candidate;K=self.K(record['intrinsics'])
            if valid:
                keys=list(valid);p=np.array(list(valid.values()));cam=(p-candidate[:3,3])@candidate[:3,:3];uv=cam@K.T;uv=uv[:,:2]/uv[:,2,None]
                q['landmarks']={key:valid[key] for key,good in zip(keys,np.linalg.norm(uv-np.array([xy[k] for k in keys]),axis=1)<2) if good}
            self.grow(q)
            pc=(points-candidate[:3,3])@candidate[:3,:3];proj=pc@K.T;proj=proj[:,:2]/proj[:,2,None]
            kept=(pc[:,2]>.03)&(np.linalg.norm(proj-pixels,axis=1)<2)
            p2=np.array(list(q['landmarks'].values())).reshape(-1,3);u2=np.array([q['xy'][k] for k in q['landmarks']]).reshape(-1,2)
            tracked_points=np.concatenate((points[kept],p2));tracked_pixels=np.concatenate((pixels[kept],u2))
            # Bound optical-flow work even in long sequences with repeated
            # descriptor/flow evidence. This cap is above the measured probes.
            if len(tracked_points)>8000:
                ids=np.linspace(0,len(tracked_points)-1,8000).round().astype(int)
                tracked_points=tracked_points[ids];tracked_pixels=tracked_pixels[ids]
            self.previous[name]={'gray':gray,'points':tracked_points,'pixels':tracked_pixels}
        elif not repeated:
            self.previous.pop(name,None)
            self.cache={k:v for k,v in self.cache.items() if q['id'] not in k}
        if repeated:self.cache={k:v for k,v in self.cache.items() if q['id'] not in k}
        audit.update(SIFT_landmarks=sift_points,flow_landmarks=flow_points,retained_views=len(self.refs),
            same_timestamp_revalidation=repeated,map_updated=candidate is not None and not repeated,
            scope='Causal RGB chain with withheld reprojection; derived landmarks have correlated pose uncertainty. Not absolute accuracy or hand-prior authorization.')
        return candidate,audit
