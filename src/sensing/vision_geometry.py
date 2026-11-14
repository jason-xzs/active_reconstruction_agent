"""Geometry from calibrated images and measured kinematics, never object GT."""
import cv2
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares


def resize_intrinsics(intrinsics,source_size,target_size,crop_origin=(0,0)):
    """PIL/OpenCV resize of integer-centred pixels, including crop translation."""
    k=np.asarray(intrinsics,float);source=np.asarray(source_size,float);target=np.asarray(target_size,float)
    origin=np.asarray(crop_origin,float)
    if k.shape!=(4,) or source.shape!=(2,) or target.shape!=(2,) or origin.shape!=(2,):raise ValueError('Invalid resize calibration shapes')
    if not np.isfinite(np.r_[k,source,target,origin]).all() or np.any(np.r_[k[:2],source,target]<=0):raise ValueError('Invalid resize calibration values')
    scale=target/source
    return np.r_[k[:2]*scale,(k[2:]-origin+.5)*scale-.5].tolist()


def native_pixel_noise_scale(view):
    """Upsampling cannot create additional independent pixel measurements.

    Without provenance return the legacy display-pixel model, marked unknown
    by the measurement caller. Camera/pose uncertainty is still not included.
    """
    scale=view.get('resize_scale_xy')
    if scale is None and view.get('raw_context_crop') is not None:
        box=np.asarray(view['raw_context_crop'],float)
        if box.shape!=(4,):raise ValueError('Invalid raw crop')
        scale=np.array([view['width'],view['height']])/(box[2:]-box[:2])
    if scale is None:return np.ones(2),False
    scale=np.asarray(scale,float)
    if scale.shape!=(2,) or not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError('Invalid native pixel scale')
    return np.maximum(1.,scale),True


def transform(position,quaternion):
    t=np.eye(4);t[:3,3]=position
    t[:3,:3]=Rotation.from_quat(np.asarray(quaternion)[[1,2,3,0]]).as_matrix()
    return t


def pose_fields(t):
    q=Rotation.from_matrix(t[:3,:3]).as_quat()[[3,0,1,2]]
    return {'object_pos_xyz':t[:3,3].tolist(),'object_quat_wxyz':q.tolist()}


def camera(rec):
    t=transform(rec['camera_pos_xyz'],rec['camera_quat_wxyz'])
    fx,fy,cx,cy=rec['intrinsics'];k=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    return t,k


def project(points,rec):
    t,k=camera(rec);pc=(points-t[:3,3])@t[:3,:3]
    uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-8)*[k[0,0],k[1,1]]+[k[0,2],k[1,2]]
    return uv,pc[:,2]


def ray_on_plane(rec,pixels,z=.75):
    t,k=camera(rec);r=np.c_[pixels,np.ones(len(pixels))]@np.linalg.inv(k).T@t[:3,:3].T
    return t[:3,3]+r*((z-t[2,3])/r[:,2])[:,None]


def unproject(rec,depth,mask):
    y,x=np.where(mask & np.isfinite(depth) & (depth>.03));z=depth[y,x]
    t,k=camera(rec);p=np.c_[(x-k[0,2])*z/k[0,0],(y-k[1,2])*z/k[1,1],z]
    return p@t[:3,:3].T+t[:3,3]


def mask_box_support(mask,box):
    """Fraction inside a 20%-expanded RGB prompt box; no geometric truth.

    This detects a segmentation expanding into distant background. It is an
    agreement check, not a guarantee that either prediction found the object.
    """
    box=np.asarray(box,float);h,w=mask.shape
    margin=np.maximum((box[2:]-box[:2])*.2,4.)
    lo=np.clip(np.floor(box[:2]-margin),[0,0],[w,h]).astype(int)
    hi=np.clip(np.ceil(box[2:]+margin),[0,0],[w,h]).astype(int)
    return float(mask[lo[1]:hi[1],lo[0]:hi[0]].sum()/max(1,mask.sum()))


def initial_envelope(records,masks,depths,voxel=.002,sparse_world=None):
    """Metric visual hull with calibrated table support, optional TOP depth.

    Requires >=2 genuine silhouettes. The table plane is environment calibration,
    not object pose/size. Silhouettes bound volume; they do not observe concavities.
    """
    # A robot-occluded mask can provide feature correspondences, but must not
    # carve away hidden target volume as though it were a complete silhouette.
    valid=[i for i,m in enumerate(masks) if not records[i].get('occluded_by_robot',False)
           and m.sum()>40 and not any((m[0].any(),m[-1].any(),m[:,0].any(),m[:,-1].any()))]
    if len(valid)<2:raise ValueError('Need two visible calibrated RGB views before metric grasp')
    top=next((i for i in valid if records[i]['camera']=='top'),valid[0])
    y,x=np.where(masks[top]);pixels=np.c_[x,y]
    support=ray_on_plane(records[top],pixels)
    lo=np.r_[support[:,:2].min(0)-.035,.751];hi=np.r_[support[:,:2].max(0)+.035,.98]
    if depths[top] is not None:
        p=unproject(records[top],depths[top],masks[top])
        if len(p)>20:lo[:2]=p[:,:2].min(0)-.025;hi[:2]=p[:,:2].max(0)+.025;hi[2]=p[:,2].max()+.004
    elif sparse_world is not None and len(sparse_world):
        # Stereo surface samples constrain height that two silhouettes alone
        # cannot determine (their visual hull can have a long hidden spike).
        upper=float(np.quantile(np.asarray(sparse_world)[:,2],.95))
        hi[2]=min(hi[2],upper+.008)
    axes=[np.arange(a,b,voxel) for a,b in zip(lo,hi)]
    shape=tuple(len(a) for a in axes);points=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
    inside=np.ones(len(points),bool)
    for i in valid:
        uv,z=project(points,records[i]);xy=np.rint(uv).astype(int);h,w=masks[i].shape
        hit=(z>0)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        idx=np.where(hit)[0];mask=binary_dilation(masks[i],iterations=1)
        hit[idx]&=mask[xy[idx,1],xy[idx,0]]
        if depths[i] is not None:
            d=depths[i][xy[idx,1],xy[idx,0]]
            hit[idx]&=(~np.isfinite(d))|(d<=0)|(z[idx]>=d-.003)
        inside&=hit
    if inside.sum()<30:raise ValueError('Insufficient consistent calibrated silhouette volume')
    volume=inside.reshape(shape);surface=volume & ~binary_erosion(volume)
    cloud=points[surface.ravel()];bbox=np.array([cloud.min(0),cloud.max(0)])
    origin=bbox.mean(0);grasp=origin.copy()
    # Grasp API is measured visible upper surface, not volume centroid.
    grasp[2]=bbox[1,2] if depths[top] is not None else min(bbox[1,2],upper+.002) if sparse_world is not None and len(sparse_world) else bbox[1,2]
    return cloud,origin,grasp,{'method':'calibrated_RGB_visual_hull_with_table_support','voxel_m':voxel,
        'views':len(valid),'measured_depth_views':sum(d is not None for d in depths),
        'bounds_world_m':bbox.tolist(),'estimated_extents_m':(bbox[1]-bbox[0]).tolist(),
        'limitations':'Silhouette envelope; unseen concavities and occluded geometry remain unknown.'}


def image_features(rgb,mask):
    sift=cv2.SIFT_create(nfeatures=1200,contrastThreshold=.012,edgeThreshold=12)
    k,d=sift.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),mask.astype(np.uint8)*255)
    return np.array([p.pt for p in k]).reshape(-1,2),d


def matches(a,b):
    if a is None or b is None or min(len(a),len(b))<2:return []
    pairs=cv2.BFMatcher().knnMatch(a,b,k=2)
    return [(m.queryIdx,m.trainIdx) for m,n in pairs if m.distance<.73*n.distance]


def stereo_features(records,features,object_pose):
    pts=[];descriptors=[]
    for a in range(len(records)):
        for b in range(a+1,len(records)):
            ia,da=features[a];ib,db=features[b];pairs=matches(da,db)
            if len(pairs)<3:continue
            ai,bi=np.array(pairs).T
            ta,ka=camera(records[a]);tb,kb=camera(records[b])
            if np.linalg.norm(ta[:3,3]-tb[:3,3])<.025:continue
            pa=ka@np.linalg.inv(ta)[:3];pb=kb@np.linalg.inv(tb)[:3]
            h=cv2.triangulatePoints(pa,pb,ia[ai].T,ib[bi].T);world=(h[:3]/h[3]).T
            ua,za=project(world,records[a]);ub,zb=project(world,records[b])
            good=(za>.03)&(zb>.03)&(np.linalg.norm(ua-ia[ai],axis=1)<2)&(np.linalg.norm(ub-ib[bi],axis=1)<2)
            good&=np.linalg.norm(world-object_pose[:3,3],axis=1)<.16
            local=(world[good]-object_pose[:3,3])@object_pose[:3,:3]
            pts.extend(local);descriptors.extend(da[ai[good]])
    return np.array(pts).reshape(-1,3),np.array(descriptors,dtype=np.float32).reshape(-1,128)


def feature_pose(records,features,map_points,map_descriptors,prior):
    best=None
    if len(map_points)<6:return None
    for r,(pixels,desc) in zip(records,features):
        pairs=matches(map_descriptors,desc)
        if len(pairs)<6:continue
        a,b=np.array(pairs).T
        # Repeated views can add descriptors for the same landmark. They do
        # not constitute independent PnP constraints or increase confidence.
        _,unique=np.unique(np.round(map_points[a]/.0005),axis=0,return_index=True)
        a=a[unique];b=b[unique]
        _,unique=np.unique(np.round(pixels[b]),axis=0,return_index=True)
        a=a[unique];b=b[unique]
        if len(a)<6:continue
        t,k=camera(r)
        ok,rv,tv,inliers=cv2.solvePnPRansac(map_points[a],pixels[b],k,None,iterationsCount=200,reprojectionError=3.0,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers)<6:continue
        estimate=np.eye(4);estimate[:3,:3]=cv2.Rodrigues(rv)[0];estimate[:3,3]=tv.ravel();estimate=t@estimate
        delta=np.linalg.inv(prior)@estimate
        if np.linalg.norm(delta[:3,3])>.005 or Rotation.from_matrix(delta[:3,:3]).magnitude()>.08:continue
        if best is None or len(inliers)>best[1]:best=(estimate,len(inliers))
    return best


def feature_translation(records,features,depths,map_points,map_descriptors,prior):
    """Visually correct translation when texture cannot constrain all 6 DoF.

    Rotation explicitly remains the measured-hand prior, never reported as an
    independently observed orientation. Top depth, if available, is measured.
    """
    correspondences=[];metric=[]
    for i,(rec,(pixels,desc),depth) in enumerate(zip(records,features,depths)):
        used_points=set();used_pixels=set()
        for a,b in matches(map_descriptors,desc):
            point_id=tuple(np.round(map_points[a]/.0005).astype(int));pixel_id=tuple(np.round(pixels[b]).astype(int))
            if point_id in used_points or pixel_id in used_pixels:continue
            used_points.add(point_id);used_pixels.add(pixel_id)
            predicted=map_points[a]@prior[:3,:3].T+prior[:3,3]
            uv,z=project(predicted[None],rec)
            if np.linalg.norm(uv[0]-pixels[b])>45:continue
            correspondences.append((i,map_points[a],pixels[b]))
            if depth is not None:
                x,y=np.rint(pixels[b]).astype(int);d=depth[y,x]
                if np.isfinite(d) and d>.03:
                    t,k=camera(rec);pc=np.array([(x-k[0,2])*d/k[0,0],(y-k[1,2])*d/k[1,1],d])
                    metric.append(pc@t[:3,:3].T+t[:3,3]-predicted)
    if len(metric)>=6:
        vectors=np.asarray(metric);correction=np.median(vectors,axis=0)
        keep=np.linalg.norm(vectors-correction,axis=1)<.0035
        if keep.sum()>=6 and keep.mean()>=.6 and np.linalg.norm(correction)<.015:
            correction=np.median(vectors[keep],axis=0)
            t=prior.copy();t[:3,3]+=correction
            return t,{'method':'RGB_feature_and_measured_top_depth_translation','matches':int(keep.sum()),'rotation':'measured_hand_prior'}
    from collections import Counter
    camera_counts=Counter(r[0] for r in correspondences)
    if len(correspondences)<8 or sum(n>=4 for n in camera_counts.values())<2:return None
    def residual(delta):
        values=[]
        for i,point,pixel in correspondences:
            uv,_=project((point@prior[:3,:3].T+prior[:3,3]+delta)[None],records[i])
            values.extend(uv[0]-pixel)
        return np.r_[values,delta/.02]
    fit=least_squares(residual,np.zeros(3),bounds=(-.025,.025),loss='huber',f_scale=3,max_nfev=40)
    error=np.median(np.linalg.norm(residual(fit.x)[:-3].reshape(-1,2),axis=1))
    if error>3:return None
    t=prior.copy();t[:3,3]+=fit.x
    return t,{'method':'calibrated_multiview_RGB_feature_translation','matches':len(correspondences),'median_reprojection_px':float(error),'rotation':'measured_hand_prior'}


def pose_visibility(points,pose,records,masks):
    world=points@pose[:3,:3].T+pose[:3,3];rows=[]
    for rec,mask in zip(records,masks):
        if mask.sum()<40:continue
        uv,z=project(world,rec);xy=np.rint(uv).astype(int);h,w=mask.shape
        valid=(z>0)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        predicted=np.zeros(mask.shape,np.uint8);predicted[xy[valid,1],xy[valid,0]]=255
        contours,_=cv2.findContours(predicted,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            hull=cv2.convexHull(np.concatenate(contours));cv2.fillConvexPoly(predicted,hull,255)
        predicted=cv2.dilate(predicted,np.ones((9,9),np.uint8))>0
        support=float((mask&predicted).sum()/mask.sum())
        rows.append({'camera':rec['camera'],'observed_mask_explained_fraction':support,'pixels':int(mask.sum())})
    return rows
