"""Explicit table-supported cuboid hypothesis fit to calibrated RGB silhouettes.

No category name, source asset, depth or object-truth pose is accepted. A cuboid
is a shape prior, not a measured dense surface or a hidden-face certificate.
"""
import hashlib
from pathlib import Path
import cv2,numpy as np,trimesh
from scipy.optimize import minimize
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from sensing.vision_geometry import transform,ray_on_plane


def fit_cuboid(records,masks,table_z=.75):
    views=[];used=[];eyes=[]
    for rec,mask in zip(records,masks):
        mask=np.asarray(mask,dtype=bool)
        if rec.get('depth_npy'):raise ValueError('Cuboid fit refuses sensor depth')
        if mask.sum()<80 or any((mask[0].any(),mask[-1].any(),mask[:,0].any(),mask[:,-1].any())):continue
        t=transform(rec['camera_pos_xyz'],rec['camera_quat_wxyz'])
        if any(np.linalg.norm(t[:3,3]-eye)<.003 for eye in eyes):continue
        eyes.append(t[:3,3]);used.append(rec)
        y,x=np.where(mask);h,w=mask.shape;x0=max(0,int(x.min())-12);y0=max(0,int(y.min())-12);x1=min(w,int(x.max())+13);y1=min(h,int(y.max())+13)
        crop=mask[y0:y1,x0:x1];k=np.asarray(rec['intrinsics'],float).copy();k[2:]-=[x0,y0]
        scale=min(1.,512/max(crop.shape))
        if scale<1:
            size=np.maximum(1,np.rint(np.array(crop.shape[::-1])*scale)).astype(int);actual=size/np.array(crop.shape[::-1]);crop=cv2.resize(crop.astype(np.uint8),tuple(size),interpolation=cv2.INTER_NEAREST)>0;k*=np.r_[actual,actual]
        views.append((crop,k,t))
    if len(views)<3:raise ValueError('Cuboid hypothesis needs three distinct clean calibrated views')
    anchor=next((i for i,r in enumerate(used) if r['camera']=='top'),None)
    if anchor is None:raise ValueError('Table-supported cuboid bootstrap requires top RGB')
    original=next(m for r,m in zip(records,masks) if r is used[anchor]);y,x=np.where(original)
    support=ray_on_plane(used[anchor],np.c_[x,y],table_z);lo=support[:,:2].min(0);hi=support[:,:2].max(0);center=(lo+hi)/2;extent=np.maximum(hi-lo,.005)
    direction=np.array(eyes)-np.r_[center,table_z];direction/=np.linalg.norm(direction,axis=1)[:,None]
    separation=float(np.degrees(np.arccos(np.clip((direction@direction.T).min(),-1,1))))
    if separation<25:raise ValueError('Cuboid views lack angular diversity')
    corners=np.array([[x,y,z] for x in [-.5,.5] for y in [-.5,.5] for z in [-.5,.5]])
    def vertices(p):
        rotation=Rotation.from_euler('z',p[5],degrees=True).as_matrix()
        return (corners*(np.array(p[2:5])*.01))@rotation.T+[p[0]*.01,p[1]*.01,table_z+p[4]*.005]
    def scores(p):
        v=vertices(p);values=[]
        for mask,k,t in views:
            pc=(v-t[:3,3])@t[:3,:3]
            if np.any(pc[:,2]<=.005):return [0.]*len(views)
            uv=pc[:,:2]/pc[:,2,None]*k[:2]+k[2:];polygon=cv2.convexHull(np.rint(uv*256).astype(np.int32));pred=np.zeros(mask.shape,np.uint8);cv2.fillConvexPoly(pred,polygon,1,shift=8);pred=pred>0
            values.append(float((mask&pred).sum()/max(1,(mask|pred).sum())))
        return values
    span=float(max(extent));bounds=[((center[i]-span)*100,(center[i]+span)*100) for i in range(2)]+[(max(.002,float(min(extent))*.2)*100,min(.25,span*3)*100)]*3+[(-90,90)]
    boundaries=[]
    for mask,k,t in views:
        edge=mask&~cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
        yy,xx=np.where(edge);xy=np.c_[xx,yy].astype(float)
        xy=xy[np.linspace(0,len(xy)-1,min(160,len(xy))).astype(int)]
        distance=cv2.distanceTransform((~edge).astype(np.uint8),cv2.DIST_L2,5)
        boundaries.append((xy,distance))
    def objective(p):
        v=vertices(p);errors=[]
        for (mask,k,t),(boundary,distance) in zip(views,boundaries):
            pc=(v-t[:3,3])@t[:3,:3]
            if np.any(pc[:,2]<=.005):return 1e6
            uv=pc[:,:2]/pc[:,2,None]*k[:2]+k[2:];poly=cv2.convexHull(uv.astype(np.float32)).reshape(-1,2).astype(float)
            end=np.roll(poly,-1,axis=0);vector=end-poly;length=np.linalg.norm(vector,axis=1);cumulative=np.r_[0,np.cumsum(length)]
            samples=np.linspace(0,cumulative[-1],160,endpoint=False);index=np.searchsorted(cumulative[1:],samples,side='right');fraction=(samples-cumulative[index])/np.maximum(length[index],1e-9)
            contour=poly[index]+fraction[:,None]*vector[index]
            forward=map_coordinates(distance,[contour[:,1],contour[:,0]],order=1,mode='constant',cval=float(max(mask.shape)))
            delta=boundary[:,None]-poly[None];along=np.clip(np.sum(delta*vector[None],axis=2)/np.maximum(length**2,1e-9),0,1)
            backward=np.linalg.norm(delta-along[:,:,None]*vector[None],axis=2).min(axis=1)
            errors.append(float(np.mean(forward**2)+np.mean(backward**2))/max(mask.shape)**2)
        return float(np.mean(errors))
    candidates=[]
    for yaw in (0.,45.,-45.):
        start=[*list(center*100),*list(extent*100),float(min(extent))*100,yaw]
        fit=minimize(objective,start,method='Powell',bounds=bounds,options={'maxiter':35,'maxfev':4000,'xtol':1e-5,'ftol':1e-7})
        candidates.append(fit)
    best=min(candidates,key=lambda r:r.fun);ious=scores(best.x);v=vertices(best.x)
    mesh=trimesh.creation.box(extents=best.x[2:5]*.01);rotation=Rotation.from_euler('z',best.x[5],degrees=True).as_matrix();c=np.r_[best.x[:2]*.01,table_z+best.x[4]*.005];mesh.vertices=mesh.vertices@rotation.T+c
    report={'method':'RGB_calibrated_table_supported_cuboid_prior','accepted':bool(min(ious)>=.96 and np.mean(ious)>=.975),
        'center_world_m':c.tolist(),'extents_local_m':(best.x[2:5]*.01).tolist(),'rotation_local_to_world':rotation.tolist(),'bounds_world_m':[v.min(0).tolist(),v.max(0).tolist()],
        'silhouette_iou_by_view':ious,'maximum_camera_separation_deg':separation,'optimizer':'Powell symmetric continuous silhouette-boundary distance, three fixed yaw starts, fixed cameras and table','table_z_m':table_z,
        'input_views':[{'step':r.get('step'),'camera':r['camera'],'rgb_sha256':hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest()} for r in used],
        'GT_used':False,'sensor_depth_used':False,'dense_surface_measurement':False,
        'limitations':'Explicit rigid cuboid prior supported by visible silhouettes. Small features and hidden cavities are unresolved; unseen faces require exploration.'}
    return mesh,report
