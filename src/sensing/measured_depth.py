"""Measured RGB-D surfaces and bounded registration, without target CAD/pose.

Depth is camera-Z in metres, aligned to RGB. Initial points fix the map gauge;
accepted subsequent observations may add points but never move that anchor.
"""
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sensing.vision_geometry import camera


def depth_allowed(mode,camera_id):
    if mode not in ('rgb','top_rgbd','rgbd'):raise ValueError('Unknown sensor mode')
    return mode=='rgbd' or (mode=='top_rgbd' and camera_id=='top')


def stationary_top_evidence(first,current):
    """Verify a pre-contact static bootstrap with the unchanged fixed sensor.

    This is a stationary-workspace assumption supported by silhouette and
    depth consistency, not six-DoF registration of a held object.
    """
    report=dict(accepted=False,method='measured_static_RGBD_bootstrap',GT_used=False,
                sensor_depth_used=True,scope='Pre-contact fixed-camera consistency; never authorizes held-object tracking')
    def top(packet):
        records,_,masks,_,depths=packet
        indices=[i for i,r in enumerate(records) if r['camera']=='top' and depths[i] is not None]
        if len(indices)!=1:return None
        i=indices[0];return records[i],np.asarray(masks[i],bool),np.asarray(depths[i])
    a,b=top(first),top(current)
    if a is None or b is None:return dict(report,reason='missing_unique_fixed_depth_view')
    ra,ma,da=a;rb,mb,db=b
    ta,ka=camera(ra);tb,kb=camera(rb)
    if ma.shape!=mb.shape or da.shape!=ma.shape or db.shape!=mb.shape or not np.allclose(ta,tb,atol=1e-7,rtol=0) or not np.allclose(ka,kb,atol=1e-7,rtol=0):
        return dict(report,reason='fixed_camera_calibration_changed')
    valid=ma&mb&np.isfinite(da)&np.isfinite(db)&(da>.03)&(db>.03)
    iou=float((ma&mb).sum()/max(1,(ma|mb).sum()))
    residual=float(np.quantile(np.abs(da[valid]-db[valid]),.95)) if valid.sum()>=80 else None
    accepted=bool(valid.sum()>=80 and iou>=.98 and residual<=.0005)
    return dict(report,accepted=accepted,reason='stationary_bootstrap_verified' if accepted else 'fixed_view_changed',
                mask_iou=iou,depth_difference_p95_m=residual,correspondences=int(valid.sum()))


def measurement_pose_allowed(record):
    source=record.get('object_pose_source')
    if source in ('calibrated_multiview_initialization','visual_tracking'):return True
    # Explicit stationary-workspace diagnostic; never call it an independently
    # tracked moving object or a successful autonomous robot acquisition.
    return (source=='calibrated_static_workspace_frame' and record.get('static_scene_assumed') is True
            and record.get('phase')=='pregrasp')


def registered_map_visibility(points,pose,records,masks,depths,tolerance_m=.003):
    """Check previously mapped visible pixels, allowing newly revealed surface.

    This is only a supplemental identity gate AFTER independent six-DoF depth
    registration and fresh RGB grounding. It cannot certify a propagated pose.
    Current-frame points are never added to the reference used by this check.
    """
    from sensing.vision_geometry import project
    world=np.asarray(points)@pose[:3,:3].T+pose[:3,3];rows=[]
    for record,mask,depth in zip(records,masks,depths):
        if depth is None:continue
        uv,z=project(world,record);xy=np.rint(uv).astype(int);h,w=mask.shape
        valid=(z>0)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        ids=np.flatnonzero(valid);ids=ids[np.argsort(z[ids])]
        # One frontmost historical point per native pixel; duplicated points
        # must not inflate the amount of independent visible evidence.
        _,first=np.unique(xy[ids,1]*w+xy[ids,0],return_index=True);ids=ids[first]
        x,y=xy[ids].T;measured=depth[y,x]
        visible=np.isfinite(measured)&(measured>.03)&(z[ids]<=measured+tolerance_m)
        matched=visible&mask[y,x]&(np.abs(z[ids]-measured)<=tolerance_m)
        count=int(visible.sum());support=int(matched.sum());fraction=support/max(1,count)
        rows.append(dict(camera=record['camera'],historical_visible_pixels=count,
            historical_supported_pixels=support,support_fraction=fraction,
            accepted=bool(support>=80 and fraction>=.8)))
    return dict(accepted=any(r['accepted'] for r in rows),views=rows,tolerance_m=tolerance_m,
        GT_used=False,scope='Previously registered visible map against fresh mask and measured depth; novel exterior pixels are not required to exist in the old partial map. Not a motion certificate.')


class RegisteredDepthKeyframes:
    """Bounded causal reconstruction input from independently registered motion.

    Novelty is measured in the object frame: moving hand and camera together
    does not supply another view. A propagated hand pose never passes this gate.
    """
    def __init__(self,maximum=72,angle_deg=7.5,distance_m=.015):
        self.maximum=maximum;self.angle_deg=angle_deg;self.distance_m=distance_m
        self.views={};self.count=0
        self.surface_points=np.empty((0,3));self.last_surface_probe={}

    def select(self,records,root=None):
        from sensing.vision_geometry import transform
        selected=[]
        for r in records:
            if self.count>=self.maximum:break
            if (r.get('sensor_mode') not in ('rgbd','top_rgbd') or not r.get('depth_npy') or r.get('phase')!='held'
                    or (r.get('sensor_mode')=='top_rgbd' and r.get('camera')!='top')
                    or r.get('tracking_valid') is not True or r.get('registration_valid') is not True
                    or r.get('object_pose_source')!='visual_tracking' or r.get('target_visible') is not True):continue
            pose=transform(r['object_pos_xyz'],r['object_quat_wxyz'])
            eye=(np.asarray(r['camera_pos_xyz'])-pose[:3,3])@pose[:3,:3]
            radius=np.linalg.norm(eye)
            if not np.isfinite(eye).all() or radius<.03:continue
            direction=eye/radius;previous=self.views.get(r['camera'],[])
            close=any(np.degrees(np.arccos(np.clip(direction@d,-1,1)))<self.angle_deg
                   and abs(radius-s)<self.distance_m for d,s in previous)
            points=None;gain=0
            if root is not None and (not close or r['step']-self.last_surface_probe.get(r['camera'],-10000)>=24):
                self.last_surface_probe[r['camera']]=r['step']
                points,_,_=object_surfaces([r],root);points=points[spatial_measurement_support(points)]
                distances=cKDTree(self.surface_points).query(points)[0] if len(self.surface_points) else np.full(len(points),np.inf)
                gain=int((distances>.0025).sum())
            if close and (points is None or gain<max(20,int(np.ceil(.01*len(points))))):continue
            if points is not None and len(points):
                merged=np.concatenate([self.surface_points,points])
                _,ids=np.unique(np.floor(merged/.001).astype(np.int64),axis=0,return_index=True)
                # Bound bookkeeping independently of capture length.
                self.surface_points=merged[ids[:200000]]
            self.views.setdefault(r['camera'],[]).append((direction,radius));self.count+=1
            selected.append(dict(r,selection_source='registered_measured_surface_novelty' if close else 'registered_RGBD_tracking_keyframe',
                new_measured_surface_voxels=gain if points is not None else None,
                selection_scope='Object-relative angular/radial or measured surface novelty; not true surface coverage or an extra verified robot action'))
        return selected


def reusable_depth_checkpoint(result):
    """Reuse current temporal identity only with independent measured alignment.

    This replaces redundant language-model grounding, not physical registration
    or capture-mask checks. RGB-only and propagated-pose results never pass.
    """
    if not (result.get('tracking_valid') is True and result.get('registration_valid') is True):return False
    report=result.get('measured_depth_registration') or {}
    if report.get('method')=='measured_static_RGBD_bootstrap':
        records=result.get('records',[])
        return bool(report.get('accepted') is True and report.get('mask_iou',0)>=.98
                    and 0<=report.get('depth_difference_p95_m',float('inf'))<=.0005
                    and records and all(r.get('phase')=='pregrasp' for r in records)
                    and any(r.get('camera')=='wrist_right' and r.get('target_visible') is True for r in records))
    if (report.get('accepted') is not True or report.get('method')!='measured_multicamera_RGBD_surface_registration'
            or report.get('overlap',0)<.5 or report.get('correspondences',0)<300
            or report.get('holdout_points',0)<100
            or not 0<=report.get('holdout_plane_rmse_m',float('inf'))<.001
            or not 0<=report.get('holdout_distance_p90_m',float('inf'))<.002):return False
    from sensing.capture_mask import rejection_reason
    for r in result.get('records',[]):
        if (r.get('camera')!='wrist_right' or r.get('sensor_mode') not in ('rgbd','top_rgbd')
                or r.get('target_visible') is not True or r.get('object_pose_source')!='visual_tracking'
                or r.get('mask_tracking_method')!='causal_SAM2_video' or r.get('segmentation_score',0)<.9):continue
        if rejection_reason(np.load(r['mask_npy'],allow_pickle=False)) is None:return True
    return False


def measured_identity_prompt(record,depth,world_points):
    """Transfer an already identified surface to a new RGB-D camera.

    A projected box alone is insufficient: every positive point must agree
    with the current camera's measured depth. No CAD or semantic truth enters.
    """
    from sensing.vision_geometry import project
    depth=np.asarray(depth);points=np.asarray(world_points)
    uv,z=project(points,record);h,w=depth.shape
    good=np.isfinite(uv).all(1)&(z>.03)&(uv[:,0]>=2)&(uv[:,0]<w-2)&(uv[:,1]>=2)&(uv[:,1]<h-2)
    uv=uv[good];z=z[good]
    if len(uv)<100:return None
    xy=np.rint(uv).astype(int);measured=depth[xy[:,1],xy[:,0]]
    matched=np.isfinite(measured)&(abs(measured-z)<.002)
    xy=np.unique(xy[matched],axis=0)
    if len(xy)<100:return None
    # Spatially distributed measured foreground seeds, starting near the
    # support centroid. The image model still decides the silhouette.
    selected=[int(np.argmin(np.linalg.norm(xy-np.median(xy,axis=0),axis=1)))]
    for _ in range(2):selected.append(int(np.argmax(np.min(np.linalg.norm(xy[:,None]-xy[selected][None],axis=2),axis=1))))
    box=np.r_[uv.min(0)-6,uv.max(0)+6];box[[0,2]]=np.clip(box[[0,2]],0,w);box[[1,3]]=np.clip(box[[1,3]],0,h)
    return {'visible':True,'box_xyxy_1000':(box/[w,h,w,h]*1000).tolist(),
        'positive_points_1000':(xy[selected]/[w,h]*1000).tolist(),'negative_points_1000':[],
        'occluded_by_robot':False}


def verify_measured_identity_mask(record,depth,mask,world_points):
    """Reject projected seeds that select an occluding hand or background."""
    from sensing.vision_geometry import unproject
    use=cv2.erode(np.asarray(mask,np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    points=unproject(record,np.asarray(depth),use)
    if len(points)>5000:points=points[np.linspace(0,len(points)-1,5000).astype(int)]
    distance=cKDTree(world_points).query(points)[0] if len(points) else np.empty(0)
    fraction=float(np.mean(distance<.002)) if len(distance) else 0.
    return {'accepted':len(distance)>=100 and fraction>=.65,'measured_samples':len(distance),
        'measured_map_support_fraction':fraction,'threshold_m':.002,'GT_used':False,
        'scope':'Current sensor-to-known-identity surface agreement; not full hidden geometry or independent new-object recognition'}


def spatial_measurement_support(points,radius=.008,min_neighbors=3):
    """Defer isolated sensor samples; preserve separate, supported components.

    This tests local measurement density, not agreement with a model or a
    prescribed object size. Tiny isolated details need another observation.
    """
    from scipy.spatial import cKDTree
    points=np.asarray(points)
    if not len(points):return np.zeros(0,bool)
    count=cKDTree(points).query_ball_point(points,radius,return_length=True)
    return count>=min_neighbors


def anchored_measurement_support(points,reference,radius=.008):
    """Keep measured components connected to an independently tracked surface.

    Pose registration validates its inliers, not every pixel in every SAM mask.
    Dense detached background patches must not expand the object map/volume.
    Connected new surfaces can grow beyond the previous bounding box. Detached
    unseen components remain pending evidence; this is not semantic part proof.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    points=np.asarray(points,float);reference=np.asarray(reference,float)
    if not len(points) or not len(reference):return np.zeros(len(points),bool)
    # Coarse measured cells bound graph cost without using generated geometry.
    _,first,inverse=np.unique(np.floor(points/(radius/2)).astype(np.int64),axis=0,return_index=True,return_inverse=True)
    cells=points[first];edges=cKDTree(cells).query_pairs(radius,output_type='ndarray')
    graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(cells),len(cells)))
    count,labels=connected_components(graph,directed=False)
    distance=cKDTree(reference).query(cells)[0]
    seeds=np.bincount(labels[distance<radius],minlength=count)
    return (seeds>=3)[labels[inverse]]


def surface_packet(records,images,masks,depths,voxel=.001,*,table_height_m=.75):
    if table_height_m is None and any(r.get('object_pose_source')!='calibrated_static_workspace_frame' or r.get('static_scene_assumed') is not True or r.get('robot_grippers') for r in records):
        raise ValueError('Omitting table filtering requires an explicit robot-free static workspace')
    if table_height_m is not None and not np.isfinite(table_height_m):raise ValueError('Nonfinite support plane')
    points=[];normals=[];colors=[]
    for rec,image,mask,depth in zip(records,images,masks,depths):
        if depth is None:continue
        depth=np.asarray(depth,float);mask=np.asarray(mask,bool)
        if depth.shape!=mask.shape or image.shape[:2]!=mask.shape:raise ValueError('Unaligned measured depth')
        valid=mask&np.isfinite(depth)&(depth>.03)&(depth<4.)
        valid=cv2.erode(valid.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        yy,xx=np.indices(depth.shape);z=np.where(np.isfinite(depth),depth,0.)
        t,k=camera(rec);pc=np.stack(((xx-k[0,2])*z/k[0,0],(yy-k[1,2])*z/k[1,1],z),axis=-1)
        dx=np.roll(pc,-1,axis=1)-np.roll(pc,1,axis=1);dy=np.roll(pc,-1,axis=0)-np.roll(pc,1,axis=0)
        normal=np.cross(dx,dy);length=np.linalg.norm(normal,axis=-1)
        edge=np.maximum(np.abs(np.roll(z,1,0)-z),np.abs(np.roll(z,-1,0)-z))
        edge=np.maximum(edge,np.maximum(np.abs(np.roll(z,1,1)-z),np.abs(np.roll(z,-1,1)-z)))
        valid&=(length>1e-10)&(edge<.005)&(xx%2==0)&(yy%2==0)
        p=pc[valid];n=normal[valid]/length[valid,None];n[np.sum(n*p,axis=1)>0]*=-1
        if len(p):
            world=p@t[:3,:3].T+t[:3,3]
            # The support plane is calibrated; pixels on the table are not
            # object measurements even if a predicted mask contains them.
            keep=world[:,2]>table_height_m+.001 if table_height_m is not None else np.ones(len(world),bool)
            if rec.get('robot_grippers') and keep.any():
                from geometry.robot_visibility import GripperVisibility
                ids=np.flatnonzero(keep);keep[ids]&=GripperVisibility(rec).unoccluded(t[:3,3],world[ids])
            points.extend(world[keep]);normals.extend((n@t[:3,:3].T)[keep]);colors.extend(image[valid][keep,:3]/255.)
    if not points:return np.empty((0,3)),np.empty((0,3)),np.empty((0,3))
    points=np.asarray(points);_,idx=np.unique(np.floor(points/voxel).astype(np.int64),axis=0,return_index=True)
    idx=np.sort(idx);return points[idx],np.asarray(normals)[idx],np.asarray(colors)[idx]


def observer_landmarks(records,images,masks,depths,pose,maximum=256,reference=None):
    """Plan occlusion using surfaces actually seen by the observing right wrist.

    Points seen only by the top/left camera cannot certify right-wrist visibility.
    """
    indices=[i for i,r in enumerate(records) if r['camera']=='wrist_right']
    points,_,_=surface_packet(*[[rows[i] for i in indices] for rows in (records,images,masks,depths)])
    local=(points-pose[:3,3])@pose[:3,:3]
    if reference is not None:local=local[anchored_measurement_support(local,reference)]
    return local[np.linspace(0,len(local)-1,min(maximum,len(local))).astype(int)]


def object_surfaces(records,root):
    """Causal, registered sensor surfaces in the fixed initial object frame.

    Keep this independent of the generated mesh: missing parts cannot be
    measured by sampling an already incomplete reconstruction.
    """
    from pathlib import Path
    from PIL import Image
    from sensing.vision_geometry import transform
    from motion.view_evidence import registered_observation
    root=Path(root);points=[];normals=[];colors=[];seen=set()
    for rec in records:
        if not rec.get('depth_npy'):continue
        if not depth_allowed(rec.get('sensor_mode'),rec['camera']):raise ValueError('Undeclared depth input')
        if not registered_observation(rec):continue
        if not measurement_pose_allowed(rec):continue
        identity=(rec['step'],rec['camera'],rec['depth_npy'])
        if identity in seen:continue
        seen.add(identity)
        def path(key):
            p=Path(rec[key])
            # Perception records may be emitted with either an absolute path,
            # a path relative to the process cwd, or a path relative to the
            # episode output.  Prefer an already-existing relative path before
            # prefixing the episode root; otherwise the latter is duplicated
            # (``out/experiments/...``) and keyframe selection crashes before
            # any reconstruction decision is made.
            if p.is_absolute() or p.exists():
                return p
            return root/p
        image=np.asarray(Image.open(path('rgb')).convert('RGB'))
        p,n,c=surface_packet([rec],[image],[np.load(path('mask_npy'),allow_pickle=False)],
            [np.load(path('depth_npy'),allow_pickle=False)])
        pose=transform(rec['object_pos_xyz'],rec['object_quat_wxyz'])
        points.append((p-pose[:3,3])@pose[:3,:3]);normals.append(n@pose[:3,:3]);colors.append(c)
    if not points:return np.empty((0,3)),np.empty((0,3)),np.empty((0,3))
    p=np.concatenate(points);n=np.concatenate(normals);c=np.concatenate(colors)
    _,ids=np.unique(np.floor(p/.001).astype(np.int64),axis=0,return_index=True)
    return p[ids],n[ids],c[ids]


def measured_acquisition_gain(previous,acquired,root,initial_back=False):
    """Measured novelty, not inferred mesh area or an accuracy certificate."""
    old,_,_=object_surfaces(previous,root);new,normals,_=object_surfaces(acquired,root)
    distances=cKDTree(old).query(new)[0] if len(old) else np.full(len(new),np.inf)
    novel=distances>.0025
    region=normals[:,2]<-.5 if initial_back else np.ones(len(new),bool)
    count=int((novel&region).sum());minimum=max(20,int(np.ceil(.01*len(new))))
    return {'status':'measured_surface_gain' if count>=minimum else 'no_measured_surface_gain',
        'action':'update_model' if count>=minimum else 'inspect',
        'sensor_depth_used':True,'GT_read':False,'quality_pass':False,
        'previous_surface_voxels':len(old),'acquired_surface_voxels':len(new),
        'new_surface_voxels':int(novel.sum()),'new_initial_back_voxels':int((novel&(normals[:,2]<-.5)).sum()),
        'target_new_surface_voxels':count,'minimum_new_surface_voxels':minimum,
        'voxel_m':.001,'novelty_distance_m':.0025,
        'scope':'Registered, robot-filtered camera-Z points in the initial object frame. Sample novelty is not true area, completeness, intrinsic color, or model quality. No novelty can still justify a bounded repair of existing evidence.'}


def select_surface_keyframes(previous, acquired, root, maximum=12, scan_limit=24):
    """Frozen-capture selection by new measured surface, including close views.

    Rotation alone misses disocclusion by a moving gripper. This supplements
    angular keyframes; it does not label measured points as verified truth.
    """
    if maximum<1 or scan_limit<maximum:raise ValueError('Invalid surface selection budget')
    from motion.view_evidence import registered_observation
    candidates=[r for r in acquired if r.get('sensor_mode') in ('rgbd','top_rgbd') and r.get('depth_npy')
        and not (r.get('sensor_mode')=='top_rgbd' and r.get('camera')!='top')
        and r.get('target_visible') is True and registered_observation(r) and measurement_pose_allowed(r)]
    chosen_indices=np.linspace(0,len(candidates)-1,min(scan_limit,len(candidates))).astype(int) if candidates else []
    old,_,_=object_surfaces(previous,root)
    clouds=[]
    for i in chosen_indices:
        points,normals,_=object_surfaces([candidates[i]],root)
        keep=spatial_measurement_support(points)
        clouds.append((int(i),points[keep],normals[keep]))
    selected=[];decisions=[]
    while clouds and len(selected)<maximum:
        tree=cKDTree(old) if len(old) else None;scored=[]
        for i,points,normals in clouds:
            novel=tree.query(points)[0]>.0025 if tree is not None else np.ones(len(points),bool)
            count=int(novel.sum());rear=int((novel&(normals[:,2]<-.5)).sum())
            if count<max(20,int(np.ceil(.01*len(points)))):continue
            scored.append((count+.5*rear,count,rear,i,points,novel))
        if not scored:break
        _,count,rear,index,points,novel=max(scored,key=lambda row:row[0])
        selected.append(dict(candidates[index],selection_source='registered_measured_surface_novelty'))
        decisions.append({'rgb':candidates[index]['rgb'],'new_surface_voxels':count,'new_initial_back_voxels':rear})
        old=np.concatenate([old,points[novel]])
        clouds=[row for row in clouds if row[0]!=index]
    return selected,{'scanned_frames':len(chosen_indices),'selected_frames':len(selected),'decisions':decisions,
        'API_calls':0,'GT_read':False,'novelty_distance_m':.0025,'voxel_m':.001,
        'scope':'Offline greedy measured-surface novelty with initial -Z normal preference; includes near-angle disocclusion, bounded temporal sampling, no true coverage or semantic-back guarantee.'}


def split_depth_views(records):
    """Hold out an independently acquired view for a local depth correction.

    Legacy multi-camera capture keeps the overhead holdout. A single sensor
    needs at least three separated object-relative views; duplicate frames do
    not manufacture validation evidence. This is local validation, not a test
    set unseen by earlier model construction.
    """
    records=list({(r['step'],r['camera']):r for r in records}.values())
    top=[r for r in records if r['camera']=='top']
    other=[r for r in records if r['camera']!='top']
    if top and other:return other,top
    from sensing.vision_geometry import transform
    groups=[]
    def separate(a,b):
        angle=Rotation.from_matrix(a[:3,:3]@b[:3,:3].T).magnitude()
        return np.linalg.norm(a[:3,3]-b[:3,3])>=.015 or angle>=np.radians(10)
    for row in records:
        pose=np.linalg.inv(transform(row['object_pos_xyz'],row['object_quat_wxyz']))@transform(row['camera_pos_xyz'],row['camera_quat_wxyz'])
        group=next((g for g in groups if not separate(g[0],pose)),None)
        if group is None:groups.append((pose,[row]))
        else:group[1].append(row)
    if len(groups)<3:raise ValueError('Need three separated RGB-D views for single-camera local validation')
    hold=groups[-1]
    training_groups=[rows for pose,rows in groups[:-1] if separate(pose,hold[0])]
    if len(training_groups)<2:raise ValueError('Insufficient training views separated from holdout')
    train=[r for rows in training_groups for r in rows]
    return train,hold[1]


def register_surface(reference,reference_normals,observed,observed_normals,prior,*,historical_visibility=None):
    """Point-to-plane ICP with blocked-point holdout and observability checks.

    A small residual on one plane is insufficient: the scaled six-dimensional
    system must be full rank. A propagated hand pose is only an initializer.
    """
    pose=np.asarray(prior,float).copy();report={'accepted':False,'method':'measured_multicamera_RGBD_surface_registration','sensor_depth_used':True,'GT_used':False}
    if min(len(reference),len(observed))<120:return None,dict(report,reason='too_few_surface_samples')
    tree=cKDTree(reference);radius=max(.02,float(np.linalg.norm(np.ptp(reference,axis=0))*.5))
    train=np.arange(len(observed))%5!=0
    def pairs(t):
        local=(observed-t[:3,3])@t[:3,:3];dist,idx=tree.query(local,workers=1)
        agreement=np.sum((reference_normals[idx]@t[:3,:3].T)*observed_normals,axis=1)
        return idx,(dist<.008)&(agreement>.6),dist
    spectrum=None
    for _ in range(18):
        idx,good,_=pairs(pose);good&=train
        if good.sum()<100:return None,dict(report,reason='insufficient_surface_overlap')
        p=reference[idx[good]]@pose[:3,:3].T+pose[:3,3];q=observed[good];n=observed_normals[good]
        residual=np.sum((p-q)*n,axis=1);jac=np.c_[n,np.cross(p-pose[:3,3],n)/radius]
        weights=np.minimum(1.,.0015/np.maximum(np.abs(residual),1e-9));jac*=np.sqrt(weights)[:,None]
        spectrum=np.linalg.svd(jac,compute_uv=False)
        if spectrum[-1]/max(spectrum[0],1e-9)<.012:
            return None,dict(report,reason='surface_pose_underconstrained',scaled_singular_values=spectrum.tolist())
        delta=np.linalg.lstsq(jac,-residual*np.sqrt(weights),rcond=None)[0]
        rot=delta[3:]/radius
        if np.linalg.norm(delta[:3])>.02 or np.linalg.norm(rot)>.15:return None,dict(report,reason='ICP_step_too_large')
        pose[:3,:3]=Rotation.from_rotvec(rot).as_matrix()@pose[:3,:3];pose[:3,3]+=delta[:3]
        if np.linalg.norm(delta)<2e-6:break
    idx,good,dist=pairs(pose);held=~train;overlap=float(good.mean());hold=held&good
    error=np.sum((reference[idx]@pose[:3,:3].T+pose[:3,3]-observed)*observed_normals,axis=1)
    shift=np.linalg.norm(pose[:3,3]-prior[:3,3]);angle=Rotation.from_matrix(pose[:3,:3]@prior[:3,:3].T).magnitude()
    report.update(overlap=overlap,correspondences=int(good.sum()),holdout_points=int(hold.sum()),
        holdout_plane_rmse_m=float(np.sqrt(np.mean(error[hold]**2))) if hold.any() else None,
        holdout_distance_p90_m=float(np.quantile(dist[hold],.9)) if hold.any() else None,
        translation_update_m=float(shift),rotation_update_deg=float(np.degrees(angle)),scaled_singular_values=spectrum.tolist())
    quality=bool(hold.sum()>=25 and report['holdout_plane_rmse_m']<.0018
        and report['holdout_distance_p90_m']<.004 and shift<.025 and angle<.3)
    overlap_ok=overlap>.35
    report['overlap_basis']='fraction_of_current_surface'
    # An exploratory view can retain ample full-rank old anchors while adding
    # mostly NEW surface. The new points dilute current->map overlap. Only a
    # fresh RGB-grounded, calibrated historical-visibility check may provide
    # an alternative; it never bypasses rank, holdout, or motion checks.
    if quality and not overlap_ok and historical_visibility is not None:
        visible=historical_visibility(pose)
        report['historical_overlap_check']=visible
        overlap_ok=visible.get('accepted') is True
        if overlap_ok:report['overlap_basis']='fresh_RGB_supported_historical_visibility'
    report['quality_gates_passed']=quality
    report['accepted']=bool(quality and overlap_ok)
    report['reason']=('registered' if report['accepted'] else
                      'insufficient_current_surface_overlap' if quality else 'heldout_or_motion_gate_failed')
    return (pose if report['accepted'] else None),report


class DepthSurfaceTracker:
    def __init__(self,points,normals,pose,integration_stride=4):
        if not isinstance(integration_stride,int) or integration_stride<1:
            raise ValueError('Integration stride must be a positive integer')
        self.reference=(points-pose[:3,3])@pose[:3,:3];self.normals=normals@pose[:3,:3]
        self.initial_count=len(points);self.accepted_packets=0
        self.integration_stride=integration_stride

    def track(self,points,normals,prior,commit=False,*,historical_visibility=None):
        pose,report=register_surface(self.reference,self.normals,points,normals,prior,
            historical_visibility=historical_visibility)
        report['fixed_initial_points']=self.initial_count;report['map_points']=len(self.reference)
        report['map_scope']='Initial anchor never moved; added surfaces depend on accepted poses, not globally optimized.'
        if pose is not None and commit:
            self.commit_registered(points,normals,pose,report)
        return pose,report

    def commit_registered(self,points,normals,pose,report):
        """Commit this packet AFTER its registration and silhouette gates.

        Re-running ICP at the accepted solution used to change the certificate
        after it had already been recorded and paid a second registration cost.
        """
        if report.get('accepted') is not True:raise ValueError('Cannot integrate rejected depth registration')
        self.accepted_packets+=1
        if self.accepted_packets%self.integration_stride==0:
            local=(points-pose[:3,3])@pose[:3,:3];dist,_=cKDTree(self.reference).query(local)
            supported=anchored_measurement_support(local,self.reference)
            report['detached_depth_samples_deferred']=int((~supported).sum())
            keep=np.flatnonzero((dist>.0015)&supported)[::2][:1000]
            if len(self.reference)+len(keep)<=30000:
                self.reference=np.r_[self.reference,local[keep]];self.normals=np.r_[self.normals,normals[keep]@pose[:3,:3]]
