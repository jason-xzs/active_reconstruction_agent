"""Translate the selected grasp parameters into an actual measured contact pose."""
import numpy as np
from scipy.spatial.transform import Rotation


def screen_contact_route(ik, safety, initial_left, fixed_right, root, candidate):
    """Screen the approach AND the four executed descent segments, without motion.

    Endpoint feasibility alone misses a collision along an IK branch or descent.
    Use the execution sampler and unchanged 25 mm inter-arm / zero self margins.
    The runtime guard still checks the actually measured joints before each move.
    """
    start=np.asarray(initial_left,float).copy();right=np.asarray(fixed_right,float)
    above=np.asarray(candidate['above']);contact=np.asarray(candidate['contact'])
    rotation=np.asarray(candidate['rotation']);waypoints=[];minimum=float('inf');samples=0
    for position in [above]+[above+(contact-above)*a for a in (.25,.5,.75,1.)]:
        goal=ik.solve_hand(start,position,rotation,*root)
        count=max(2,int(np.max(abs(goal-start))/.025)+1)
        for alpha in np.linspace(0,1,count):
            check=safety.check(start+(goal-start)*alpha,right);samples+=1
            minimum=min(minimum,check['inter_arm_clearance_m'])
            if check['inter_arm_clearance_m']<.025 or check['self_clearance_m']<0:
                raise ValueError('grasp_route_clearance')
        waypoints.append(np.asarray(goal).tolist());start=goal
    return dict(joint_waypoints=waypoints,path_samples=samples,
        minimum_inter_arm_clearance_m=minimum,GT_read=False)


def contact_poses(center, points, rotation, approach, height_adjustment_m=0.):
    if approach not in ('vertical','oblique'):raise ValueError('Unknown grasp approach')
    if not np.isfinite(height_adjustment_m) or abs(height_adjustment_m)>.03:raise ValueError('Invalid contact height adjustment')
    rotation=np.asarray(rotation,float).copy();contact=np.asarray(center,float).copy()
    contact[2]=max(.872,float(np.quantile(points[:,2],.90))+.07+height_adjustment_m)
    if approach=='oblique':
        jaw_axis=rotation[:,1].copy()
        rotation=Rotation.from_rotvec(jaw_axis*np.radians(70)).as_matrix()@rotation
        tip=np.asarray(center,float).copy()
        tip[2]=max(.79,float(np.median(points[:,2])))+height_adjustment_m
        contact=tip-rotation[:,2]*.105
    above=contact+(np.array([0,0,.15]) if approach=='vertical' else -rotation[:,2]*.12+np.array([0,0,.05]))
    return rotation,contact,above


def measured_local_candidates(points,table_height=.75,max_opening=.08,maximum=48):
    """Finite vertical contact proposals on measured local cross sections.

    This is a geometric pilot, not a learned antipodal-grasp confidence model.
    It does not require the whole object's silhouette to fit inside the jaws.
    Open-finger/palm boxes reject observed collisions; unseen geometry remains
    unknown, so physical lift verification is mandatory.
    """
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all() or len(points)<120:
        raise ValueError('Need finite measured target points')
    _,ids=np.unique(np.floor(points/.0015).astype(np.int64),axis=0,return_index=True);p=points[ids]
    _,ids=np.unique(np.floor(p[:,:2]/.012).astype(np.int64),axis=0,return_index=True)
    centers=p[ids,:2];middle=np.median(p[:,:2],axis=0)
    support_radius=max(.012,float(np.quantile(np.linalg.norm(p[:,:2]-middle,axis=1),.90)))
    centers=centers[np.argsort(np.linalg.norm(centers-middle,axis=1))][:100]
    cov=np.cov(p[:,:2].T);_,axes=np.linalg.eigh(cov);base=np.arctan2(axes[1,0],axes[0,0])-np.pi/2
    proposals=[]
    for yaw in base+np.radians([0,30,-30,60,-60,90]):
        yaw=(yaw+np.pi/2)%np.pi-np.pi/2
        rotation=Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('x',np.pi).as_matrix()
        for xy in centers:
            local=(p[:,:2]-xy)@rotation[:2,:2]
            neighborhood=(abs(local[:,0])<.012)&(abs(local[:,1])<max_opening*.6)
            if neighborhood.sum()<16:continue
            height=max(table_height+.115,float(np.quantile(p[neighborhood,2],.95))+.070)
            contact=np.r_[xy,height]
            local=(p-contact)@rotation
            target=(abs(local[:,0])<.009)&(abs(local[:,1])<max_opening*.45)&(local[:,2]>.055)&(local[:,2]<.108)
            if target.sum()<12:continue
            low,high=np.quantile(local[target,1],[.02,.98]);span=float(high-low)
            if not .008<span<max_opening-.010:continue
            shift=(low+high)/2;contact+=rotation[:,1]*shift;low-=shift;high-=shift
            local=(p-contact)@rotation
            # Open fingers sweep down through these XY columns. The table
            # margin is determined by the known 112 mm finger reach.
            fingers=(abs(local[:,0])<.012)&(abs(local[:,1])>max_opening/2-.002)&(abs(local[:,1])<max_opening/2+.016)&(local[:,2]<.112)
            palm=(abs(local[:,0])<.035)&(abs(local[:,1])<.045)&(local[:,2]<.045)
            if fingers.any() or palm.any():continue
            left=((local[target,1]<low+.004)).sum();right=((local[target,1]>high-.004)).sum()
            if min(left,right)<3:continue
            distance=float(np.linalg.norm(contact[:2]-middle))
            # A narrow appendage can have perfectly balanced point counts but
            # a long gravity lever arm. Once an opening fits, prefer support
            # near the measured centre and a substantial opposing contact span.
            # The centre of observed surface is only a COM proxy, not force closure.
            score=float(.4*min(left,right)/max(left,right)
                        +.3*min(span/(max_opening*.5),1.)
                        +.3*min(target.sum()/500.,1.)-1.5*distance/support_radius)
            proposals.append(dict(tool='grasp_object',rotation=rotation.tolist(),contact=contact.tolist(),
                above=(contact+[0,0,.15]).tolist(),measured_local_span_m=span,
                measured_support_points=int(target.sum()),table_clearance_m=float(contact[2]-.112-table_height),
                measured_center_offset_m=distance,measured_support_radius_m=support_radius,
                score=score,GT_read=False,quality_scope='Observed local support and conservative open-finger boxes; not force closure or hidden collision certification'))
    selected=[]
    for candidate in sorted(proposals,key=lambda c:c['score'],reverse=True):
        if any(np.linalg.norm(np.array(candidate['contact'])-c['contact'])<.008 and
               np.linalg.norm(np.array(candidate['rotation'])-c['rotation'])<.2 for c in selected):continue
        candidate['candidate_id']=f'local_grasp_{len(selected)}';selected.append(candidate)
        if len(selected)>=maximum:break
    return selected
