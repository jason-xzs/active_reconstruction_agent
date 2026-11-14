"""Local motion planning for an agent-requested optical view.

The agent selects the view; this numerical executor searches redundant IK and
collision-checked joint paths. It receives robot encoders and a visually
estimated held-object envelope, never target ground truth.
"""
import numpy as np

PARKED=np.array([0.,-1.,0.,-2.3,0.,2.3,.741])


def joint_targets_for_move(commands,left_goal=None,right_goal=None):
    """Keep an uncommanded arm at its persistent command, not biased encoders."""
    return [np.asarray(commands[i] if goal is None else goal,dtype=float).copy()
            for i,goal in enumerate((left_goal,right_goal))]


def registered_camera_model(camera,visual,hand,step):
    """Bind current registered right-camera landmarks to the measured holder.

    These are observed surfaces, not the seven virtual focus probes. The rigid
    attachment is a planning hypothesis; execution must still register again.
    Stale, propagated or other-camera landmarks cannot authorize this check.
    """
    result=dict(camera)
    if (visual.get('step')!=step or visual.get('registration_valid') is not True
            or visual.get('visibility_landmark_camera')!='wrist_right'):return result
    points=np.asarray(visual.get('registration_landmarks_object_m',[]),float)
    pose=np.asarray(visual.get('estimated_object_pose'),float);hand=np.asarray(hand,float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<24 or pose.shape!=(4,4)
            or hand.shape!=(4,4) or not np.isfinite(points).all()):return result
    world=points@pose[:3,:3].T+pose[:3,3]
    result['support_points_hand']=(world-hand[:3,3])@hand[:3,:3]
    result['support_source_step']=step
    return result


def grasp_path_landmark_visibility(points,record,hand_start,hand_goal,*,minimum_points=12,safety=None,left_joints=None,right_joints=None):
    """Preview known gripper occlusion of CURRENT RGB-registered landmarks.

    Samples planned Cartesian descent and three possible finger openings.
    No target CAD, future image, true object pose or unobserved feature is used.
    This is a necessary planning check, not a predicted registration success.
    """
    from geometry.robot_visibility import gripper_triangles,rigid_matrix
    from geometry.model_ray_visibility import ModelRayVisibility
    from sensing.vision_geometry import project
    points=np.asarray(points,float).reshape(-1,3)
    _,indices=np.unique(np.round(points/.0005),axis=0,return_index=True);points=points[np.sort(indices)]
    if len(points)<minimum_points:
        return {'accepted':False,'reason':'insufficient_current_registered_landmarks','points':len(points)}
    start=rigid_matrix(hand_start);goal=rigid_matrix(hand_goal)
    eye=np.asarray(record['camera_pos_xyz']);uv,z=project(points,record)
    h,w=record['image_shape'];inside=(z>.03)&(uv[:,0]>=1)&(uv[:,0]<w-1)&(uv[:,1]>=1)&(uv[:,1]<h-1)
    samples=[]
    joints=np.asarray(left_joints) if safety is not None else None
    for alpha in (0.,.5,1.):
        hand=goal.copy();hand[:3,3]=(1-alpha)*start[:3,3]+alpha*goal[:3,3]
        arm_clear=np.ones(len(points),bool)
        if safety is not None:
            try:joints=safety.ik.solve_hand(joints,hand[:3,3],hand[:3,:3],*safety.roots[0])
            except ValueError as exc:return {'accepted':False,'reason':'planned_hand_IK_failed','detail':str(exc),'points':len(points)}
            rays=points-eye;length=np.linalg.norm(rays,axis=1);rays/=length[:,None]
            for arm,q in ((0,joints),(1,right_joints)):
                centers,radii,labels=safety.envelopes(q,arm)
                # Fingers/hand use the sampled CAD below. Include forearms,
                # which can hide the target well beyond the contact patch.
                keep=np.array([name not in ('fingers','panda_hand') and (arm==0 or name!='wrist_camera') for name in labels])
                delta=centers[keep]-eye;t=rays@delta.T
                perpendicular=np.maximum(0,np.sum(delta*delta,axis=1)[None,:]-t*t)
                arm_clear&=~np.any((t>.045)&(t<length[:,None]-.002)&(perpendicular<radii[keep][None,:]**2),axis=1)
        for opening in (.04,.02,.005):
            states=[{'arm':'left','hand_pose_world':hand.tolist(),'finger_positions_m':[opening,opening]}]
            triangles,_=gripper_triangles(states)
            surface=ModelRayVisibility(triangles.reshape(-1,3),np.arange(triangles.size//3).reshape(-1,3))
            distance=surface.first_hit_distance(eye,points,extra_distance_m=.006)
            clear=(~np.isfinite(distance))|(distance>np.linalg.norm(points-eye,axis=1)+.001)
            good=inside&clear&arm_clear
            span=float(np.linalg.norm(np.ptp(uv[good],axis=0))) if good.any() else 0.
            samples.append({'descent_fraction':alpha,'finger_position_m':opening,'visible_landmarks':int(good.sum()),'pixel_span':span})
    accepted=all(x['visible_landmarks']>=minimum_points and x['pixel_span']>=80 for x in samples)
    return {'accepted':accepted,'reason':'planned_descent_preserves_RGB_landmarks' if accepted else 'planned_descent_occludes_RGB_landmarks',
        'points':len(points),'minimum_visible_landmarks':min(x['visible_landmarks'] for x in samples),'samples':samples,
        'GT_used':False,'arm_envelopes_checked':safety is not None,
        'scope':'Known hand/finger CAD plus optional full-arm FK envelopes; fixed pre-contact target hypothesis, sampled planned poses/openings. Target self-occlusion and future correspondence success are not certified; fresh RGB registration is mandatory.'}


def camera_path_visibility(ik,root,start,route,focus,camera,*,safety=None,left=None):
    """Reject paths that lose an acquired target center between valid endpoints.

    A blind initial prefix is allowed for reacquisition. This finite FK check
    only bounds a visual focus projection; it does not prove object extent,
    absence of robot occlusion, successful feature tracking or physical safety.
    """
    from motion.wrist_camera import MOUNT_POSITION
    fx,fy,cx,cy=camera['intrinsics'];height,width=camera['image_shape']
    acquired=False;lost=0;samples=0;blind_prefix=0;minimum_border=float('inf');minimum_support=1.
    current=np.asarray(start);visible=False
    for goal in route:
        goal=np.asarray(goal);count=max(2,int(np.ceil(np.max(np.abs(goal-current))/.02))+1)
        for alpha in np.linspace(0,1,count):
            joints=current+(goal-current)*alpha
            hand=ik.link_transforms(joints,*root)['panda_hand']
            eye=hand[:3,3]+hand[:3,:3]@MOUNT_POSITION
            point=(np.asarray(focus)-eye)@hand[:3,:3]
            uv=point[:2]/max(point[2],1e-9)*[fx,fy]+[cx,cy]
            border=float(min(uv[0]/width,1-uv[0]/width,uv[1]/height,1-uv[1]/height))
            visible=bool(point[2]>.03 and np.isfinite(uv).all() and border>=.1)
            if safety is not None:
                support=focus_visibility(safety,left,joints,focus,camera)
                minimum_support=min(minimum_support,support['visible_support_fraction'])
                visible=visible and support['visible']
            if visible:acquired=True;minimum_border=min(minimum_border,border)
            elif acquired:lost+=1
            else:blind_prefix+=1
            samples+=1
        current=goal
    return {'accepted':bool(acquired and visible and lost==0),'samples':samples,
        'support_basis':'registered_surface_landmarks' if 'support_points_hand' in camera else 'virtual_focus_probes',
        'support_source_step':camera.get('support_source_step'),
        'blind_initial_samples':blind_prefix,'lost_after_acquisition_samples':lost,
        'minimum_visible_border_fraction':minimum_border if acquired else None,
        'margin_fraction':.1,'joint_sampling_rad':.02,
        'robot_occlusion_checked':safety is not None,'minimum_visible_support_fraction':minimum_support if safety is not None else None,
        'scope':'Estimated focus projection along sampled observer FK path. An initial blind recovery is allowed; later loss is rejected. Does not certify mask visibility, occlusion, or registration.'}


def focus_visibility(safety,left,right,focus,camera):
    """Current registered surface support, projection and robot occlusion.

    Without registered landmarks, seven virtual focus probes are the fallback.
    Either prediction still requires a fresh independently registered packet.
    """
    from motion.wrist_camera import MOUNT_POSITION
    from motion.view_evidence import ModelViewEvidence
    hand=safety.ik.link_transforms(right,*safety.roots[1])['panda_hand']
    eye=hand[:3,3]+hand[:3,:3]@MOUNT_POSITION
    measured='support_points_hand' in camera
    if measured:
        holder=safety.ik.link_transforms(left,*safety.roots[0])['panda_hand']
        points=np.asarray(camera['support_points_hand'])@holder[:3,:3].T+holder[:3,3]
    else:points=np.asarray(focus)+np.concatenate((np.zeros((1,3)),np.eye(3)*.035,-np.eye(3)*.035))
    pc=(points-eye)@hand[:3,:3];fx,fy,cx,cy=camera['intrinsics'];h,w=camera['image_shape']
    uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*[fx,fy]+[cx,cy]
    inside=(pc[:,2]>.03)&(uv[:,0]>=.1*w)&(uv[:,0]<=.9*w)&(uv[:,1]>=.1*h)&(uv[:,1]<=.9*h)
    clear=ModelViewEvidence.robot_unoccluded(eye,points,safety,left,right)
    good=inside&clear;fraction=float(good.mean())
    if measured:
        span=float(np.linalg.norm(np.ptp(uv[good],axis=0))) if good.any() else 0.
        return {'visible':bool(good.sum()>=24 and fraction>=.2 and span>=80),
            'visible_support_fraction':fraction,'projected_support_fraction':float(inside.mean()),
            'visible_landmarks':int(good.sum()),'landmarks':len(points),'pixel_span':span,
            'support_source_step':camera['support_source_step'],
            'scope':'Current registered right-camera surface landmarks, propagated by holder FK with unchanged full-arm occlusion envelopes. Rigid attachment and self-visibility remain hypotheses; fresh registration required.'}
    return {'visible':bool(inside[0] and fraction>=2/7),'visible_support_fraction':fraction,
        'projected_support_fraction':float(inside.mean()),'support_radius_m':.035,'scope':'Conservative robot-sphere occlusion and estimated focus support; verify with RGB.'}


def joint_path_visibility(safety,left,right,goal_left,goal_right,focus_offset,camera):
    """Require an RGB-observable proxy throughout a coupled arm transition."""
    steps=max(2,int(np.ceil(max(np.max(np.abs(goal_left-left)),np.max(np.abs(goal_right-right)))/.02))+1)
    worst=1.
    for alpha in np.linspace(0,1,steps):
        l=left+(goal_left-left)*alpha;r=right+(goal_right-right)*alpha
        hand=safety.ik.link_transforms(l,*safety.roots[0])['panda_hand']
        focus=hand[:3,3]+hand[:3,:3]@focus_offset
        check=focus_visibility(safety,l,r,focus,camera);worst=min(worst,check['visible_support_fraction'])
        if not check['visible']:return {'accepted':False,'path_fraction':float(alpha),'samples':steps,**check,
            'support_basis':'registered_surface_landmarks' if 'support_points_hand' in camera else 'virtual_focus_probes'}
    return {'accepted':True,'samples':steps,'minimum_visible_support_fraction':worst,
        'support_basis':'registered_surface_landmarks' if 'support_points_hand' in camera else 'virtual_focus_probes',
        'support_source_step':camera.get('support_source_step'),
        'scope':'Estimated support remains in calibrated image and outside robot spheres along sampled two-arm path; RGB tracking still required.'}


def observer_path(safety,left,start,goal,focus_offset=None,max_iterations=450):
    direct=safety.path(left,start,left,goal,focus_offset)
    if direct['safe']:return [np.asarray(goal).copy()],[direct]
    if not safety.check(left,start,focus_offset)['safe']:
        raise ValueError('Observer path starts inside planning margin: '+str(direct))
    if not safety.check(left,goal,focus_offset)['safe']:
        raise ValueError('Requested optical IK ends inside planning margin')
    # A known high posture is a waypoint candidate, not an unchecked escape.
    first=safety.path(left,start,left,PARKED,focus_offset)
    second=safety.path(left,PARKED,left,goal,focus_offset)
    if first['safe'] and second['safe']:return [PARKED.copy(),np.asarray(goal).copy()],[first,second]
    rng=np.random.default_rng(17);nodes=[np.asarray(start).copy()];parents=[-1]
    lo=safety.ik.lower;hi=safety.ik.upper
    for i in range(max_iterations):
        target=goal if i%4==0 else np.clip((start+goal)/2+rng.normal(0,.8,7),lo,hi) if i%3 else rng.uniform(lo,hi)
        near=int(np.argmin(np.linalg.norm(np.asarray(nodes)-target,axis=1)))
        delta=target-nodes[near];next_q=nodes[near]+delta*min(1.,.24/max(np.linalg.norm(delta),1e-9))
        if not safety.path(left,nodes[near],left,next_q,focus_offset)['safe']:continue
        nodes.append(next_q);parents.append(near)
        if np.linalg.norm(next_q-goal)>.8 and i%7:continue
        if not safety.path(left,next_q,left,goal,focus_offset)['safe']:continue
        route=[np.asarray(goal).copy()];idx=len(nodes)-1
        while idx>0:route.append(nodes[idx]);idx=parents[idx]
        route.reverse()
        # Shortcut only after checking the entire replacement edge.
        compact=[];current=np.asarray(start);j=0;reports=[]
        while j<len(route):
            for k in range(len(route)-1,j-1,-1):
                report=safety.path(left,current,left,route[k],focus_offset)
                if report['safe']:break
            compact.append(route[k]);reports.append(report);current=route[k];j=k+1
        return compact,reports
    raise ValueError('No collision-free observer path within bounded search')


def optical_arc_path(ik,safety,left,right,eye,focus,focus_offset,camera):
    """Keep pointing at the target while following a short optical orbit.

    Interpolating only endpoint JOINTS can look away between two valid images.
    Solve small optical subgoals instead; no visibility/collision gate is waived.
    """
    from motion.wrist_camera import camera_from_hand,quaternion_wxyz
    hand=ik.link_transforms(right,*safety.roots[1])['panda_hand']
    start,_=camera_from_hand(hand[:3,3],quaternion_wxyz(hand[:3,:3]))
    focus=np.asarray(focus);a=start-focus;b=np.asarray(eye)-focus
    ra,rb=np.linalg.norm(a),np.linalg.norm(b);a=a/ra;b=b/rb
    angle=float(np.arccos(np.clip(a@b,-1,1)))
    if angle>np.radians(170):raise ValueError('Optical arc requires an intermediate side view')
    count=max(2,int(np.ceil(max(angle/np.radians(4),abs(ra-rb)/.015))))
    current=np.asarray(right);route=[];checks=[]
    for t in np.linspace(0,1,count+1)[1:]:
        direction=(np.sin((1-t)*angle)*a+np.sin(t*angle)*b)/np.sin(angle) if angle>1e-6 else a
        goal=focus+((1-t)*ra+t*rb)*direction
        solution=ik.solve(current,goal,focus,*safety.roots[1]);q=solution['joints']
        if np.max(np.abs(q-current))>.35:raise ValueError('Optical arc leaves the continuous joint branch')
        collision=safety.path(left,current,left,q,focus_offset)
        projection=camera_path_visibility(ik,safety.roots[1],current,[q],focus,camera,safety=safety,left=left)
        if not collision['safe'] or not projection['accepted'] or projection['blind_initial_samples']:
            raise ValueError('Optical arc violates collision or continuous target visibility')
        route.append(q);checks.append(collision);current=q
    projection=camera_path_visibility(ik,safety.roots[1],right,route,focus,camera,safety=safety,left=left)
    return solution,route,{'safe':True,'planner':'checked_optical_arc',
        'inter_arm_clearance_m':min(r['inter_arm_clearance_m'] for r in checks),
        'table_clearance_m':min(r['table_clearance_m'] for r in checks),
        'segments':len(route),'checks':checks,'target_projection':projection}


def plan_camera(ik,safety,left,right,eye,focus,focus_offset,max_iterations=450,*,camera=None):
    failures=[]
    seeds=[right,PARKED]
    for delta in (-.65,.65):
        q=np.asarray(right).copy();q[0]+=delta;q[6]-=delta
        seeds.append(np.clip(q,ik.lower,ik.upper))
    # All local seeds can converge to the same joint-limit minimum even when
    # the optical pose is reachable. These fixed global restarts are searched
    # only after the local seeds; every solution still needs the SAME complete
    # collision and target-visibility checks from the actual current joints.
    rng=np.random.default_rng(17)
    seeds.extend(rng.uniform(ik.lower,ik.upper,size=(4,len(right))))
    for seed_index,seed in enumerate(seeds):
        if seed_index==4 and camera is not None:
            try:return optical_arc_path(ik,safety,left,right,eye,focus,focus_offset,camera)
            except ValueError as exc:failures.append(str(exc))
        try:
            solution=ik.solve(seed,eye,focus,*safety.roots[1])
            route,reports=observer_path(safety,left,right,solution['joints'],focus_offset,max_iterations=max_iterations)
            projection=camera_path_visibility(ik,safety.roots[1],right,route,focus,camera,safety=safety,left=left) if camera else None
            if projection is not None and not projection['accepted']:
                raise ValueError('Observer path loses target projection between endpoints: '+str(projection))
            return solution,route,{'safe':True,'planner':'checked_joint_path_with_redundant_IK',
                'ik_seed_family':'local' if seed_index<4 else 'global_restart','ik_seeds_checked':seed_index+1,
                'inter_arm_clearance_m':min(r['inter_arm_clearance_m'] for r in reports),
                'table_clearance_m':min(r['table_clearance_m'] for r in reports),
                'segments':len(route),'checks':reports,'target_projection':projection}
        except ValueError as exc:failures.append(str(exc))
    raise ValueError('Optical request rejected after bounded IK/path search: '+failures[-1])
