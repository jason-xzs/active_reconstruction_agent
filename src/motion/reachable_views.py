"""Checked camera requests ranked by current model, visual pose and past images.

The LLM chooses the observation goal. Model visibility is an estimate, not GT
coverage; selected paths are checked again by the physical executor.
"""
import json,os
import numpy as np
from scipy.spatial.transform import Rotation
from motion.dual_arm_safety import DualArmSafety
from motion.wrist_camera import orbit_pose,camera_from_hand,quaternion_wxyz
from motion.observer_motion import plan_camera,registered_camera_model
from motion.view_evidence import ModelViewEvidence,load_records,history,describe,reorientation_hints
from motion.view_ranking import novelty,information_score,diverse,useful_surface_view,repair_priority,turn_proposals


def reachable_views(source,state=None,visual=None):
    if state is None:
        file=source/'safety.jsonl'
        if not file.exists() or not file.stat().st_size:return None
        state=json.loads(file.read_text().splitlines()[-1])
    if state.get('phase') not in ('lift','explore') or 'left_joints' not in state:return None
    if visual is None:
        file=source/'perception.jsonl'
        if not file.exists():return None
        valid=[json.loads(line) for line in file.read_text().splitlines()]
        valid=[r for r in valid if r.get('initialized') and r.get('tracking_valid')]
        if not valid:return None
        visual=valid[-1]
    if not visual.get('tracking_valid') or 'estimated_object_pose' not in visual:return None
    if visual.get('registration_valid') is not True:
        return {'blocked':True,'reason':'current_object_pose_not_independently_registered',
            'feasible_requests':[],'reorientation':{'options':[],'initial_hidden_face_options':[],
                'reason':'Reobserve and register before planning another physical view.'},
            'scope':'Visibility or a propagated hand pose alone cannot authorize geometric view planning.'}
    focus=np.array(state.get('focus_xyz',visual['surface_center_xyz']));pose=np.array(visual['estimated_object_pose'])
    roots=[(np.array([-.58,0,.75]),np.array([1,0,0,0])),(np.array([.58,0,.75]),np.array([0,0,0,1]))]
    safety=DualArmSafety(*roots);ik=safety.ik
    left=np.array(state['left_joints']);current=np.array(state['right_joints'])
    lt=ik.link_transforms(left,*roots[0])['panda_hand'];offset=np.array(state.get('focus_offset_hand',lt[:3,:3].T@(focus-lt[:3,3])))
    rt=ik.link_transforms(current,*roots[1])['panda_hand']
    eye,_=camera_from_hand(rt[:3,3],quaternion_wxyz(rt[:3,:3]))
    records=load_records(source);previous=history(records)
    camera=None
    for record in reversed(records):
        if record.get('camera')=='wrist_right' and record.get('mask_npy'):
            from runtime.result_paths import resolve_sensor_path
            mask=resolve_sensor_path(record['mask_npy'],source)
            camera={'intrinsics':record['intrinsics'],'image_shape':np.load(mask,mmap_mode='r').shape,
                    'sensor_depth_used':bool(record.get('depth_npy'))}
            break
    if camera is not None:camera=registered_camera_model(camera,visual,lt,state['step'])
    evidence=ModelViewEvidence(source/'mesh.ply',records,source) if (source/'mesh.ply').exists() else None
    held=[r for r in previous if r.get('phase')=='held' and r['camera']=='wrist_right']
    latest=held[-1] if held else None
    # Direct depth needs continuous registration, but no triangulation pair.
    # Keep its overlap gates while removing the 18-degree RGB-stereo incentive.
    observer_has_depth=bool((camera or {}).get('sensor_depth_used',False))
    measurement_mode=bool(evidence and evidence.has_correspondence_support and not observer_has_depth)
    def stereo_partner(hint):
        if not measurement_mode or latest is None:return None,0.
        angle=float(np.degrees(np.arccos(np.clip(np.dot(hint['camera_direction_object'],latest['direction_object']),-1,1))))
        # Nearby parallax on a newly revealed region is more informative for
        # stereo than another isolated photograph of a different region.
        return angle,max(0.,1-abs(angle-18)/12)
    candidates=[]
    for az in (-80,-45,-25,0,25,45,80):
        for el in (-35,-20,0,20,45):
            for distance in (.28,.36):
                try:_,_,goal=orbit_pose(focus,az,el,distance)
                except ValueError:continue
                hint=describe(goal,pose,previous);novel=hint['nearest_acquired_direction_deg']
                novel=90. if novel is None else novel
                if novel<8:continue
                _,partner=stereo_partner(hint)
                candidates.append(dict(score=novelty(hint)+.7*partner,az=az,el=el,
                    distance=distance,goal=goal,view_evidence=hint))
    feasible=[];checked=0;disconnected=0
    for proposal in diverse(candidates,40):
        az,el,distance,goal=[proposal[k] for k in ('az','el','distance','goal')]
        checked+=1
        try:
            solved,route,check=plan_camera(ik,safety,left,current,goal,focus,offset,max_iterations=0,camera=camera)
        except ValueError:continue
        actual_eye,actual_rotation=camera_from_hand(solved['hand_position'],solved['hand_quaternion'])
        camera_model={**camera,'rotation':actual_rotation} if camera else None
        hints=evidence.score(actual_eye,pose,safety,left,solved['joints'],camera=camera_model) if evidence else describe(actual_eye,pose,previous)
        if hints.get('registration_bridge_plausible') is False:
            disconnected+=1;continue
        if evidence is not None and not useful_surface_view(hints,os.getenv('RGBD_NUMERIC_ONLY')=='1'):continue
        angle,partner=stereo_partner(hints)
        rank=information_score(hints,partner)
        feasible.append({'azimuth_deg':az,'elevation_deg':el,'distance_m':distance,
            'observer_path_projection':check.get('target_projection'),
            'minimum_predicted_clearance_m':round(check['inter_arm_clearance_m'],4),
            'parallax_from_latest_held_view_deg':angle,'stereo_overlap_priority':partner,
            'view_evidence':hints,'estimated_information_score':rank})
    feasible.sort(key=lambda r:r['estimated_information_score'],reverse=True)
    feasible_count=len(feasible)
    target_region=state.get('repair_target_region','any')
    history_file=source/'online_history.json'
    if 'repair_target_region' not in state and history_file.exists():
        cycles=json.loads(history_file.read_text())
        if cycles:target_region=cycles[-1].get('feedback',{}).get('next_view',{}).get('target_region','any')
    elif 'repair_target_region' not in state and (source/'feedback.json').exists():
        target_region=json.loads((source/'feedback.json').read_text()).get('next_view',{}).get('target_region',target_region)
    turns=checked_reorientations(ik,safety,left,current,lt,offset,focus,pose,dict(state,repair_target_region=target_region),previous,evidence,camera,stereo_partner)
    current_evidence=describe(eye,pose,previous)
    for row in feasible+turns['options']:
        row['repair_priority_score']=repair_priority(row,current_evidence,target_region)
    feasible.sort(key=lambda r:r['repair_priority_score'],reverse=True)
    turns['options'].sort(key=lambda r:r['repair_priority_score'],reverse=True)
    useful=bool(feasible or turns['options'])
    return {'source':'Current measured robot joints, visual object pose, acquired RGB masks, generated mesh and official URDF. No GT.',
        'holding_tilt_deg':state.get('holding_tilt_deg',0),'holding_yaw_deg':state.get('holding_yaw_deg',0),
        'physics_step':state['step'],'estimated_object_pose':pose.tolist(),
        'current_view_evidence':current_evidence,'acquired_views':previous,'repair_target_region':target_region,
        'stereo_overlap_ranking_enabled':measurement_mode,'latest_held_stereo_partner':latest,
        'correspondence_evidence':evidence.correspondence_evidence if evidence else {'status':'no_generated_model'},
        'scope':'Camera requests check the current orientation; calibrated turns keep the observer with the held object and check visibility along both joint paths before the final view. Scores are proxies, not measured coverage or registration.',
        'ranking_protocol':'Alternate angular diversity and overlap before IK; rank by new model area + 0.5 visible unrecovered measured witnesses + 0.1 novelty. RGB-only additionally uses 0.5 calibrated stereo completion + 0.4 stereo partner; direct RGB-D does not. Independent registration/path gates apply in both modes. Proxies, not measured true coverage.',
        'kinematic_candidates_checked':checked,'feasible_candidates_found':feasible_count,'feasible_requests':feasible[:10],
        'exploration_status':'checked_candidate_available' if useful else 'no_useful_candidate_in_bounded_search',
        'regrasp_or_expanded_search_needed':bool(evidence is not None and not useful and not evidence.seen.all()),
        'search_limit_scope':'An empty bounded search is not proof of physical impossibility. A new grasp may expose contact surfaces, but this executor has no validated regrasp primitive.',
        'candidates_without_registration_bridge':disconnected,
        'reorientation':turns}


def checked_reorientations(ik,safety,left,right,hand,offset,focus,pose,state,previous,evidence,camera,stereo_partner,
                          turn_budget=6,views_per_turn=6):
    """Bounded coupled planning; geometry after a turn follows measured hand FK.

    The fixed hand/object transform is only a prediction. Physical execution
    must reacquire RGB and verify registration before committing new evidence.
    """
    from motion.holding_motion import plan_reorientation
    tilt=float(state.get('holding_tilt_deg',0));yaw=float(state.get('holding_yaw_deg',0))
    hints=reorientation_hints({'estimated_object_pose':pose.tolist(),'focus_xyz':focus.tolist(),
        'holding_tilt_deg':tilt,'holding_yaw_deg':yaw,'holding_yaw_supported':True,
        'repair_target_region':state.get('repair_target_region','any'),
        'acquired_object_relative_views':previous})
    # Cheap direction hypotheses only bound the search; they never certify an
    # action or override the subsequent model/robot visibility score.
    proposals=turn_proposals(hints,state.get('repair_target_region','any'),turn_budget)
    current_rotation=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@Rotation.from_euler('y',tilt,degrees=True).as_matrix()
    reference=np.asarray(state.get('reference_hold_rotation',current_rotation.T@hand[:3,:3]))
    checked=[];feasible=[];camera_checks=0
    for proposal in proposals[:turn_budget]:
        target_tilt=proposal['holding_tilt_deg'];target_yaw=proposal['holding_yaw_deg']
        audit={'holding_tilt_deg':target_tilt,'holding_yaw_deg':target_yaw}
        try:
            sequence,_,_=plan_reorientation(ik,safety,left,right,reference,tilt,target_tilt,focus,offset,
                yaw,target_yaw,max_iterations=0,camera=camera)
        except ValueError as exc:
            checked.append({**audit,'status':'rejected','reason':str(exc)[:350]});continue
        final_left=np.asarray(sequence[-1]['left']);parked=np.asarray(sequence[-1]['right'])
        final_hand=ik.link_transforms(final_left,*safety.roots[0])['panda_hand']
        turned=final_hand@np.linalg.inv(hand)@pose;raised=final_hand[:3,3]+final_hand[:3,:3]@offset
        # The holding turn itself acquires registered RGB-D in small steps.
        # Comparing its final camera only to the OLD pre-turn keyframe rejects
        # legitimate continuous bridges, precisely on the newly exposed side.
        turn_evidence=evidence
        if evidence is not None:
            observer_hand=ik.link_transforms(parked,*safety.roots[1])['panda_hand']
            observer_eye,observer_rotation=camera_from_hand(observer_hand[:3,3],quaternion_wxyz(observer_hand[:3,:3]))
            turn_evidence=evidence.after_observed_turn(observer_eye,turned,safety,final_left,parked,
                {**camera,'rotation':observer_rotation} if camera else None)
        candidates=[]
        if evidence is not None:
            # Turning the OBJECT already changes its observed side. Keep the
            # checked observer endpoint as an option; a second camera motion
            # is not required to acquire the newly exposed surface.
            delta=observer_eye-raised;distance=float(np.linalg.norm(delta))
            hint=describe(observer_eye,turned,previous);_,partner=stereo_partner(hint)
            candidates.append(dict(score=novelty(hint)+.7*partner,
                az=float(np.degrees(np.arctan2(delta[1],delta[0]))),
                el=float(np.degrees(np.arcsin(delta[2]/distance))),distance=distance,
                goal=observer_eye,view_evidence=hint,stationary_observer=True))
        for az in (-80,-45,-25,0,25,45,80):
            for el in (-35,-20,0,20,45):
                for distance in (.28,.36):
                    try:_,_,goal=orbit_pose(raised,az,el,distance)
                    except ValueError:continue
                    hint=describe(goal,turned,previous);_,partner=stereo_partner(hint)
                    if hint['nearest_acquired_direction_deg'] is not None and hint['nearest_acquired_direction_deg']<8:continue
                    if turn_evidence is not None and turn_evidence.registration_reference is not None:
                        visible=turn_evidence.self_visible((goal-turned[:3,3])@turned[:3,:3])
                        shared=int((visible&turn_evidence.registration_visible).sum())
                        if shared<6 or shared/max(1,int(visible.sum()))<.2:continue
                    proxy={'estimated_information_score':novelty(hint)+.7*partner,'view_evidence':hint}
                    candidates.append(dict(score=repair_priority(proxy,describe(observer_eye,turned,previous),state.get('repair_target_region','any')) if evidence is not None else proxy['estimated_information_score'],az=az,el=el,distance=distance,goal=goal,view_evidence=hint))
        found=0;disconnected=0;observer_failures=[]
        stationary=[r for r in candidates if r.get('stationary_observer')]
        ranked=stationary+diverse([r for r in candidates if not r.get('stationary_observer')],max(0,views_per_turn-len(stationary)))
        for candidate in ranked:
            camera_checks+=1;goal=candidate['goal']
            try:solved,route,check=plan_camera(ik,safety,final_left,parked,goal,raised,offset,max_iterations=0,camera=camera)
            except ValueError as exc:
                observer_failures.append(str(exc)[:350]);continue
            actual_eye,actual_rotation=camera_from_hand(solved['hand_position'],solved['hand_quaternion'])
            model={**camera,'rotation':actual_rotation} if camera else None
            score=turn_evidence.score(actual_eye,turned,safety,final_left,solved['joints'],camera=model) if turn_evidence else describe(actual_eye,turned,previous)
            if score.get('nearest_acquired_direction_deg') is not None and score['nearest_acquired_direction_deg']<8:continue
            if score.get('registration_bridge_plausible') is False:
                disconnected+=1;continue
            angle,partner=stereo_partner(score);utility=information_score(score,partner)
            cost=.001*(abs(target_tilt-tilt)+abs(target_yaw-yaw))
            # A partial measured mesh has no triangles on unseen surfaces.
            # Allow overlapping novel probes, without calling them coverage.
            if evidence is None or not useful_surface_view(score,os.getenv('RGBD_NUMERIC_ONLY')=='1'):continue
            found+=1
            feasible.append({**audit,'azimuth_deg':candidate['az'],'elevation_deg':candidate['el'],'distance_m':candidate['distance'],
                'observer_path_projection':check.get('target_projection'),
                'view_evidence':score,'geometry_score':utility-cost,'estimated_information_score':utility,
                'motion_penalty':cost,'predicted_object_pose':turned.tolist(),'predicted_focus_xyz':raised.tolist(),
                'parallax_from_latest_held_view_deg':angle,'stereo_overlap_priority':partner,
                'minimum_predicted_clearance_m':min(check['inter_arm_clearance_m'],*(s['safety']['inter_arm_clearance_m'] for s in sequence)),
                'checked_stages':[s['stage'] for s in sequence]+['observer_capture_path'],
                'path_segments':len(sequence)+len(route),'requires_RGB_relocalization_after_motion':True})
        checked.append({**audit,'status':'turn_path_feasible','useful_observer_candidates':found,
            'candidates_without_registration_bridge':disconnected,'observer_path_failures':observer_failures})
    current_observer=ik.link_transforms(right,*safety.roots[1])['panda_hand']
    current_eye,_=camera_from_hand(current_observer[:3,3],quaternion_wxyz(current_observer[:3,:3]))
    current_evidence=describe(current_eye,pose,previous)
    options=sorted(feasible,key=lambda r:repair_priority(r,current_evidence,state.get('repair_target_region','any')),reverse=True)[:8]
    return {'scope':'Bounded observed left/right reorientation paths plus final camera motion, with generated-surface, robot occlusion and calibrated image bounds. Rigid holding remains a hypothesis; verify execution and RGB registration.',
        'reason':'Rank by visible unsupported model area and missing RGB witnesses, with parallax and motion cost. Direction novelty alone cannot certify a useful turn.',
        'checked_turns':checked,'camera_candidates_checked':camera_checks,'feasible_candidates_found':len(feasible),
        'options':options,'initial_hidden_face_options':[r for r in options if r['view_evidence']['back_facing_cosine']>=.25][:4],
        'robot_executed':False,'GT_used':False,'requires_RGB_relocalization_after_motion':True}
