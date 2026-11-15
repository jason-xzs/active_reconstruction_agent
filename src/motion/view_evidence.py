"""Object-relative view novelty and visibility on the CURRENT generated model.

These are estimated information-gain proxies, never GT coverage. Predicted RGB
masks validate past evidence; robot collision envelopes approximate future
occlusion. A wrong mesh or visual pose can make these estimates wrong.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sensing.vision_geometry import transform,project


def direction(eye,pose):
    v=(np.asarray(eye)-pose[:3,3])@pose[:3,:3]
    return v/max(np.linalg.norm(v),1e-12)


def history(records):
    rows=[]
    for r in records:
        if not registered_observation(r):continue
        pose=transform(r['object_pos_xyz'],r['object_quat_wxyz'])
        rows.append({'step':r['step'],'camera':r['camera'],'phase':r.get('phase'),
            'direction_object':direction(r['camera_pos_xyz'],pose).tolist(),
            'world_up_direction_object':pose[2,:3].tolist(),
            'initial_negative_z_world_up_cosine':float(-pose[2,2]),
            'distance_m':float(np.linalg.norm(np.array(r['camera_pos_xyz'])-pose[:3,3]))})
    return rows


def rear_view_summary(records,minimum_cosine=.65):
    """Do not retire a rear-acquisition goal after one grazing photograph.

    Two distinct, reasonably frontal directions are an exploration heuristic,
    not measured complete coverage or a reconstruction quality certificate.
    """
    rows=history(records);direct=[]
    for row in rows:
        if -row['direction_object'][2]<minimum_cosine:continue
        if any(np.degrees(np.arccos(np.clip(np.dot(row['direction_object'],other['direction_object']),-1,1)))<8
               and abs(row['distance_m']-other['distance_m'])<.03 for other in direct):continue
        direct.append(row)
    return {'initial_negative_z_views':sum(r['direction_object'][2]<-.25 for r in rows),
        'direct_initial_negative_z_views':len(direct),'direct_minimum_cosine':minimum_cosine,
        'maximum_back_cosine':max((-r['direction_object'][2] for r in rows),default=None),
        'scope':'Registered object-relative directions; distinct near-normal probes guide exploration only. Camera orientation never certifies unoccluded, measured or complete rear surfaces.'}


def registered_observation(record):
    """A visible hand-propagated target is not a registered observation."""
    if record.get('tracking_valid') is not True:return False
    if record.get('phase')=='pregrasp':return True
    return (record.get('registration_valid') is True or record.get('pose_registration_verified') is True or
        record.get('RGB_pose_validation',{}).get('independent_holdout_pass') is True)


def metric_stereo_support(eye,points,depth,fx,reference):
    """Calibrated two-view ray geometry, not a correspondence certificate."""
    rays=points-eye;other=points-reference['eye']
    rays/=np.maximum(np.linalg.norm(rays,axis=1)[:,None],1e-12)
    other/=np.maximum(np.linalg.norm(other,axis=1)[:,None],1e-12)
    angle=np.arccos(np.clip((rays*other).sum(1),-1,1))
    uncertainty=(depth/fx+reference['depth']/reference['fx'])/np.maximum(np.sin(angle),1e-6)
    return (reference['supported']&(depth>.01)&(reference['depth']>.01)&
        (np.linalg.norm(np.asarray(eye)-reference['eye'])>=.003)&
        (angle>np.radians(3))&(uncertainty<.002))


def describe(eye,pose,previous):
    d=direction(eye,pose);angles=[np.degrees(np.arccos(np.clip(d@r['direction_object'],-1,1))) for r in previous]
    return {'camera_direction_object':d.tolist(),'back_facing_cosine':float(-d[2]),
        'nearest_acquired_direction_deg':float(min(angles)) if angles else None,
        'distance_from_estimated_origin_m':float(np.linalg.norm(np.asarray(eye)-pose[:3,3])),
        'back_definition':'Initial visual-frame -Z hemisphere, not semantic GT back',
        'scope':'Estimated viewing direction; positive back cosine does not prove absence of robot occlusion.'}


def pose_after_turn(pose,focus,current_tilt,current_yaw,target_tilt,target_yaw):
    def rotation(tilt,yaw):return Rotation.from_euler('z',yaw,degrees=True).as_matrix()@Rotation.from_euler('y',tilt,degrees=True).as_matrix()
    delta=rotation(target_tilt,target_yaw)@rotation(current_tilt,current_yaw).T
    new_focus=np.asarray(focus).copy();new_focus[2]=max(new_focus[2],1.08)
    result=pose.copy();result[:3,:3]=delta@pose[:3,:3];result[:3,3]=new_focus+delta@(pose[:3,3]-focus)
    return result,new_focus


def compact_policy_observation(observation):
    """Keep actionable scored poses; full search traces stay in local audit logs.

    This only changes the API representation. Local IK, collision, visibility
    and current-image checks still execute on the chosen continuous command.
    """
    import copy
    result=copy.deepcopy(observation)
    planning=result.get('model_guided_reachable_views')
    if not isinstance(planning,dict):return result
    hints=result.get('geometric_reorientation_hints') or planning.get('reorientation',{})
    candidate_keys=('holding_tilt_deg','holding_yaw_deg','azimuth_deg','elevation_deg','distance_m',
        'estimated_information_score','repair_priority_score','minimum_predicted_clearance_m','requires_RGB_relocalization_after_motion',
        'parallax_from_latest_held_view_deg','stereo_overlap_priority')
    evidence_keys=('camera_direction_object','back_facing_cosine','nearest_acquired_direction_deg',
        'registration_bridge_plausible','predicted_reference_overlap_fraction','predicted_new_model_fraction',
        'predicted_new_rear_model_fraction','predicted_visible_unrecovered_RGB_fraction','sensor_depth_used',
        'predicted_visible_unrecovered_measured_fraction')
    def candidate(row):
        out={k:row[k] for k in candidate_keys if k in row}
        out['view_evidence']={k:v for k,v in row.get('view_evidence',{}).items() if k in evidence_keys}
        out['observer_path_projection']={k:v for k,v in row.get('observer_path_projection',{}).items()
            if k in ('accepted','lost_after_acquisition_samples','minimum_visible_support_fraction','robot_occlusion_checked')}
        return out
    result['model_guided_reachable_views']={k:v for k,v in planning.items() if k in (
        'physics_step','current_view_evidence','repair_target_region','exploration_status','regrasp_or_expanded_search_needed',
        'search_limit_scope','feasible_candidates_found','candidates_without_registration_bridge')}
    result['model_guided_reachable_views']['feasible_requests']=[candidate(r) for r in planning.get('feasible_requests',[])[:6]]
    result['geometric_reorientation_hints']={k:v for k,v in hints.items() if k in ('scope','reason','checked_turns','robot_executed','GT_used','requires_RGB_relocalization_after_motion')}
    result['geometric_reorientation_hints']['options']=[candidate(r) for r in hints.get('options',[])[:8]]
    # Hidden-side options duplicate ranked options. Retain distinct suggestions
    # without sending their path reports and every repeated scope paragraph.
    result['geometric_reorientation_hints']['initial_hidden_face_options']=[candidate(r) for r in hints.get('initial_hidden_face_options',[])[:4]]
    result['planning_context_scope']='Bounded summaries of checked hypotheses, not a coverage or registration certificate. Full trace is local; chosen commands still require physical checks.'
    return result


def reorientation_hints(observation):
    """Geometric query results for the API policy; never an executed fallback."""
    planning=observation.get('model_guided_reachable_views') or {}
    if 'reorientation' in planning:return planning['reorientation']
    from motion.wrist_camera import orbit_pose
    from motion.view_ranking import novelty,diverse
    pose=np.asarray(observation['estimated_object_pose']);focus=np.asarray(observation['focus_xyz'])
    current_tilt=observation.get('holding_tilt_deg',0);current_yaw=observation.get('holding_yaw_deg',0)
    previous=observation.get('acquired_object_relative_views',[]);options=[];initial_hidden=[];local_options=[]
    yaws=sorted({float(current_yaw),0.,-90.,-45.,45.,90.}) if observation.get('holding_yaw_supported') else [float(current_yaw)]
    local_turns={(float(np.clip(current_tilt+d,-90,75)),float(current_yaw)) for d in (-15,15)}
    if observation.get('holding_yaw_supported'):
        local_turns|={(float(current_tilt),float(np.clip(current_yaw+d,-100,100))) for d in (-20,20)}
    turns=sorted({(t,y) for t in (-90.,-75.,-60.,-45.,-30.,-15.,0.,20.,35.,55.,75.) for y in yaws}|local_turns)
    for tilt,yaw in turns:
        if max(abs(tilt-current_tilt),abs(yaw-current_yaw))<3:continue
        turned,raised=pose_after_turn(pose,focus,current_tilt,current_yaw,tilt,yaw);candidates=[]
        for az in (-45.,-20.,0.,20.,45.):
            for el in (-30.,-18.,0.,20.):
                for distance in (.30,.36):
                    try:_,_,eye=orbit_pose(raised,az,el,distance)
                    except ValueError:continue
                    evidence=describe(eye,turned,previous);novel=evidence['nearest_acquired_direction_deg']
                    if novel is not None and novel<8:continue
                    movement=.002*abs(tilt-current_tilt)+.001*abs(yaw-current_yaw)
                    score=novelty(evidence)-movement
                    candidates.append({'holding_tilt_deg':tilt,'holding_yaw_deg':yaw,'azimuth_deg':az,
                        'elevation_deg':el,'distance_m':distance,'view_evidence':evidence,'geometry_score':score})
        if candidates:
            options.extend(diverse(candidates,2,score_key='geometry_score'))
            hidden=[dict(r,geometry_score=r['view_evidence']['back_facing_cosine']-.002*abs(tilt-current_tilt)-.003*abs(yaw-current_yaw)-.001*abs(r['azimuth_deg']))
                    for r in candidates if r['view_evidence']['back_facing_cosine']>=.25]
            if hidden:initial_hidden.append(max(hidden,key=lambda r:r['geometry_score']))
            if (tilt,yaw) in local_turns:
                key=(lambda r:r['view_evidence']['back_facing_cosine']) if observation.get('repair_target_region')=='initial_minus_z' else (lambda r:r['geometry_score'])
                local_options.append(max(candidates,key=key))
    # Keep different holding yaws. Four nearby tilts at one yaw all expose
    # the same physically unreachable camera sector and exhaust the budget.
    hidden_by_yaw={}
    for row in initial_hidden:
        key=row['holding_yaw_deg']
        if key not in hidden_by_yaw or row['geometry_score']>hidden_by_yaw[key]['geometry_score']:
            hidden_by_yaw[key]=row
    return {'scope':'Whole-object direction hypotheses, including lateral surfaces and quarter-turns. NOT a collision/IK certificate or measured new coverage; full physical paths must still be checked.',
        'reason':'Choose the specific missing part using RGB and model evidence. Initial -Z/table-facing suggestions are separate and apply only to that explicitly requested region.',
        'options':diverse(options,8,score_key='geometry_score'),
        'local_step_options':sorted(local_options,key=lambda r:r['view_evidence']['back_facing_cosine'] if observation.get('repair_target_region')=='initial_minus_z' else r['geometry_score'],reverse=True),
        'initial_hidden_face_options':sorted(hidden_by_yaw.values(),key=lambda r:r['geometry_score'],reverse=True)[:4]}


def correspondence_support(source, latest_step=None):
    """Load only accepted, causal RGB evidence; cached root exports are not authority."""
    source=Path(source);model=source
    try:
        history_file=source/'online_history.json'
        if history_file.exists():
            iterations=json.loads(history_file.read_text())
            if iterations:model=source/iterations[-1]['model_dir']
        calibration_file=model/'inputs/cameras.json'
        calibration=json.loads(calibration_file.read_text()) if calibration_file.exists() else {}
        measurement=calibration.get('_measurement_io',{})
        exported=model/'measurement_points.npz'
        evidence_file=model/'measurement_evidence.json'
        evidence=json.loads(evidence_file.read_text()) if evidence_file.exists() else {}
        location=(calibration.get('_rgb_surface_evidence') or measurement.get('mvs')
                  or evidence.get('rgb_stereo_constraints',{}).get('directory'))
        if not location:
            if exported.exists():raise ValueError('RGB measurement export lacks fusion provenance')
            return None,{'status':'unavailable'}
        root=Path(location)
        if not root.is_absolute():root=model/root
        protocol=json.loads((root/'protocol.json').read_text())
        if protocol.get('GT_used_for_generation') is not False or protocol.get('sensor_depth_used') is not False:
            raise ValueError('Correspondence evidence lacks RGB-only provenance')
        if protocol.get('learned_depth_used'):raise ValueError('Classical RGB correspondence support required')
        cutoff=measurement.get('cutoff',evidence.get('acquisition_cutoff_step'))
        if type(cutoff) is not int or cutoff<0:raise ValueError('Missing RGB evidence acquisition cutoff')
        steps=[r.get('step',r.get('source_record',{}).get('step',-1)) for r in protocol.get('records',[])]
        if any(type(step) is not int or step<0 or step>cutoff for step in steps):
            raise ValueError('RGB evidence record exceeds its declared acquisition cutoff')
        if latest_step is not None and cutoff>latest_step:
            raise ValueError('Correspondence evidence contains future observations')
        original=root/'target_points.npz';original_digest=hashlib.sha256(original.read_bytes()).hexdigest()
        path=exported if exported.exists() else original
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        expected=(evidence.get('measurement_points_sha256') if exported.exists()
                  else calibration.get('rgb_plane_hypotheses',{}).get('target_points_sha256'))
        if digest!=original_digest or (expected is not None and digest!=expected):
            raise ValueError('Correspondence point hash differs from accepted fusion/calibration')
        return path,{'status':'available','source':'Accepted calibrated RGB fusion',
            'path':str(path),'sha256':digest,'acquisition_cutoff_step':cutoff,
            'sensor_depth_used':False,'GT_used':False}
    except (OSError,ValueError,TypeError,KeyError) as error:
        return None,{'status':'rejected','reason':str(error)}


class ModelViewEvidence:
    def after_observed_turn(self,eye_world,pose,safety,left,right,camera):
        """Predict the registration bridge AFTER the continuously observed turn.

        This updates no measured coverage. Execution must register the turn's
        endpoint before starting the final observer movement.
        """
        import copy
        result=copy.copy(self)
        eye=(np.asarray(eye_world)-pose[:3,3])@pose[:3,:3]
        world=self.points@pose[:3,:3].T+pose[:3,3]
        visible=self.self_visible(eye)&self.robot_unoccluded(eye_world,world,safety,left,right)
        if camera is not None:visible&=in_camera_frame(world,eye_world,camera)
        result.registration_visible=visible
        result.registration_reference={'source':'predicted_observed_turn_endpoint','measured':False,
            'requires_physical_registration_before_camera_motion':True}
        return result

    def __init__(self,mesh_path,records,source,samples=320):
        import trimesh
        self.mesh=trimesh.load(mesh_path,force='mesh',process=False)
        self.points,ids=trimesh.sample.sample_surface(self.mesh,samples,seed=23)
        self.normals=self.mesh.face_normals[ids];self.seen=np.zeros(samples,bool)
        self.image_supported=np.zeros(samples,bool);self.observed_views=[]
        self.registration_reference=None;self.registration_visible=np.zeros(samples,bool)
        self.unrecovered_points=np.empty((0,3));self.rgb_witness_count=0
        self.ray_query=None
        try:
            from geometry.model_ray_visibility import ModelRayVisibility
            self.ray_query=ModelRayVisibility(self.mesh.vertices,self.mesh.faces)
        except ImportError:pass  # Retain trimesh's CPU ray path when Embree is absent.
        self.rear=self.normals[:,2]<-.5
        self.support_definition='Predicted foreground masks + model visibility + two calibrated rays with one-pixel uncertainty below 2 mm; ray geometry alone does not prove correspondence'
        self.previous=history(records)
        for r in records:
            if not registered_observation(r) or not r.get('mask_npy'):continue
            from runtime.result_paths import resolve_sensor_path
            path=resolve_sensor_path(r['mask_npy'],source)
            mask=np.load(path).astype(bool);pose=transform(r['object_pos_xyz'],r['object_quat_wxyz'])
            eye=(np.array(r['camera_pos_xyz'])-pose[:3,3])@pose[:3,:3]
            visible=self.self_visible(eye)
            world=self.points@pose[:3,:3].T+pose[:3,3];uv,z=project(world,r);xy=np.rint(uv).astype(int)
            good=visible&(z>.005)&(xy[:,0]>=0)&(xy[:,0]<mask.shape[1])&(xy[:,1]>=0)&(xy[:,1]<mask.shape[0])
            ids=np.flatnonzero(good);supported=np.zeros(samples,bool)
            supported[ids]=mask[xy[ids,1],xy[ids,0]]
            self.image_supported|=supported
            fx=min(r['intrinsics'][:2])
            for reference in self.observed_views:
                self.seen|=supported&metric_stereo_support(eye,self.points,z,fx,reference)
            self.observed_views.append({'eye':eye.copy(),'depth':z.copy(),'fx':fx,'supported':supported.copy()})
            # Retain the most recent physical wrist keyframe separately from
            # accumulated coverage. A far-away unseen face may offer no visual
            # bridge to the current view even if it has high novelty.
            if r.get('camera')=='wrist_right' and (self.registration_reference is None or r['step']>=self.registration_reference['step']):
                self.registration_visible=supported
                self.registration_reference={'step':r['step'],'camera':r['camera']}
        self.stereo_supported=self.seen.copy()
        measured,self.correspondence_evidence=correspondence_support(source,max((r['step'] for r in records),default=None))
        self.has_correspondence_support=False
        self.sensor_depth_used=any(r.get('depth_npy') for r in records)
        points=None
        if self.sensor_depth_used:
            from sensing.measured_depth import object_surfaces
            points,normals,_=object_surfaces(records,source)
            self.correspondence_evidence={'status':'available' if len(points) else 'unavailable',
                'source':'Registered camera-Z in initial object frame','sensor_depth_used':True,'GT_used':False,
                'acquisition_cutoff_step':max((r['step'] for r in records),default=None)}
            # Depth provides metric surface evidence from one view; requiring
            # an RGB stereo baseline would discard valid measured geometry.
            self.seen=self.image_supported.copy()
            self.support_definition='Current model visibility and predicted RGB mask AND within 2.5 mm of registered camera-Z surface'
        elif measured is not None:
            with np.load(measured,allow_pickle=False) as cloud:points=cloud['xyz']
        if points is not None:
            from scipy.spatial import cKDTree
            if points.ndim!=2 or points.shape[1]!=3:raise ValueError('RGB correspondence points must be Nx3')
            points=points[np.isfinite(points).all(axis=1)]
            if len(points):proximity,nearest=cKDTree(points).query(self.points)
            else:proximity=np.full(samples,np.inf)
            # A point merely projecting into a foreground mask does not prove
            # that its hypothesized depth has ever been measured from RGB.
            self.seen&=proximity<=.0025
            if self.sensor_depth_used and len(points):self.seen&=np.einsum('ij,ij->i',self.normals,normals[nearest])>.6
            if not self.sensor_depth_used:self.support_definition+=' AND within 2.5 mm of calibrated RGB correspondence points'
            self.has_correspondence_support=bool(len(points))
            self.correspondence_evidence['finite_points']=len(points)
            if len(points):
                # Missing parts cannot be sampled from the generated mesh.
                # Keep a bounded, voxel-deduplicated sample of acquired RGB
                # points independently of the generated surface.
                _,indices=np.unique(np.floor(points/.001).astype(np.int64),axis=0,return_index=True)
                witnesses=points[np.sort(indices)]
                if len(witnesses)>512:
                    witnesses=witnesses[np.random.default_rng(23).choice(len(witnesses),512,replace=False)]
                generated,_=trimesh.sample.sample_surface(self.mesh,30000,seed=23)
                self.rgb_witness_count=len(witnesses)
                self.unrecovered_points=witnesses[cKDTree(generated).query(witnesses)[0]>.0025]
                self.correspondence_evidence.update(witnesses=self.rgb_witness_count,
                    unrecovered_witnesses=len(self.unrecovered_points),witness_voxel_m=.001,
                    recovery_threshold_m=.0025,scope='Sampled observed surface consistency; neither true area nor proof of correct pose/depth.')

    def self_visible(self,eye):
        rays=self.points-eye;dist=np.linalg.norm(rays,axis=1);rays/=np.maximum(dist[:,None],1e-12)
        facing=np.sum(self.normals*(-rays),axis=1)>.25
        ids=np.flatnonzero(facing);answer=np.zeros(len(self.points),bool)
        if not len(ids):return answer
        if self.ray_query is not None:
            answer[ids]=self.ray_query.visible(eye,self.points[ids],tolerance_m=.0015)
            return answer
        locations,ray_ids,_=self.mesh.ray.intersects_location(np.tile(eye,(len(ids),1)),rays[ids],multiple_hits=False)
        error=np.linalg.norm(locations-self.points[ids[ray_ids]],axis=1)
        answer[ids[ray_ids[error<.0015]]]=True
        return answer

    @staticmethod
    def robot_unoccluded(eye_world,world,safety,left,right):
        rays=world-eye_world;length=np.linalg.norm(rays,axis=1);rays/=np.maximum(length[:,None],1e-12)
        blocked=np.zeros(len(world),bool)
        for arm,joints in [(0,left),(1,right)]:
            centers,radii,labels=safety.envelopes(joints,arm)
            # The observer's own mounted camera sphere is not a lens occluder.
            keep=np.array([arm==0 or label!='wrist_camera' for label in labels],dtype=bool);centers=centers[keep];radii=radii[keep]
            delta=centers-eye_world;t=rays@delta.T
            perpendicular=np.maximum(0,np.sum(delta*delta,axis=1)[None,:]-t*t)
            blocked|=np.any((t>.045)&(t<length[:,None]-.002)&(perpendicular<radii[None,:]**2),axis=1)
        return ~blocked

    def score(self,eye_world,pose,safety,left,right,camera=None):
        eye_world=np.asarray(eye_world);eye=(eye_world-pose[:3,3])@pose[:3,:3]
        world=self.points@pose[:3,:3].T+pose[:3,3]
        visible=self.self_visible(eye)&self.robot_unoccluded(eye_world,world,safety,left,right)
        if camera is not None:visible&=in_camera_frame(world,eye_world,camera)
        new=visible&~self.seen
        missing_visible=np.zeros(len(self.unrecovered_points),bool)
        if len(self.unrecovered_points):
            points=self.unrecovered_points;distance=np.linalg.norm(points-eye,axis=1)
            if self.ray_query is not None:hit=self.ray_query.first_hit_distance(eye,points,extra_distance_m=0)
            else:
                hit=np.full(len(points),np.nan);rays=(points-eye)/np.maximum(distance[:,None],1e-12)
                locations,ids,_=self.mesh.ray.intersects_location(np.tile(eye,(len(points),1)),rays,multiple_hits=False)
                hit[ids]=np.linalg.norm(locations-eye,axis=1)
            # A ray with no generated hit is useful here: this is observed
            # geometry absent from the mesh, not a hole to silently ignore.
            missing_visible=(~np.isfinite(hit))|(hit>=distance-.0015)
            missing_visible&=self.robot_unoccluded(eye_world,points@pose[:3,:3].T+pose[:3,3],safety,left,right)
            if camera is not None:
                missing_visible&=in_camera_frame(points@pose[:3,:3].T+pose[:3,3],eye_world,camera)
        report=describe(eye_world,pose,self.previous)
        stereo_completion=np.zeros(len(self.points),bool)
        direct_depth=bool((camera or {}).get('sensor_depth_used',getattr(self,'sensor_depth_used',False)))
        if camera is not None and not direct_depth:
            depth=((world-eye_world)@camera['rotation'])[:,2];fx=min(camera['intrinsics'][:2])
            for reference in getattr(self,'observed_views',[]):
                stereo_completion|=metric_stereo_support(eye,self.points,depth,fx,reference)
        stereo_completion&=visible&~self.seen
        shared=int((visible&self.registration_visible).sum())
        overlap=shared/max(1,int(visible.sum()))
        report.update(registration_reference=self.registration_reference,
            predicted_shared_reference_samples=shared,predicted_reference_overlap_fraction=float(overlap),
            registration_bridge_plausible=(shared>=6 and overlap>=.2) if self.registration_reference else None,
            registration_scope='Geometric common visibility with the declared registration_reference (acquired keyframe or predicted observed-turn endpoint); at least six sampled model points and 20% of candidate-visible points. Predicted endpoints require actual registration before camera motion. This heuristic is not a correspondence or pose certificate.')
        report.update(predicted_visible_model_fraction=float(visible.mean()),
            predicted_new_model_fraction=float(new.mean()),
            predicted_stereo_completion_fraction=float(stereo_completion.mean()),
            stereo_completion_scope='RGB-only triangulation proxy; disabled for direct depth. Registration overlap remains required.',
            predicted_unseen_model_fraction=float((visible&~getattr(self,'image_supported',self.seen)).mean()),
            image_supported_model_fraction=float(getattr(self,'image_supported',self.seen).mean()),
            predicted_new_rear_model_fraction=float((new&self.rear).sum()/max(1,self.rear.sum())),
            observed_supported_model_fraction=float(self.seen.mean()),
            observed_support_definition=self.support_definition,
            camera_frustum_checked=camera is not None,
            correspondence_evidence=self.correspondence_evidence,
            observed_unrecovered_RGB_fraction=len(self.unrecovered_points)/max(1,self.rgb_witness_count),
            predicted_visible_unrecovered_RGB_fraction=float(missing_visible.sum()/max(1,self.rgb_witness_count)),
            sensor_depth_used=getattr(self,'sensor_depth_used',False),
            candidate_sensor_depth_used=direct_depth,
            predicted_visible_unrecovered_measured_fraction=float(missing_visible.sum()/max(1,self.rgb_witness_count)),
            missing_geometry_scope='Observed RGB/RGB-D witnesses outside current mesh support, with generated-mesh/robot occlusion tests; uncertain estimated geometry, not GT coverage. Legacy RGB-named fractions refer to the declared evidence modality.',
            visibility_scope='Current generated mesh self-occlusion + conservative URDF sphere occlusion; estimated poses and predicted masks, no GT. Not measured complete coverage.')
        return report


def in_camera_frame(points,eye,camera):
    """Projection bounds from calibrated optical axes, not a direction-only cone."""
    pc=(np.asarray(points)-eye)@np.asarray(camera['rotation'])
    fx,fy,cx,cy=camera['intrinsics'];height,width=camera['image_shape']
    uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*[fx,fy]+[cx,cy]
    return (pc[:,2]>.01)&np.isfinite(uv).all(axis=1)&(uv[:,0]>=1)&(uv[:,0]<width-1)&(uv[:,1]>=1)&(uv[:,1]<height-1)


def load_records(source):
    from reconstruction import load_observations
    file=source/'observations.jsonl'
    return load_observations(file) if file.exists() else []


def acquisition_gain(mesh_path,previous,acquired,source,*,geometry_accepted=False,initial_back=False,samples=320):
    """Compare acquired RGB on one frozen mesh; never infer gain from motion.

    Zero model-sample gain is inconclusive for an untrusted shape: a missing
    part cannot be sampled from that shape. Such a view remains available to
    the bounded model-update loop. Repeated optical poses request replanning.
    """
    previous=[r for r in previous if registered_observation(r)]
    valid=[r for r in acquired if registered_observation(r) and r.get('mask_npy')]
    report={'GT_read':False,'sensor_depth_used':False,'quality_pass':False,
        'scope':'Change in predicted-mask support of fixed generated-surface samples. Stereo ray geometry is not a measured correspondence or true-surface coverage certificate.'}
    if not valid:return {**report,'status':'unregistered','action':'relocalize'}
    cutoff=max((r['step'] for r in previous),default=-1)
    if any(r['step']<=cutoff for r in valid):raise ValueError('Acquisition gain needs strictly newer observations')
    def optical_pose(r):
        return np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
    old_poses=[(r,optical_pose(r)) for r in previous]
    novel=[]
    for record in valid:
        pose=optical_pose(record)
        duplicate=any(np.allclose(record['intrinsics'],r['intrinsics'],rtol=1e-4,atol=1e-3)
            and np.linalg.norm(pose[:3,3]-old[:3,3])<.001
            and Rotation.from_matrix(pose[:3,:3].T@old[:3,:3]).magnitude()<np.radians(1)
            for r,old in old_poses)
        novel.append(not duplicate)
    report.update(previous_cutoff_step=cutoff,acquired_steps=sorted({r['step'] for r in valid}),
        new_optical_views=sum(novel),registered_views=len(valid))
    if not any(novel):return {**report,'status':'repeated_optical_pose','action':'replan'}
    if any(r.get('depth_npy') for r in previous+valid):
        from sensing.measured_depth import measured_acquisition_gain
        return {**report,**measured_acquisition_gain(previous,valid,source,initial_back)}
    mesh_path=Path(mesh_path)
    if not mesh_path.is_file():return {**report,'status':'no_model','action':'inspect'}
    digest=hashlib.sha256(mesh_path.read_bytes()).hexdigest()
    before=ModelViewEvidence(mesh_path,previous,Path(source),samples=samples)
    after=ModelViewEvidence(mesh_path,previous+valid,Path(source),samples=samples)
    if hashlib.sha256(mesh_path.read_bytes()).hexdigest()!=digest:raise ValueError('Mesh changed during gain evaluation')
    np.testing.assert_array_equal(before.points,after.points)
    image_gain=after.image_supported&~before.image_supported
    stereo_gain=after.stereo_supported&~before.stereo_supported
    measured_gain=after.seen&~before.seen
    region=after.rear if initial_back else np.ones(samples,bool)
    count=int(((image_gain|stereo_gain)&region).sum());minimum=max(3,int(np.ceil(samples*.01)))
    report.update(model_sha256=digest,samples=samples,new_image_samples=int(image_gain.sum()),
        new_stereo_ray_samples=int(stereo_gain.sum()),
        new_RGB_supported_samples=int(measured_gain.sum()) if after.has_correspondence_support else None,
        new_initial_back_samples=int(((image_gain|stereo_gain)&after.rear).sum()),
        target_region='initial_minus_Z' if initial_back else 'whole_generated_object',
        target_new_samples=count,minimum_new_samples=minimum,
        threshold_scope='Engineering noise threshold, not an asset-accuracy acceptance threshold',
        before_image_samples=int(before.image_supported.sum()),after_image_samples=int(after.image_supported.sum()),
        before_stereo_samples=int(before.stereo_supported.sum()),after_stereo_samples=int(after.stereo_supported.sum()))
    if count>=minimum:return {**report,'status':'sampled_evidence_gain','action':'update_model'}
    # Geometry not yet supported: reject a repeated pose, but do not reject a
    # genuinely new view just because the missing part is absent from the mesh.
    return {**report,'status':'no_sampled_gain' if geometry_accepted else 'inconclusive_for_incorrect_geometry',
        'action':'replan' if geometry_accepted else 'inspect'}
