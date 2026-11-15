"""Build an optional, causally acquired RGB measurement seed for the code agent."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
SEED_CODE='''import bpy
# MeasuredObject is provided by the trusted RGB measurement wrapper.
obj = bpy.data.objects["MeasuredObject"]
for face in obj.data.polygons:
    face.use_smooth = True
'''


def clean_reference_fit(mesh,calibration,inputs):
    from geometry.rgb_silhouette_fit import silhouette
    rows=[]
    for view in calibration['views']:
        if view.get('phase')!='pregrasp':continue
        observed=np.asarray(Image.open(Path(inputs)/view['mask']))>127
        rendered=silhouette(mesh.vertices,mesh.faces,view)
        rows.append({'view_id':view['id'],'iou':float((observed&rendered).sum()/max(1,(observed|rendered).sum()))})
    return rows


def prepare_code_constraints(source,output,calibration,snapshot,mvs,cutoff):
    """Code hypotheses constrained by the same RGB; no carved seed or GT."""
    from geometry.rgb_plane_evidence import inspect_planes
    protocol=json.loads((Path(mvs)/'protocol.json').read_text())
    if protocol.get('GT_used_for_generation') is not False or protocol.get('sensor_depth_used') is not False:
        raise ValueError('Code constraints require audited RGB-only stereo')
    declaration=json.loads((Path(snapshot)/'snapshot.json').read_text())
    clean={tuple(k) for k in declaration['clean_reference_keys']}
    calibration['color_observations']=[dict(r['source_record'],clean_geometry_reference=(r['step'],r['camera']) in clean) for r in protocol['records']]
    calibration['_measurement_io']={'snapshot':str(snapshot),'mvs':str(mvs),'source':str(source),'cutoff':cutoff,'part_fits':[],
        'surface_backend':'RGB_constrained_code_hypothesis'}
    calibration['_rgb_surface_evidence']=str(mvs)
    planes=inspect_planes(mvs,calibration['views'])
    calibration['rgb_plane_hypotheses']=planes
    (Path(output)/'rgb_plane_hypotheses.json').write_text(json.dumps(planes,indent=2))
    calibration['solid_tools']=True
    calibration.pop('measurement_mesh',None)
    calibration['task_instruction']=(
        'Build or update an editable metric Blender program from the calibrated RGB and acquired RGB-correspondence constraints. '
        'The scene starts empty; there is NO preloaded MeasuredObject. The previous authored program, when supplied, is an editable hypothesis. '
        'For manufactured planar regions use coherent metric solids and exact Boolean cuts for visible apertures/recesses. '
        'Use full plane equations and their image projections: statistical support rectangles are not physical boundaries, '
        'and an in-plane center coordinate is not a measured offset for another surface. '
        'Match clean-view outer asymmetry, inner openings and relief; distinguish actual cutouts from robot-occluded masks using original RGB. '
        'Use current signed silhouette and RGB surface residuals to correct parameters; do not compensate for wrong geometry with texture. '
        'This route uses explicit code/shape priors, not a fully measured dense surface. Keep hidden dimensions uncertain and request overlapping views. '
        'Neither reference assets nor evaluation geometry are available.')
    evidence={'method':'RGB_correspondence_constrained_code_hypothesis','geometry_seed_loaded':False,
        'explicit_shape_prior':True,'acquisition_cutoff_step':cutoff,'input_count':len(protocol['records']),
        'source_observations_sha256':protocol['source_observations_sha256'],'GT_used':False,'sensor_depth_used':False,
        'plane_count':len(planes['planes']),'per_view_stereo_support':protocol.get('per_view_stereo_support',[]),
        'static_pose_repair':protocol.get('static_pose_repair')}
    (Path(output)/'measurement_evidence.json').write_text(json.dumps(evidence,indent=2))
    return evidence


def prepare_measurement_seed(source,output,calibration,code_only=False):
    from geometry.rgb_visual_hull import reconstruct
    source=Path(source);output=Path(output);started=time.monotonic()
    geometry=json.loads((source/'vision/initial_geometry.json').read_text())
    if not code_only and geometry.get('method')=='RGB_calibrated_table_supported_cuboid_prior':
        from geometry.cuboid_measurement_seed import prepare_cuboid_seed
        return prepare_cuboid_seed(source,output,calibration,geometry)
    acquired=[json.loads(x) for x in (source/'observations.jsonl').read_text().splitlines() if x.strip()]
    cutoff=max(r['step'] for r in acquired)
    raw_snapshot=output/'measurement_raw_inputs'
    snapshot=output/'measurement_inputs'
    pose_repair=os.getenv('RGB_MVS_POSE_REPAIR','static_map')
    if pose_repair not in ('static_map','none'):raise ValueError('RGB_MVS_POSE_REPAIR must be static_map or none')
    with (output/'measurement.log').open('w') as log:
        subprocess.run([sys.executable,str(ROOT/'scripts/freeze_rgb_observations.py'),
            '--source',str(source),'--output',str(raw_snapshot),'--through-step',str(cutoff)],stdout=log,stderr=log,check=True)
        subprocess.run([sys.executable,str(ROOT/'scripts/stabilize_rgb_reference_poses.py'),
            '--source',str(raw_snapshot),'--output',str(snapshot),'--all-stationary'],stdout=log,stderr=log,check=True)
        subprocess.run([sys.executable,str(ROOT/'scripts/reconstruct_rgb_mvs.py'),
            '--source',str(snapshot),'--phase','all','--max-views',os.getenv('RGB_MVS_MAX_VIEWS','24'),
            '--view-selection',os.getenv('RGB_MVS_VIEW_SELECTION','overlap_groups'),
            '--gpu',os.getenv('RGB_MVS_GPU','3'),*(['--static-map-poses'] if pose_repair=='static_map' else [])],stdout=log,stderr=log,check=True)
    # The code agent must render with the same visually stabilized poses used
    # by stereo; keep the already selected image crops and their intrinsics.
    from sensing.vision_geometry import transform
    stabilized={(r['step'],r['camera']):r for r in map(json.loads,(snapshot/'observations.jsonl').read_text().splitlines())}
    mvs=snapshot/'evaluation/rgb_mvs_all'
    protocol=json.loads((mvs/'protocol.json').read_text())
    calibration['RGB_registration']=protocol.get('static_pose_repair')
    # Renderer, texture and stereo must agree on any accepted RGB pose repair.
    stabilized.update({(r['step'],r['camera']):r['source_record'] for r in protocol['records']})
    declared_clean={tuple(k) for k in json.loads((snapshot/'snapshot.json').read_text())['clean_reference_keys']}
    for view in calibration['views']:
        rec=stabilized[(view['capture_index'],view['source_camera'])]
        object_pose=transform(rec['object_pos_xyz'],rec['object_quat_wxyz'])
        camera_pose=transform(rec['camera_pos_xyz'],rec['camera_quat_wxyz'])
        relative=np.linalg.inv(object_pose)@camera_pose
        view.update(camera_position_object=relative[:3,3].tolist(),camera_rotation_ros_to_object=relative[:3,:3].tolist(),
            object_rotation_to_world=object_pose[:3,:3].tolist(),object_pose_source=rec['object_pose_source'])
        if view['phase']=='pregrasp' and (view['capture_index'],view['source_camera']) not in declared_clean:
            view['phase']='pregrasp_occluded'
    if code_only:
        evidence=prepare_code_constraints(source,output,calibration,snapshot,mvs,cutoff)
        evidence['elapsed_s']=time.monotonic()-started
        (output/'measurement_evidence.json').write_text(json.dumps(evidence,indent=2))
        return None,evidence
    part_manifest=source/'vision/part_fits.json';part_fits=[]
    if part_manifest.exists():
        declaration=json.loads(part_manifest.read_text())
        if declaration.get('GT_read') is not False or declaration.get('sensor_depth_used') is not False:raise ValueError('Untrusted local part provenance')
        if cutoff>=declaration['available_after_step']:part_fits=declaration['part_fits']
    mesh,_,evidence=reconstruct(snapshot,mvs_directory=mvs,part_fits=part_fits)
    protocol=json.loads((mvs/'protocol.json').read_text())
    surface_mode=os.getenv('RGB_MVS_SURFACE','carving')
    if surface_mode not in ('carving','adaptive_poisson'):raise ValueError('Unknown RGB_MVS_SURFACE')
    from geometry.rgb_surface_selection import poisson_readiness,accept_surface,bidirectional_rgb_support,surface_evidence_conflict,rgb_support_preserved
    from scipy.spatial import cKDTree
    import trimesh
    measured=np.load(mvs/'target_points.npz')['xyz'];tree=cKDTree(measured)
    def supported_fraction(candidate):
        points,_=trimesh.sample.sample_surface(candidate,1000,seed=23)
        return float((tree.query(points)[0]<=.0025).mean())
    surface={'requested_mode':surface_mode,'selected':'silhouette_rgb_carving','readiness':poisson_readiness(protocol),'GT_used':False}
    if surface_mode=='adaptive_poisson' and surface['readiness']['eligible']:
        from geometry.rgb_poisson_geometry import reconstruct_poisson
        try:
            candidate,poisson_evidence=reconstruct_poisson(snapshot,mvs,output/'poisson_candidate',part_fits=part_fits)
            candidate.export(output/'poisson_candidate/measured_mesh.ply')
            before=clean_reference_fit(mesh,calibration,output/'inputs');after=clean_reference_fit(candidate,calibration,output/'inputs')
            old_support=supported_fraction(mesh);new_support=supported_fraction(candidate)
            candidate_witnesses=bidirectional_rgb_support(candidate,measured)
            baseline_witnesses=bidirectional_rgb_support(mesh,measured)
            accepted=candidate.is_volume and accept_surface([r['iou'] for r in after],[r['iou'] for r in before],candidate_witnesses,baseline_witnesses)
            surface.update(candidate_clean_fit=after,carving_clean_fit=before,candidate_RGB_support=new_support,carving_RGB_support=old_support,
                candidate_accepted=bool(accepted),poisson_evidence=poisson_evidence)
            conflict=surface_evidence_conflict([r['iou'] for r in after],[r['iou'] for r in before],candidate_witnesses,baseline_witnesses)
            surface.update(candidate_bidirectional_support=candidate_witnesses,carving_bidirectional_support=baseline_witnesses,
                conflicting_RGB_evidence=conflict)
            if accepted:
                mesh=candidate;surface['selected']='RGB_bounded_poisson'
                evidence.update(initializer_method=evidence['method'],method='RGB_oriented_Poisson_bounded_by_clean_silhouettes',
                    vertices=len(mesh.vertices),faces=len(mesh.faces),signed_volume_m3=float(mesh.volume))
        except (ValueError,RuntimeError) as error:
            surface.update(candidate_accepted=False,meshing_failure_type=type(error).__name__,meshing_failure_reason=str(error)[:240],
                fallback='Retain partial carving geometry; candidate failure is not a quality pass.')
    evidence['surface_backend_selection']=surface
    evidence['static_pose_repair']=protocol.get('static_pose_repair')
    mesh.export(output/'measurement_candidate.ply')
    candidate_fit=clean_reference_fit(mesh,calibration,output/'inputs')
    selection={'candidate_clean_reference_fit':candidate_fit,'selection_uses_GT':False,'retained_previous':False}
    previous=source/'mesh.ply'
    if previous.exists():
        import trimesh
        prior=trimesh.load(previous,force='mesh',process=False)
        baseline=clean_reference_fit(prior,calibration,output/'inputs');selection['previous_clean_reference_fit']=baseline
        delta=np.array([r['iou'] for r in candidate_fit])-np.array([r['iou'] for r in baseline])
        candidate_support=bidirectional_rgb_support(mesh,measured);prior_support=bidirectional_rgb_support(prior,measured)
        selection.update(candidate_RGB_support=candidate_support,previous_RGB_support=prior_support)
        shape_regression=bool(len(delta) and (delta.mean()<-.015 or delta.min()<-.03))
        support_regression=not rgb_support_preserved(candidate_support,prior_support)
        if shape_regression or support_regression:
            mesh=prior;selection.update(retained_previous=True,clean_mask_regression=shape_regression,
                RGB_support_regression=support_regression,reason='New measurement loses supported silhouette or RGB geometry; keep the previous checkpoint and inspect evidence')
    path=output/'inputs/measurement_mesh.ply';mesh.export(path)
    shutil.copy2(mvs/'target_points.npz',output/'measurement_points.npz')
    import trimesh
    from scipy.spatial import cKDTree
    samples,_=trimesh.sample.sample_surface(mesh,1000,seed=23)
    measured=np.load(output/'measurement_points.npz')['xyz']
    support_distance=cKDTree(measured).query(samples)[0] if len(measured) else np.full(len(samples),np.inf)
    support={'sample_count':1000,'threshold_m':.0025,'supported_model_area_fraction':float((support_distance<=.0025).mean()),
        'interpretation':'Proximity to RGB-correspondence points, not GT surface coverage or a completeness certificate.'}
    support['bidirectional']=bidirectional_rgb_support(mesh,measured)
    evidence.update(acquisition_cutoff_step=cutoff,elapsed_s=time.monotonic()-started,
        stationarity_audit=str(snapshot/'stationarity.json'),
        input_count=len(protocol['records']),source_observations_sha256=protocol['source_observations_sha256'],checkpoint_selection=selection,rgb_surface_support=support,
        measurement_points_sha256=hashlib.sha256((output/'measurement_points.npz').read_bytes()).hexdigest(),
        per_view_stereo_support=protocol.get('per_view_stereo_support',[]))
    (output/'measurement_evidence.json').write_text(json.dumps(evidence,indent=2))
    calibration['measurement_mesh']={'filename':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'preloaded_object_name':'MeasuredObject','vertices':len(mesh.vertices),'faces':len(mesh.faces),
        'acquisition_cutoff_step':cutoff,'source':'Calibrated RGB correspondences and predicted silhouettes only; no sensor depth or GT.',
        'rgb_surface_support':support,'measurement_update_retained_previous':selection['retained_previous'],
        'per_view_stereo_support':protocol.get('per_view_stereo_support',[]),
        'uncertainty':'Unseen surfaces, segmentation, pose error and weak texture remain uncertain. Do not infer completeness from mesh closure.'}
    calibration['measurement_mesh']['conflicting_RGB_evidence']=surface.get('conflicting_RGB_evidence',False)
    if surface.get('conflicting_RGB_evidence'):
        calibration['task_instruction']=calibration.get('task_instruction','')+'\nRGB evidence conflict: a surface improves both stereo precision and recall but contradicts clean masks. Do not reverse geometry merely to satisfy one signal. Acquire a calibrated overlapping view and inspect mask/pose consistency; local edits cannot resolve this evidence conflict.'
    calibration['_measurement_io']={'snapshot':str(snapshot),'mvs':str(mvs),'source':str(source),'cutoff':cutoff,'part_fits':part_fits,
        'surface_backend':surface['selected'] if not selection['retained_previous'] else 'previous_checkpoint'}
    declaration=json.loads((snapshot/'snapshot.json').read_text());clean_keys={tuple(k) for k in declaration['clean_reference_keys']}
    calibration['color_observations']=[dict(r['source_record'],clean_geometry_reference=(r['step'],r['camera']) in clean_keys) for r in protocol['records']]
    calibration['task_instruction']=(calibration.get('task_instruction','')+
        ' The wrapper preloads MeasuredObject, a metric mesh derived from acquired RGB stereo and silhouettes. '+
        'Use bpy.data.objects["MeasuredObject"] to inspect or edit its vertices. Preserve measured asymmetric geometry; '+
        'do not replace it with a category prototype or mirrored limb primitives. Do not clear the scene. '+
        'For a visibly smooth convex LOCAL part that stereo carved incorrectly, fit_visible_part can ground and segment that part in calibrated clean RGB, fit a metric ellipsoid, and stage a constrained seed repair. Use it only when the images support that shape; it is an explicit local shape prior, not full-object measurement. Then execute_and_evaluate to verify the resulting geometry. '+
        'An unchanged geometry checkpoint is appropriate if the evidence supports it; report remaining errors and request informative views. '+
        'Inspect per_view_stereo_support: seeing a textured back image does NOT mean its geometry was reconstructed. '+
        'If a missing region has near-zero stereo support, acquire another overlapping view of that SAME region, preferably keeping the left holding orientation and changing the right camera direction by 12-25 degrees. '+
        'Do not repeatedly switch to distant unrelated directions: stereo needs overlapping parallax observations. '+
        'Every execution starts from the CURRENT measurement seed. Previous code is an edit recipe, not an additional mesh to import.')
    return SEED_CODE,evidence


def prepare_depth_seed(source,output,calibration):
    """Explicit RGB-D alternative to the RGB-only initializer, using this cutoff."""
    from reconstruction import load_observations
    source=Path(source);output=Path(output)
    records=load_observations(source/'observations.jsonl')
    if not records or any(r.get('sensor_mode')!='rgbd' for r in records):
        raise ValueError('rgbd-mesh requires an explicitly declared RGB-D episode')
    # Model review uses a bounded selection of images. Numeric completion must
    # still check ALL acquired, registered records at this causal cutoff.
    calibration['measured_completion_observations']=completion_check_records(records)
    mesh,points,colors,evidence=fuse_measured_depth(records,
        voxel=float(os.getenv('RGBD_FUSION_VOXEL_M','.001')),
        depth_sampling=os.getenv('RGBD_DEPTH_SAMPLING','nearest'))
    seed=output/'inputs/measurement_mesh.ply';mesh.export(seed)
    np.savez_compressed(output/'measurement_points.npz',xyz=points,rgb=colors)
    evidence.update(acquisition_cutoff_step=max(r['step'] for r in records),
        source_observations_sha256=hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest())
    (output/'measurement_evidence.json').write_text(json.dumps(evidence,indent=2))
    calibration['measurement_mesh']={'filename':seed.name,'sha256':hashlib.sha256(seed.read_bytes()).hexdigest(),
        'preloaded_object_name':'MeasuredObject','vertices':len(mesh.vertices),'faces':len(mesh.faces),
        'source':'Registered measured camera-Z TSDF; partial surface, no target CAD or target truth pose',
        'acquisition_cutoff_step':evidence['acquisition_cutoff_step'],'sensor_depth_used':True}
    calibration['measurement_mesh']['completion_record_count']=len(calibration['measured_completion_observations'])
    calibration['measurement_mesh']['observed_normal_support']=evidence.get('observed_normal_support')
    calibration['measurement_mesh']['unknown_space_filled']=evidence.get('unknown_space_filled')
    calibration['task_instruction']=calibration.get('task_instruction','')+(
        ' The wrapper preloads MeasuredObject from measured camera depth and estimated object poses. '
        'Edit this mesh or its parts in Blender; preserve supported mouth, limb separation, apertures and asymmetric surfaces. '
        'Open boundaries indicate missing measured surface, not necessarily a physical hole. '
        'Use acquired evidence to repair missing visible surfaces; do not blindly close a real aperture or erase a limb gap. '
        'A small unobserved contact patch may receive a separately labeled inferred continuation when the surrounding shape supports it. '
        'Implement and render any such continuation before describing it as completed; naming an inferred region alone does not fill a hole. '
        'Large uncertain regions need additional evidence. Separate inferred completion from measured geometry and never count it as measured coverage. '
        'Metric depth does not measure intrinsic albedo; use the acquired RGB for materials and request missing rear observations.')
    return SEED_CODE.replace('trusted RGB measurement','trusted RGB-D measurement'),evidence


def fuse_measured_depth(records,voxel=.001,depth_sampling='nearest'):
    """Fuse measured camera-Z with estimated poses; leave unknown space open.

    Unknown volume is excluded from marching cubes instead of supplying a
    positive back wall. This produces partial surfaces, not watertight guesses.
    """
    import cv2,trimesh
    if not np.isfinite(voxel) or not .00025<=voxel<=.004:
        raise ValueError('Measured fusion voxel size must be finite and within 0.25..4 mm')
    from geometry.projective_depth import sample_inverse_depth
    if depth_sampling not in ('nearest','inverse_bilinear'):raise ValueError('Unknown depth sampler')
    from scipy.ndimage import minimum_filter
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    from sensing.measured_depth import surface_packet,depth_allowed,measurement_pose_allowed,spatial_measurement_support,anchored_measurement_support
    from sensing.vision_geometry import transform,project
    kept=[];points=[];colors=[];normals=[];isolation=[];component_gate=[];anchor=np.empty((0,3))
    for r in records:
        if not r.get('depth_npy'):continue
        if not depth_allowed(r.get('sensor_mode'),r['camera']):raise ValueError('Undeclared depth input')
        if not measurement_pose_allowed(r):continue
        if r.get('phase')!='pregrasp' and r.get('registration_valid') is not True:continue
        rgb=np.asarray(Image.open(r['rgb']).convert('RGB'));mask=np.load(r['mask_npy']).astype(bool);depth=np.load(r['depth_npy'])
        p,n,c=surface_packet([r],[rgb],[mask],[depth])
        supported=spatial_measurement_support(p)
        if not supported.all():
            isolation.append({'step':r['step'],'camera':r['camera'],'deferred_samples':int((~supported).sum()),
                'input_samples':len(p),'reason':'Fewer than three measured samples within 8 mm; retain raw evidence for later confirmation.'})
            # Remove these sensor rays too: excluded samples must not still
            # contribute free-space votes to the TSDF.
            uv,_=project(p[~supported],r)
            for x,y in np.rint(uv).astype(int):
                mask[max(0,y-3):y+4,max(0,x-3):x+4]=False
            p,n,c=p[supported],n[supported],c[supported]
        if len(p)<80:continue
        pose=transform(r['object_pos_xyz'],r['object_quat_wxyz']);local=(p-pose[:3,3])@pose[:3,:3]
        if r.get('phase')!='pregrasp' and len(anchor):
            connected=anchored_measurement_support(local,anchor)
            if not connected.all():
                component_gate.append({'step':r['step'],'camera':r['camera'],'deferred_samples':int((~connected).sum()),
                    'input_samples':len(local),'reason':'Detached measured component has no connection to the causal registered surface; retain raw evidence, do not expand the target volume.'})
                uv,_=project(p[~connected],r)
                for x,y in np.rint(uv).astype(int):mask[max(0,y-3):y+4,max(0,x-3):x+4]=False
                p,n,c,local=p[connected],n[connected],c[connected],local[connected]
                if len(p)<80:continue
        anchor=np.concatenate((anchor,local))
        _,ids=np.unique(np.floor(anchor/.003).astype(np.int64),axis=0,return_index=True);anchor=anchor[ids]
        points.append(local);colors.append(c);normals.append(n@pose[:3,:3]);kept.append((r,mask,depth,pose))
    if not points:raise ValueError('No registered measured depth surfaces')
    p=np.concatenate(points);c=np.concatenate(colors);lo=p.min(0)-4*voxel;hi=p.max(0)+4*voxel
    dims=np.ceil((hi-lo)/voxel).astype(int)+1
    if np.prod(dims)>6000000:raise ValueError('Measured volume exceeds bounded voxel budget')
    grid=np.stack(np.meshgrid(*[lo[i]+np.arange(dims[i])*voxel for i in range(3)],indexing='ij'),axis=-1).reshape(-1,3)
    field=np.zeros(len(grid),np.float32);weight=np.zeros(len(grid),np.uint16);trunc=4*voxel
    for r,mask,depth,pose in kept:
        # Filter sensor rays once per pixel, not once for every projected voxel.
        mask=cv2.erode((mask&np.isfinite(depth)&(depth>.03)&(depth<4.)).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        if r.get('robot_grippers') and mask.any():
            from geometry.robot_visibility import GripperVisibility
            from sensing.vision_geometry import camera
            t,k=camera(r);y,x=np.where(mask);d=depth[y,x]
            pc=np.c_[(x-k[0,2])*d/k[0,0],(y-k[1,2])*d/k[1,1],d]
            surface=pc@t[:3,:3].T+t[:3,3]
            mask[y,x]&=GripperVisibility(r).unoccluded(t[:3,3],surface)&(surface[:,2]>.751)
        world=grid@pose[:3,:3].T+pose[:3,3];uv,z=project(world,r);xy=np.rint(uv).astype(int);h,w=mask.shape
        good=(z>.03)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h);ids=np.flatnonzero(good)
        if depth_sampling=='inverse_bilinear':
            d,valid=sample_inverse_depth(depth,mask,uv[ids],max_jump_m=4*trunc)
        else:
            d=depth[xy[ids,1],xy[ids,0]];valid=mask[xy[ids,1],xy[ids,0]]&np.isfinite(d)&(d>.03)
        ids=ids[valid];d=d[valid]
        sdf=d-z[ids];band=sdf>=-trunc;ids=ids[band];value=np.clip(sdf[band]/trunc,-1,1)
        field[ids]+=value;weight[ids]+=1
    known=weight>0;field[known]/=weight[known];field[~known]=1
    valid=minimum_filter(known.reshape(tuple(dims)).astype(np.uint8),size=2,mode='constant')>0
    verts,faces,_,_=marching_cubes(field.reshape(tuple(dims)),level=0.,spacing=(voxel,)*3,mask=valid,allow_degenerate=False)
    verts+=lo
    # Explicitly require all eight corners of each extraction cell. The
    # marching-cubes mask alone is not a full observed-cell certificate.
    cell=np.floor((verts[faces].mean(axis=1)-lo)/voxel).astype(int)
    inside=np.all((cell>=0)&(cell<dims-1),axis=1);keep=inside.copy();known_grid=known.reshape(tuple(dims))
    for offset in np.ndindex(2,2,2):
        index=cell[inside]+offset
        keep[inside]&=known_grid[index[:,0],index[:,1],index[:,2]]
    mesh=trimesh.Trimesh(vertices=verts,faces=faces[keep],process=True)
    # Discard tiny disconnected depth-edge slivers; retain meaningful disjoint
    # parts, apertures and disconnected measured patches rather than filling.
    pieces=[m for m in mesh.split(only_watertight=False) if len(m.faces)>=20]
    if not pieces:raise ValueError('No stable measured surface component')
    mesh=trimesh.util.concatenate(pieces);dist,idx=cKDTree(p).query(mesh.vertices)
    mesh.visual.vertex_colors=np.c_[(c[idx]*255).clip(0,255).astype(np.uint8),np.full(len(idx),255,np.uint8)]
    _,normal_ids=np.unique(np.floor(p/.001).astype(np.int64),axis=0,return_index=True)
    measured_normals=np.concatenate(normals)[normal_ids]
    report={'method':'masked_measured_camera_Z_TSDF','voxel_m':voxel,'truncation_m':trunc,'views':len(kept),
        'depth_sampling':depth_sampling,'sampling_depth_continuity_m':4*trunc if depth_sampling=='inverse_bilinear' else None,
        'isolated_measurements_deferred':isolation,
        'detached_components_deferred':component_gate,
        'component_gate_scope':'Causal sensor surface connectivity, no generated-mesh bounding box or GT. Separate unseen parts require new identity/measurement support; raw images remain available.',
        'surface_samples':len(p),'vertices':len(mesh.vertices),'faces':len(mesh.faces),'unknown_space_filled':False,
        'sensor_depth_used':True,'GT_used':False,'vertex_to_observation_p95_m':float(np.quantile(dist,.95)),
        'observed_normal_support':{'voxel_m':.001,'sample_count':len(measured_normals),
            'initial_negative_z_samples':int((measured_normals[:,2]<-.5).sum()),
            'initial_negative_z_sample_fraction':float((measured_normals[:,2]<-.5).mean()),
            'scope':'Orientation of measured samples in the fixed initial frame. Not true surface area/completeness or semantic rear annotation.'},
        'limitations':'Ideal simulated depth is not real sensor accuracy. Partial surfaces remain open; silhouette errors, pose drift, reflectance and missing views remain possible.'}
    return mesh,p,c,report


def depth_free_space(points,records,clearance_m=.0015):
    """Conservative multi-camera free-space witnesses, including background rays.

    A missing/invalid depth or a robot-occluded ray is UNKNOWN, never free.
    The model does not participate in this decision. Same-camera duplicates
    cannot provide independent witnesses. Input points use the object frame.
    """
    import cv2
    from sensing.measured_depth import depth_allowed,measurement_pose_allowed
    from sensing.vision_geometry import transform,project
    from geometry.robot_visibility import GripperVisibility
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all() or clearance_m<.001:
        raise ValueError('Invalid points or depth uncertainty clearance')
    votes={};contradiction=np.zeros(len(points),bool)
    for r in records:
        if not r.get('depth_npy'):continue
        if not depth_allowed(r.get('sensor_mode'),r['camera']):raise ValueError('Undeclared depth input')
        if not measurement_pose_allowed(r):continue
        if not r.get('tracking_valid',False):continue
        if r.get('phase')!='pregrasp' and r.get('registration_valid') is not True:continue
        depth=np.load(r['depth_npy'],allow_pickle=False)
        valid=np.isfinite(depth)&(depth>.03)&(depth<4.)
        # Minimum depth over a small footprint prevents carving through mixed
        # foreground/background boundary pixels and narrow depth discontinuities.
        near=cv2.erode(np.where(valid,depth,0).astype(np.float32),np.ones((3,3),np.uint8))
        far=cv2.dilate(np.where(valid,depth,4).astype(np.float32),np.ones((3,3),np.uint8))
        pose=transform(r['object_pos_xyz'],r['object_quat_wxyz']);world=points@pose[:3,:3].T+pose[:3,3]
        uv,z=project(world,r);xy=np.rint(uv).astype(int);h,w=depth.shape
        good=(z>.03)&(xy[:,0]>=1)&(xy[:,0]<w-1)&(xy[:,1]>=1)&(xy[:,1]<h-1)
        ids=np.flatnonzero(good)
        if r.get('robot_grippers'):good[ids]&=GripperVisibility(r).unoccluded(r['camera_pos_xyz'],world[ids])
        elif r.get('robot_free_capture') is not True:continue
        ids=np.flatnonzero(good);n=near[xy[ids,1],xy[ids,0]];f=far[xy[ids,1],xy[ids,0]]
        free=np.zeros(len(points),bool);free[ids]=(n>.03)&(z[ids]<n-clearance_m)
        # Conflicting observed surfaces veto carving, but points behind a
        # foreground surface remain unknown rather than labelled occupied.
        contradiction[ids]|=(f<4)&(n>.03)&(z[ids]>=n-clearance_m)&(z[ids]<=f+clearance_m)
        votes[r['camera']]=votes.get(r['camera'],np.zeros(len(points),bool))|free
    count=np.sum(list(votes.values()),axis=0) if votes else np.zeros(len(points),int)
    return (count>=2)&~contradiction,{'camera_votes':count,'contradicted':contradiction}


def measured_free_space_cutter(mesh,records,voxel=.00075,clearance_m=.0015):
    """Closed Boolean cutter inside model bounds; does not replace unknown space."""
    from scipy.ndimage import binary_erosion
    from skimage.measure import marching_cubes
    import trimesh
    if not .0003<=voxel<=.002:raise ValueError('Invalid bounded cutter resolution')
    lo,hi=mesh.bounds;lo=lo-2*voxel;hi=hi+2*voxel
    dims=np.ceil((hi-lo)/voxel).astype(int)+1
    if np.prod(dims)>3000000:raise ValueError('Free-space candidate exceeds voxel budget')
    grid=np.stack(np.meshgrid(*[lo[i]+np.arange(dims[i])*voxel for i in range(3)],indexing='ij'),axis=-1).reshape(-1,3)
    free,_=depth_free_space(grid,records,clearance_m)
    free=binary_erosion(free.reshape(tuple(dims)),border_value=0)
    report={'method':'two_camera_measured_free_space_Boolean_proposal','voxel_m':voxel,'clearance_m':clearance_m,
        'free_voxels':int(free.sum()),'sensor_depth_used':True,'GT_read':False,'API_calls':0,
        'scope':'A bounded empty-space cutter, not a complete measured replacement. Unknown and contradicted voxels are preserved; separate held-out validation is required.'}
    if not free.any():return None,report
    vertices,faces,_,_=marching_cubes(free.astype(np.float32),.5,spacing=(voxel,)*3,allow_degenerate=False)
    cutter=trimesh.Trimesh(vertices+lo,faces,process=True);cutter.fix_normals()
    return cutter,report


def retract_flipped_vertices(original,faces,previous,candidate,iterations=24):
    """Retract only vertices of failing faces; retain valid independent edits.

    Every face still satisfies the original orientation/area guard. A tiny bad
    face must not divide the displacement of the entire asset by thousands.
    """
    original=np.asarray(original,float);faces=np.asarray(faces,int);previous=np.asarray(previous,float);candidate=np.array(candidate,float,copy=True)
    if not np.isfinite(candidate).all():return previous.copy(),0,False
    base=np.cross(original[faces[:,1]]-original[faces[:,0]],original[faces[:,2]]-original[faces[:,0]])
    valid=np.linalg.norm(base,axis=1)>1e-12;minimum=.1*np.einsum('ij,ij->i',base,base)
    touched=np.zeros(len(original),bool)
    for _ in range(iterations):
        cross=np.cross(candidate[faces[:,1]]-candidate[faces[:,0]],candidate[faces[:,2]]-candidate[faces[:,0]])
        bad=valid&(np.einsum('ij,ij->i',cross,base)<=minimum)
        if not bad.any():return candidate,int(touched.sum()),True
        ids=np.unique(faces[bad]);touched[ids]=True;candidate[ids]=(previous[ids]+candidate[ids])/2
    return previous.copy(),int(touched.sum()),False


def fit_depth_surface(vertices,faces,train_points,train_normals,holdout_points,holdout_normals,max_displacement=.003,editable_vertices=None):
    """Bounded XYZ surface correction with independent-camera validation.

    Fit the actual triangle surface, not an ellipsoid or an added overlapping
    primitive. Unsupported vertices stay fixed; topology/material ownership
    are unchanged. This cannot create a missing aperture or certify unseen
    geometry. No target mesh, target pose or reference dimension is used.
    """
    import trimesh
    from scipy import sparse
    from scipy.sparse.linalg import lsqr
    original=np.asarray(vertices,float);faces=np.asarray(faces,int);updated=original.copy()
    editable=np.ones(len(original),bool) if editable_vertices is None else np.asarray(editable_vertices,bool)
    if editable.shape!=(len(original),) or not editable.any():
        raise ValueError('Specify a nonempty per-vertex editable region')
    editable_faces=np.any(editable[faces],axis=1)
    if not 0<max_displacement<=.008:raise ValueError('Invalid measured displacement bound')
    def sample(p,n):
        p=np.asarray(p,float);n=np.asarray(n,float)
        good=np.isfinite(p).all(1)&np.isfinite(n).all(1)&(np.linalg.norm(n,axis=1)>.9)
        ids=np.flatnonzero(good)
        if len(ids)>6000:ids=ids[np.linspace(0,len(ids)-1,6000).astype(int)]
        return p[ids],n[ids]
    train,tn=sample(train_points,train_normals);held,hn=sample(holdout_points,holdout_normals)
    if min(len(train),len(held))<80:raise ValueError('Need separate training and held-out measured surfaces')
    def pairs(v,p,n):
        mesh=trimesh.Trimesh(v,faces,process=False)
        closest,distance,tid=trimesh.proximity.closest_point(mesh,p)
        good=(distance<.006)&(np.einsum('ij,ij->i',mesh.face_normals[tid],n)>.6)&editable_faces[tid]
        return closest,distance,tid,good
    tc,td,ti,tgood=pairs(original,train,tn);hc,hd,hi,hgood=pairs(original,held,hn)
    if min(tgood.sum(),hgood.sum())<80:raise ValueError('Insufficient orientation-consistent measured constraints')
    # The validation set is frozen BEFORE optimization; never discard points
    # because the candidate moves away or changes its nearest-face normal.
    train=train[tgood];tn=tn[tgood];held=held[hgood]
    before_train=td[tgood];before_held=hd[hgood]
    active_history=np.zeros(len(original),bool);retracted_counts=[]
    for iteration in range(3):
        closest,dist,tid,good=pairs(updated,train,tn)
        p=train[good];n=tn[good];tri=faces[tid[good]]
        if len(p)<80:break
        bary=trimesh.triangles.points_to_barycentric(updated[tri],closest[good])
        active=np.unique(tri);active=active[editable[active]]
        active_history[active]=True;index=np.full(len(original),-1,int);index[active]=np.arange(len(active))
        coefficients=(bary[:,:,None]*n[:,None,:]).reshape(-1)
        rows=np.repeat(np.arange(len(p)),9);cols=(index[tri][:,:,None]*3+np.arange(3)).reshape(-1)
        # Fixed vertices on a part boundary contribute zero displacement, not
        # independent variables. Shared boundary vertices can remain pinned.
        variable=cols>=0
        a=sparse.coo_matrix((coefficients[variable],(rows[variable],cols[variable])),shape=(len(p),len(active)*3)).tocsr()
        b=np.einsum('ij,ij->i',p-closest[good],n)
        edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[0,2]]]),axis=1),axis=0)
        edges=edges[np.any(index[edges]>=0,axis=1)]
        rr=[];cc=[];vv=[]
        for side,sign in ((0,1.),(1,-1.)):
            valid=index[edges[:,side]]>=0;eids=np.flatnonzero(valid)
            rr.extend((eids[:,None]*3+np.arange(3)).ravel());cc.extend((index[edges[valid,side]][:,None]*3+np.arange(3)).ravel());vv.extend(np.full(len(eids)*3,.35*sign))
        smooth=sparse.coo_matrix((vv,(rr,cc)),shape=(len(edges)*3,len(active)*3)).tocsr()
        a=sparse.vstack([a,smooth,sparse.eye(len(active)*3)*.12]).tocsr()
        delta=lsqr(a,np.r_[b,np.zeros(smooth.shape[0]+len(active)*3)],atol=1e-8,btol=1e-8,iter_lim=200)[0].reshape(-1,3)
        candidate=updated.copy();candidate[active]+=delta
        change=candidate-original;length=np.linalg.norm(change,axis=1)
        candidate=original+change*np.minimum(1,max_displacement/np.maximum(length,1e-12))[:,None]
        candidate,retracted,guard_ok=retract_flipped_vertices(original,faces,updated,candidate)
        retracted_counts.append(retracted)
        if not guard_ok:break
        updated=candidate
    after_mesh=trimesh.Trimesh(updated,faces,process=False)
    after_train=trimesh.proximity.closest_point(after_mesh,train)[1]
    after_held=trimesh.proximity.closest_point(after_mesh,held)[1]
    def stats(a):return {'mean_mm':float(a.mean()*1000),'p95_mm':float(np.quantile(a,.95)*1000),'samples':len(a)}
    accepted=bool(after_train.mean()<.95*before_train.mean() and after_held.mean()<=before_held.mean()+.00002
        and np.quantile(after_held,.95)<=np.quantile(before_held,.95)+.0001)
    return updated,{'method':'registered_depth_triangle_XYZ_fit','candidate_accepted':accepted,
        'training_before':stats(before_train),'training_after':stats(after_train),
        'heldout_before':stats(before_held),'heldout_after':stats(after_held),
        'modified_vertices':int((np.linalg.norm(updated-original,axis=1)>1e-8).sum()),
        'maximum_displacement_mm':float(np.linalg.norm(updated-original,axis=1).max()*1000),
        'unsupported_vertices_fixed':bool(np.array_equal(updated[~active_history],original[~active_history])),
        'editable_vertices':int(editable.sum()),
        'locally_retracted_vertices_per_iteration':retracted_counts,
        'non_target_vertices_fixed':bool(np.array_equal(updated[~editable],original[~editable])),
        'sensor_depth_used':True,'GT_read':False,'topology_changed':False,'quality_pass':False,
        'acceptance_rule':'Training distance improves >=5%; held-out camera mean/p95 regress <=0.02/0.1 mm. Frozen validation samples, no GT selection.',
        'limitations':'Fixed topology; nearest-surface associations assume a nearby initial model. No missing-hole creation, unseen completion, material correction or self-intersection certificate.'}


def complete_measured_surface(mesh,records,output,octree_depth=10,max_inference_distance=.006):
    """Screened Poisson prior over an accepted partial measured surface.

    Uses COLMAP's upstream PoissonRecon backend. Closed inferred regions are
    labeled separately, and recorded depth/free space can veto the candidate.
    This is a consistency check on reused observations, not a held-out test or
    extra measured coverage. It works with one or multiple calibrated sensors.
    """
    import sys,json,trimesh
    from pathlib import Path
    from scipy.spatial import cKDTree
    from project_paths import WORKSPACE
    from sensing.measured_depth import surface_packet,measurement_pose_allowed
    from sensing.vision_geometry import transform
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if not 8<=octree_depth<=11 or not 0<max_inference_distance<=.01:raise ValueError('Invalid completion scale')
    points,ids=trimesh.sample.sample_surface(mesh,150000,seed=41);normals=mesh.face_normals[ids]
    path=output/'oriented_points.ply'
    with path.open('w') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex '+str(len(points))+'\n'+''.join('property float '+k+'\n' for k in ('x','y','z','nx','ny','nz'))+'end_header\n')
        np.savetxt(f,np.c_[points,normals],fmt='%.8g')
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/pycolmap-cuda12'));import pycolmap
    options=pycolmap.PoissonMeshingOptions();options.depth=octree_depth;options.trim=0;options.num_threads=4
    pycolmap.poisson_meshing(str(path),str(output/'mesh.ply'),options)
    # Do not merge merely nearby Poisson vertices: process=True can identify
    # separate sheets at 1e-8 m and turn a closed manifold into degree-4 edges.
    candidate=trimesh.load(output/'mesh.ply',force='mesh',process=False)
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/geometry-deps'))
    import manifold3d
    raw_faces=len(candidate.faces)
    if raw_faces>120000:
        solid=manifold3d.Manifold(manifold3d.Mesh64(vert_properties=np.asarray(candidate.vertices,dtype=np.float64),tri_verts=np.asarray(candidate.faces,dtype=np.uint64)))
        solid=solid.simplify(.0001)
        if solid.status()!=manifold3d.Error.NoError:raise ValueError('Invalid completion topology')
        simplified=solid.to_mesh64()
        reduced=trimesh.Trimesh(np.asarray(simplified.vert_properties)[:,:3],np.asarray(simplified.tri_verts),process=False)
        if not reduced.is_watertight or not reduced.is_winding_consistent:raise ValueError('Completion simplification damaged topology')
        candidate=reduced
    candidate.export(output/'mesh.ply')
    # The starting partial mesh already used these records. This is a strict
    # measured-data regression check, not independent validation. Do not require
    # a second/top camera in a single-camera protocol.
    held=[]
    checked_records=completion_check_records(records)
    for r in checked_records:
        rgb=np.asarray(Image.open(r['rgb']).convert('RGB'));mask=np.load(r['mask_npy']).astype(bool);depth=np.load(r['depth_npy'])
        p,_,_=surface_packet([r],[rgb],[mask],[depth]);pose=transform(r['object_pos_xyz'],r['object_quat_wxyz'])
        held.append((p-pose[:3,3])@pose[:3,:3])
    if not held:raise ValueError('No registered RGB-D records for completion consistency check')
    held=np.concatenate(held);_,ids=np.unique(np.floor(held/.001).astype(int),axis=0,return_index=True);held=held[ids]
    def distance(m,p):
        from geometry.model_ray_visibility import ModelRayVisibility
        # Trimesh proximity is exact point-to-triangle distance, not nearest
        # sparse vertices; generated faces only.
        return trimesh.proximity.closest_point(m,p)[1]
    before=distance(mesh,held);after=distance(candidate,held)
    samples,_=trimesh.sample.sample_surface(candidate,16384,seed=7)
    support_distance=distance(mesh,samples);inferred=support_distance>.0015
    unsupported=support_distance>max_inference_distance
    free,_=depth_free_space(samples,records)
    old_samples,_=trimesh.sample.sample_surface(mesh,16384,seed=7);old_free,_=depth_free_space(old_samples,records)
    lost=distance(candidate,points[::10])
    def boundary_count(m):return int((np.bincount(m.edges_unique_inverse,minlength=len(m.edges_unique))==1).sum())
    gate=bool(candidate.is_watertight and candidate.is_winding_consistent and np.mean(after)<=np.mean(before)+.00005 and np.quantile(after,.95)<=np.quantile(before,.95)+.00015
        and np.quantile(lost,.95)<.00075 and unsupported.mean()<.001 and free.mean()<=old_free.mean()+.001)
    report={'method':'COLMAP screened Poisson completion of accepted measured surface','candidate_accepted':gate,
        'API_calls':0,'GT_read':False,'unknown_space_filled':True,'inferred_surface_fraction':float(inferred.mean()),
        'inference_beyond_limit_fraction':float(unsupported.mean()),'max_inference_distance_m':max_inference_distance,
        'free_space_conflict_before':float(old_free.mean()),'free_space_conflict_after':float(free.mean()),
        'recorded_depth_mean_before_m':float(before.mean()),'recorded_depth_mean_after_m':float(after.mean()),
        'recorded_depth_p95_before_m':float(np.quantile(before,.95)),'recorded_depth_p95_after_m':float(np.quantile(after,.95)),
        'consistency_record_keys':[(r['step'],r['camera']) for r in checked_records],
        'consistency_cameras':sorted({r['camera'] for r in checked_records}),
        'independent_validation':False,
        'original_surface_to_completion_p95_m':float(np.quantile(lost,.95)),
        'boundary_edges_before':boundary_count(mesh),'boundary_edges_after':boundary_count(candidate),
        'watertight':bool(candidate.is_watertight),'winding_consistent':bool(candidate.is_winding_consistent),
        'octree_depth':octree_depth,'raw_faces':raw_faces,'final_faces':len(candidate.faces),
        'scope':'Inferred shape prior; no new photos, measured coverage, fine fur or texture claim. Recorded-depth/free-space consistency on reused observations; not independent validation.'}
    from geometry.completion_diagnostics import completion_criteria,unsupported_completion_regions
    report['acceptance_diagnostics']=completion_criteria(report)
    report['unsupported_region_diagnostics']=unsupported_completion_regions(samples,support_distance,free,max_inference_distance)
    np.savez_compressed(output/'completion_evidence.npz',xyz=samples,inferred=inferred,distance_to_measured_mesh=support_distance,free_space_conflict=free)
    (output/'completion.json').write_text(json.dumps(report,indent=2))
    return candidate,report


def completion_check_records(records):
    """Only measured, independently registered poses; sensor name is irrelevant."""
    from sensing.measured_depth import measurement_pose_allowed
    from sensing.measurement_validity import depth_pose_rejected
    return list({(r['step'],r['camera']):r for r in records
                 if r.get('depth_npy') and measurement_pose_allowed(r)
                 and not depth_pose_rejected(r)
                 and r.get('tracking_valid') is not False}.values())
