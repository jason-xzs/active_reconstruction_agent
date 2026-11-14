"""API-requested local part repair with calibrated RGB fit and rollback checks."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def plan_rgb_patch(output,calibration,object_name,reference_view_id,target_view_id,roi_xyxy,max_displacement_m=.003):
    """Prepare an explicitly requested RGB warp; never overwrite a checkpoint."""
    import torch,trimesh
    from PIL import Image
    from geometry.local_surface import load_editable_object
    from geometry.rgb_patch_refinement import native_crop,fit_depth_warp,apply_depth_warp
    from policy.verification_evidence import observation_signature
    output=Path(output);destination=output/'inputs/rgb_patch_plan.npz'
    destination.unlink(missing_ok=True)
    views=calibration['views']
    if any(type(i) is not int or not 0<=i<len(views) for i in (reference_view_id,target_view_id)):
        raise ValueError('Invalid calibrated view ID')
    vertices,faces,identity=load_editable_object(output,object_name)
    audit_path=output/'rgb_patch_audit.json'
    history=json.loads(audit_path.read_text()) if audit_path.exists() else []
    if sum(r['source_signature']==identity['surface_signature'] for r in history)>=2:
        raise ValueError('Two RGB patch hypotheses already tested for this unchanged checkpoint')
    source=views[reference_view_id];peer=views[target_view_id]
    rgb,ref=native_crop(source,output/'inputs');rgb_peer,target=native_crop(peer,output/'inputs')
    roi=np.asarray(roi_xyxy,float)
    if roi.shape!=(4,) or not np.isfinite(roi).all() or not 0<=roi[0]<roi[2]<=source['width'] or not 0<=roi[1]<roi[3]<=source['height']:
        raise ValueError('ROI must use the supplied reference image pixel coordinates')
    scale=np.tile(source['resize_scale_xy'],2);native=(roi+.5)/scale-.5
    native=np.r_[np.floor(native[:2]),np.ceil(native[2:])].astype(int)
    native=np.clip(native,[0,0,0,0],[ref['width'],ref['height'],ref['width'],ref['height']])
    masks=[np.asarray(Image.open(output/'inputs'/v['mask']).convert('L').resize((n['width'],n['height']),Image.Resampling.NEAREST))>127 for v,n in ((source,ref),(peer,target))]
    mesh=trimesh.Trimesh(vertices,faces,process=False)
    plan=fit_depth_warp(mesh,rgb,ref,rgb_peer,target,native,max_displacement_m=max_displacement_m,
        device='cuda' if torch.cuda.is_available() else 'cpu',reference_mask=masks[0],target_mask=masks[1])
    report=dict(plan['report'],source_signature=identity['surface_signature'],object_name=object_name,
        supplied_roi_xyxy=roi.tolist(),native_roi_xyxy=native.tolist(),reference_view_id=reference_view_id,target_view_id=target_view_id,
        observation_signature=observation_signature(output,calibration))
    if report['accepted_RGB_hypothesis']:
        updated,audit=apply_depth_warp(vertices,faces,plan);report['application_plan']=audit
        np.savez_compressed(destination,source_signature=identity['surface_signature'],object_name=object_name,
            updated_vertices=updated,rgb_hypothesis_accepted=True,
            calibration_path=str((output/'inputs/cameras.json').resolve()),
            observation_signature=report['observation_signature'])
        report['next_step']='Explicitly execute apply_rgb_patch_plan(bpy.data.objects['+repr(object_name)+'], '+repr(str(destination))+') and inspect fixed-camera gray/RGB renders. This is not an asset-quality pass.'
    else:report['next_step']='Hypothesis rejected on acquired RGB; no geometry plan was saved. Reinspect the region or acquire independent observations.'
    history.append(report);audit_path.write_text(json.dumps(history,indent=2))
    return {'text':[json.dumps(report)]}


def invalidate_part_plan(directory):
    for name in ('current_part_visibility.json','landmark_constrained_fit.json','surface_plan.npz','surface_plan.json'):
        (Path(directory)/name).unlink(missing_ok=True)


def part_observation_signature(directory):
    directory=Path(directory);digest=hashlib.sha256()
    for name in ('part_fit.json','observations.jsonl'):digest.update((directory/name).read_bytes())
    for row in map(json.loads,(directory/'observations.jsonl').read_text().splitlines()):
        digest.update(Path(row['mask_npy']).read_bytes())
    return digest.hexdigest()


def landmark_observation_signature(output,calibration):
    rows=[]
    for v in calibration['views']:
        row={k:v[k] for k in ('id','width','height','intrinsics','camera_position_object','camera_rotation_ros_to_object')}
        row.update({k:v[k] for k in ('resize_scale_xy','raw_context_crop','pixel_center_convention') if k in v})
        row['RGB_sha256']=hashlib.sha256((Path(output)/'inputs'/v['image']).read_bytes()).hexdigest();rows.append(row)
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()


def part_landmarks(output,target):
    """Resolve this part's evidence without replacing it with another part."""
    output=Path(output);inventory=output/'rgb_landmark_inventory.json'
    if inventory.exists():
        report=json.loads(inventory.read_text()).get(target)
        if report is not None:
            return report,hashlib.sha256(json.dumps(report,indent=2).encode()).hexdigest()
    path=output/'rgb_landmarks.json'
    if path.exists():
        report=json.loads(path.read_text())
        if report.get('target')==target:return report,hashlib.sha256(path.read_bytes()).hexdigest()
    return None,None


def store_part_landmarks(output,report):
    output=Path(output);path=output/'rgb_landmark_inventory.json'
    inventory=json.loads(path.read_text()) if path.exists() else {}
    legacy=output/'rgb_landmarks.json'
    if legacy.exists():
        prior=json.loads(legacy.read_text())
        if prior.get('target'):inventory.setdefault(prior['target'],prior)
    inventory[report['target']]=report
    path.write_text(json.dumps(inventory,indent=2))
    legacy.write_text(json.dumps(report,indent=2))


def measure_rgb_landmarks(output,calibration,target,landmarks):
    from geometry.rgb_part_fit import triangulate_landmarks
    report=triangulate_landmarks(calibration['views'],landmarks)
    report.update(target=target,observation_signature=landmark_observation_signature(output,calibration),
        annotation_source='Agent-proposed corresponding visible RGB markings; geometric checks do not certify semantic identity.')
    store_part_landmarks(output,report)
    for fit in (Path(output)/'part_repairs').glob('request_*/part_fit.json'):
        if json.loads(fit.read_text()).get('target')==target:invalidate_part_plan(fit.parent)
    return {'text':[json.dumps(report)]}


def transactional_part_fit(output,calibration,description):
    """A retained .blend need not have a disposable measurement seed PLY."""
    import copy
    output=Path(output);seed=output/'inputs/measurement_mesh.ply'
    before=seed.read_bytes() if seed.exists() else None;previous=copy.deepcopy(calibration)
    try:return fit_visible_part(output,calibration,description)
    except Exception as error:
        if before is None:seed.unlink(missing_ok=True)
        else:seed.write_bytes(before)
        calibration.clear();calibration.update(previous)
        (output/'inputs/cameras.json').write_text(json.dumps(calibration,indent=2))
        with (output/'part_repair_errors.jsonl').open('a') as stream:
            stream.write(json.dumps({'error_type':type(error).__name__,'seed_restored':True,'seed_existed':before is not None})+'\n')
        return {'text':['Local part integration failed ('+type(error).__name__+'); prior scene/optional seed and calibration retained. A completed RGB fit can be resumed without another grounding call. No repair was accepted.']}


def plan_surface_part(output,description,radius_m,replace_topology=False,object_name=None):
    """Reuse an existing RGB part fit; no segmentation/API or mesh mutation."""
    import trimesh
    from geometry.local_surface import prepare_surface_part,load_editable_object
    output=Path(output);current=output/'mesh.ply'
    fits=[p for p in sorted((output/'part_repairs').glob('request_*/part_fit.json')) if json.loads(p.read_text()).get('target')==description]
    if not fits or not current.is_file():raise ValueError('Fit the named visible part against the current rendered checkpoint first')
    directory=fits[-1].parent
    # A failed replan must not leave an executable file from the earlier one.
    for name in ('surface_plan.npz','surface_plan.json'):(directory/name).unlink(missing_ok=True)
    visibility=json.loads((directory/'current_part_visibility.json').read_text())
    if visibility.get('checkpoint_sha256')!=hashlib.sha256(current.read_bytes()).hexdigest():raise ValueError('Part visibility refers to a different checkpoint; refresh the existing fit')
    calibration=json.loads((output/'inputs/cameras.json').read_text())
    if (visibility.get('observation_signature')!=landmark_observation_signature(output,calibration)
            or visibility.get('part_observation_signature')!=part_observation_signature(directory)):
        raise ValueError('RGB/calibration or part masks changed; refresh the existing fit before planning')
    evidence,evidence_sha=part_landmarks(output,description)
    if visibility.get('landmark_evidence_sha256')!=evidence_sha:raise ValueError('Part constraints changed; refresh the existing fit before planning')
    if evidence:
        if evidence.get('observation_signature')!=landmark_observation_signature(output,calibration):raise ValueError('RGB constraints refer to different images/calibration')
    path=directory/'landmark_constrained_fit.json'
    fit=json.loads((path if visibility.get('uses_landmark_constraints') else fits[-1]).read_text())
    if not fit.get('accepted_observation_fit'):raise ValueError('Current part hypothesis was rejected')
    records=[json.loads(line) for line in (directory/'observations.jsonl').read_text().splitlines()]
    radii=np.asarray(fit['radii_m']);rotation=np.asarray(fit['rotation_part_to_object'])
    seed=np.asarray(fit['center_object_m'])+rotation[:,int(np.argmin(radii))]*radii.min()
    vertices,faces,binding=load_editable_object(output,object_name)
    plan=prepare_surface_part(trimesh.Trimesh(vertices,faces,process=False),seed,radius_m=radius_m,
                              replace_topology=replace_topology,mask_records=records)
    plan['object_name']=binding['name']
    plan['scene_sha256']=binding['scene_sha256']
    audit=plan.pop('audit');destination=directory/'surface_plan.npz';np.savez_compressed(destination,**plan)
    audit.update(plan=str(destination),plan_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),source_mesh_sha256=hashlib.sha256(current.read_bytes()).hexdigest(),object_binding=binding,asset_changed=False)
    (directory/'surface_plan.json').write_text(json.dumps(audit,indent=2))
    return {'text':[json.dumps(audit)+' Use surface_part_from_plan(body, plan, unique_name), then edit_surface_part with named controls. Assign an explicit material to the new part. Evaluate the combined body/part surface; do not use the open body alone as a closed solid. This replaces topology in a declared region, not an automatic shape-quality pass.']}


def publish_parts(source,paths,cutoff):
    destination=Path(source)/'vision/part_fits.json'
    old=json.loads(destination.read_text()) if destination.exists() else {}
    combined=list(dict.fromkeys(old.get('part_fits',[])+[str(Path(p).resolve()) for p in paths]))
    report={'available_after_step':cutoff,'part_fits':combined,'GT_read':False,'sensor_depth_used':False,
        'selection_evidence':'API-selected visible part; calibrated RGB silhouette fit and whole-object projection regression guard; no GT metric used'}
    if destination.exists():
        archive=destination.with_name(f'part_fits_before_{cutoff:06d}.json')
        if not archive.exists():archive.write_text(destination.read_text())
    temporary=destination.with_suffix('.tmp');temporary.write_text(json.dumps(report,indent=2));temporary.replace(destination)


def fit_visible_part(output,calibration,description):
    from geometry.measurement_geometry import clean_reference_fit
    from geometry.rgb_visual_hull import reconstruct
    import trimesh
    output=Path(output);io=calibration['_measurement_io'];root=output/'part_repairs';root.mkdir(exist_ok=True)
    if io.get('surface_backend')=='previous_checkpoint':
        return {'text':['The latest measurement was rejected and the previous mesh retained. Acquire better registration/overlap before rebuilding a local part from these inconsistent measurements.']}
    count=sum(p.is_dir() for p in root.glob('request_*'))
    resumes=[p.parent for p in sorted(root.glob('request_*/part_fit.json'))
        if not (p.parent/'integration.json').exists() and json.loads(p.read_text()).get('target')==description]
    if not resumes and count>=2:return {'text':['Part repair budget reached. Use acquired evidence to verify the current mesh or request another view.']}
    directory=resumes[-1] if resumes else root/f'request_{count:02d}'
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='4';env['OMP_NUM_THREADS']='4'
    from runtime.request_budget import budget_path
    env['AGENT_BUDGET_FILE']=str(budget_path(output))
    if not resumes:
        with (root/f'request_{count:02d}.log').open('w') as log:
            result=subprocess.run([sys.executable,str(ROOT/'scripts/fit_rgb_part.py'),'--source',io['snapshot'],
                '--output',str(directory),'--target',description,'--include-held'],env=env,stdout=log,stderr=log)
        if result.returncode or not (directory/'part_fit.json').exists():
            return {'text':['RGB part fit failed: segmentation or calibrated part volume was inconsistent. The seed is unchanged. Inspect RGB and refine the visible-part description; do not invent a part.']}
    fit=json.loads((directory/'part_fit.json').read_text())
    if not fit.get('accepted_observation_fit'):
        return {'text':['Part shape is not supported consistently across views; seed unchanged. '+json.dumps(fit['silhouette_iou_by_view'])]}
    source_records={(r['step'],r['camera']):r for r in map(json.loads,(Path(io['snapshot'])/'observations.jsonl').read_text().splitlines())}
    part_records=[json.loads(r) for r in (directory/'observations.jsonl').read_text().splitlines()]
    fractions=[float(np.load(r['mask_npy']).sum()/max(1,np.load(source_records[(r['step'],r['camera'])]['mask_npy']).sum())) for r in part_records]
    if max(fractions)>.4:
        return {'text':['This tool is for a local smooth convex part, not replacement of the complete measured object. Seed unchanged.']}
    if calibration.get('retained_scene'):
        # A PLY rebuild cannot silently replace a material-bearing checkpoint.
        # Expose measured parameters for an explicit local program edit instead.
        from geometry.rgb_part_fit import inspect_part_visibility,fit_ellipsoid
        # A failed refresh must invalidate the previous authorisation too. The
        # geometry may be unchanged while its correspondence evidence changed.
        invalidate_part_plan(directory)
        evidence,evidence_sha=part_landmarks(output,description)
        landmark_sha=None;uses_landmarks=False
        if evidence is not None:
            if evidence.get('target')==description:
                if evidence.get('observation_signature')!=landmark_observation_signature(output,calibration):
                    return {'text':['RGB landmarks are stale relative to the current images/calibration. Remeasure corresponding markings before using them; no geometry changed.']}
                if evidence.get('accepted_count',0)<3:
                    return {'text':['Fewer than three accepted RGB landmarks remain for this part. No constrained repair or unconstrained fallback was authorised; the old fit/visibility authorisation was invalidated. Refine independent correspondences or acquire a better view.']}
                if evidence.get('accepted_count',0)>=3:
                    landmark_sha=evidence_sha;uses_landmarks=True
                    initial=trimesh.creation.icosphere(subdivisions=3)
                    center=np.asarray(fit['center_object_m']);radii=np.asarray(fit['radii_m'])
                    initial.vertices=(initial.vertices*radii)@np.asarray(fit['rotation_part_to_object']).T+center
                    constrained=fit_ellipsoid(part_records,[np.load(r['mask_npy'],allow_pickle=False).astype(bool) for r in part_records],
                        initial,center+np.array([[-1]*3,[1]*3])*max(radii)*2,surface_constraints=evidence['landmarks'])
                    (directory/'landmark_constrained_fit.json').write_text(json.dumps(constrained,indent=2))
                    if not constrained['accepted_observation_fit']:
                        return {'text':['The convex prior cannot jointly explain the selected masks and RGB surface landmarks. No geometry changed. Inspect correspondences and part decomposition; do not silently fall back to the unconstrained fit. '+json.dumps(constrained)]}
                    fit=dict(fit,**constrained)
        current=output/'mesh.ply'
        if current.exists():
            current_mesh=trimesh.load(current,force='mesh',process=False)
            visibility=inspect_part_visibility(current_mesh,fit,part_records)
            visibility['checkpoint_sha256']=hashlib.sha256(current.read_bytes()).hexdigest()
            visibility.update(landmark_evidence_sha256=landmark_sha,uses_landmark_constraints=uses_landmarks)
            visibility.update(observation_signature=landmark_observation_signature(output,calibration),
                              part_observation_signature=part_observation_signature(directory))
            buried=any(r.get('existing_surface_over_1mm_in_front_of_prior_fraction',0)>.5 for r in visibility['rows'])
            visibility['edit_strategy']=('prior_buried_by_current_surface' if buried else 'inspect_current_gray_before_editing')
            visibility['strategy_scope']='One millimetre and half of sampled mask rays are diagnostic thresholds, not target-accuracy acceptance limits. A fitted silhouette does not establish the correct part depth.'
            if buried and (fit.get('surface_constraint_audit') or {}).get('accepted'):
                from geometry.rgb_part_fit import part_edit_region
                center=np.asarray(fit['center_object_m']);extent=max(fit['radii_m'])*2
                region,audit=part_edit_region(part_records,[np.load(r['mask_npy'],allow_pickle=False).astype(bool) for r in part_records],
                    center+np.array([[-extent]*3,[extent]*3]),support_mesh=current_mesh)
                region.export(directory/'edit_region.ply')
                visibility['mask_supported_edit_domain']=dict(audit,mesh=str(directory/'edit_region.ply'))
            (directory/'current_part_visibility.json').write_text(json.dumps(visibility,indent=2))
        else:
            visibility={'available':False,'reason':'Current accepted mesh is unavailable; render the retained scene before choosing an additive repair.'}
        return {'text':['RGB local fit is measurement evidence only; no retained Blender object was changed. '
            'Use these uncertain parameters to propose a local edit of the existing named objects and verify current gray renders. '
            'If the fitted prior is buried by the current surface, adding it does not expose the intended part. Reassess its depth/shape against acquired RGB or replace the erroneous local surface; never equate silhouette IoU or Boolean success with repair success. '
            +json.dumps({'target':description,'part_silhouette_iou':fit['silhouette_iou_by_view'],
                'fitted_geometry_parameters':{k:fit[k] for k in ('center_object_m','radii_m','rotation_part_to_object')},
                'current_checkpoint_part_visibility':visibility,
                'surface_constraint_audit':fit.get('surface_constraint_audit'),
                'geometry_prior':fit['geometry_prior'],'asset_changed':False,'GT_used':False})]}
    parts=list(io.get('part_fits',[]))+calibration.get('_pending_part_fits',[])+[str(directory/'part_fit.json')]
    if io.get('surface_backend')=='RGB_bounded_poisson':
        from geometry.rgb_poisson_geometry import reconstruct_poisson
        attempt=len(list(directory.glob('rebuilt_surface*')))
        candidate,evidence=reconstruct_poisson(io['snapshot'],io['mvs'],directory/f'rebuilt_surface_{attempt:02d}',part_fits=parts)
    else:
        candidate,_,evidence=reconstruct(io['snapshot'],mvs_directory=io['mvs'],part_fits=parts)
    seed=output/'inputs/measurement_mesh.ply';previous=trimesh.load(seed,force='mesh',process=False)
    before=clean_reference_fit(previous,calibration,output/'inputs');after=clean_reference_fit(candidate,calibration,output/'inputs')
    delta=np.array([r['iou'] for r in after])-np.array([r['iou'] for r in before])
    if len(delta) and (delta.mean()<-.015 or delta.min()<-.03):
        return {'text':['Part fit contradicted supported whole-object silhouettes; seed unchanged. '+json.dumps({'before':before,'after':after})]}
    from geometry.rgb_part_fit import inspect_part_visibility
    visibility=inspect_part_visibility(candidate,fit,part_records)
    previous.export(directory/'seed_before_part.ply');candidate.export(seed)
    calibration['measurement_mesh'].update(sha256=hashlib.sha256(seed.read_bytes()).hexdigest(),vertices=len(candidate.vertices),faces=len(candidate.faces))
    calibration.setdefault('_pending_part_fits',[]).append(str(directory/'part_fit.json'))
    (output/'inputs/cameras.json').write_text(json.dumps(calibration,indent=2))
    (directory/'integration.json').write_text(json.dumps({'staged_for_verification':True,'GT_read':False,'before':before,'after':after,
        'local_part_area_fractions':fractions,'part_fit':fit,'geometry_evidence':evidence,
        'staged_part_visibility':visibility,'staged_mesh_sha256':calibration['measurement_mesh']['sha256']},indent=2))
    return {'text':['The current MeasuredObject seed now includes the RGB-fitted local convex part. Execute and evaluate code to render and verify it before acceptance. '+
        json.dumps({'target':description,'part_silhouette_iou':fit['silhouette_iou_by_view'],'whole_object_fit_before':before,'whole_object_fit_after':after,
            'fitted_geometry_parameters':{k:fit[k] for k in ('center_object_m','radii_m','rotation_part_to_object')},
            'staged_part_visibility':visibility,
            'instruction':'If the prior is buried by the existing surface, a successful union/silhouette fit has not resolved the visible error. Use these uncertain metric parameters to inspect or edit the local region, preserve supported surrounding geometry, and verify current gray renders. Acquire more RGB when the part depth is ambiguous.',
            'prior':fit['geometry_prior'],'GT_used':False})]}
