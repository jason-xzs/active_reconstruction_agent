"""Estimate bounded appearance gains from overlapping acquired RGB surfaces.

This normalizes observed lighting approximately; it does not recover albedo or
invent texture on unseen surfaces. Reference assets/metrics are never read.
"""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.optimize import lsq_linear
from geometry.rgb_mvs_constraints import read_colmap_map


def lighting_view_split(records):
    """Reserve distinct acquired views, including when only one sensor exists.

    Use calibration alone to freeze the split before opening image/depth data.
    Near-duplicate groups excluded by the geometric split remain excluded from
    both fitting and validation. These are local checks, not final test images.
    """
    from sensing.measured_depth import split_depth_views
    fitting,held=split_depth_views(records)
    identity=lambda row:(row['step'],row['camera'])
    fitting_ids={identity(r) for r in fitting};held_ids={identity(r) for r in held}
    train=np.array([identity(r) in fitting_ids for r in records])
    validate=np.array([identity(r) in held_ids for r in records])
    if (train&validate).any() or not train.any() or not validate.any():
        raise ValueError('Lighting calibration requires disjoint acquired fitting/validation views')
    return train,validate,dict(training_indices=np.flatnonzero(train).tolist(),
        validation_indices=np.flatnonzero(validate).tolist(),
        excluded_indices=np.flatnonzero(~(train|validate)).tolist(),
        basis='Top sensor held out when multiple streams exist; otherwise last separated object-relative view group',
        scope='Frozen from calibration before opening image/depth values; local validation, not untouched final test')


def linear_rgb(rgb):
    rgb=np.asarray(rgb,float)
    return np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)


def rgb_chromaticity(linear):
    linear=np.asarray(linear,float)
    return linear/np.maximum(linear.sum(axis=-1,keepdims=True),1e-9)


def fit_material_chromaticity(observed_linear,prior_linear):
    """Estimate colour ratios without fitting cast shadows as dark material.

    A neutral, scalar illumination change cancels in log chromaticity. This
    does not identify absolute reflectance or coloured light/white balance;
    retain the prior luminance and require held-view rendered hue validation.
    """
    values=np.asarray(observed_linear,float);prior=np.asarray(prior_linear,float)
    if values.ndim!=2 or values.shape[1]!=3 or prior.shape!=(3,) or len(values)<30:
        raise ValueError('Insufficient RGB material samples')
    if not np.isfinite(values).all() or (values<=0).any() or not np.isfinite(prior).all() or (prior<=0).any():
        raise ValueError('Expected finite positive linear colours')
    log=np.log(values);centred=log-log.mean(axis=1,keepdims=True)
    centre=np.median(centred,axis=0)
    colour=np.exp(centre-centre.max());luma=np.array([.2126,.7152,.0722])
    colour*=float(prior@luma)/float(colour@luma)
    if colour.max()>.95:colour*=.95/colour.max()
    return np.maximum(colour,.001)


def fit_shadow_environment(features,rgb,valid,train_views,iterations=25,chromatic=False):
    """Nonnegative diffuse environment, with measured-geometry shadow features.

    Reflectance is per surface point; illumination is shared across rotations.
    The radiometric gauge is mean training irradiance=1, not absolute albedo.
    Entire camera observations are reserved for validation.
    """
    from scipy.optimize import nnls
    features=np.asarray(features,float);rgb=np.asarray(rgb,float)
    if chromatic:
        # Each channel has the same training split and its own radiometric
        # gauge. This can explain directional colour shifts, but cannot infer
        # an absolute white balance without a calibrated colour reference.
        shared=np.asarray(valid,bool)&(rgb.min(2)>.025)&(rgb.max(2)<.985)
        fitted=[fit_shadow_environment(features,np.repeat(rgb[:,:,c:c+1],3,axis=2),
            shared,train_views,iterations) for c in range(3)]
        reports=[x[0] for x in fitted]
        checks=[dict(row,before=float(np.mean([r['checks'][i]['before'] for r in reports])),
            after=float(np.mean([r['checks'][i]['after'] for r in reports]))) for i,row in enumerate(reports[0]['checks'])]
        summary={group:{key:float(np.mean([r['summary'][group][key] for r in reports]))
            for key in ('before','after')} for group in ('train','heldout')}
        return {'accepted':all(r['accepted'] for r in reports),
            'coefficients':np.array([r['coefficients'] for r in reports]).T.tolist(),
            'checks':checks,'summary':summary,'channel_summaries':[r['summary'] for r in reports],
            'channel_validation':[{'channel':c,'accepted':r['accepted'],
                'rejections':r['rejections']} for c,r in zip(('R','G','B'),reports)],
            'radiometric_gauge':'Mean training irradiance=1 independently per RGB channel; absolute albedo and white balance remain unidentified'},np.stack([x[1] for x in fitted],axis=-1)
    valid=np.asarray(valid,bool)&(rgb.min(2)>.025)&(rgb.max(2)<.985)
    train=np.asarray(train_views,bool);mask=valid&train[:,None];count=mask.sum(0)
    mask&=(count>=2)[None];eligible=valid&(count>=2)[None]
    if mask.sum()<200 or not (eligible&~train[:,None]).any():raise ValueError('Insufficient training/held-camera lighting support')
    lin=np.maximum(linear_rgb(rgb),1e-5);dimension=features.shape[2]
    prior=np.r_[.1,np.full(dimension-1,1/(dimension-1))];light=prior.copy()
    weights=np.ones(mask.sum());design=features[mask]
    def reflectance(shading):
        # Unobserved samples have no estimate and never enter validation.
        values=np.ma.array(lin/np.maximum(shading[:,:,None],.03),mask=np.broadcast_to(~mask[:,:,None],lin.shape))
        return np.ma.median(values,axis=0).filled(.5)
    for _ in range(iterations):
        light/=max(float(np.mean((features@light)[mask])),1e-9)
        rho=reflectance(features@light)
        target=np.median(lin/np.maximum(rho[None],.001),axis=2)[mask]
        light=nnls(np.r_[design*weights[:,None],.3*np.eye(dimension)],np.r_[target*weights,.3*prior])[0]
        residual=design@light-target;weights=np.sqrt(np.minimum(1,.12/np.maximum(abs(residual),1e-6)))
    light/=max(float(np.mean((features@light)[mask])),1e-9)
    shading=features@light;rho=reflectance(shading)
    baseline=np.ma.median(np.ma.array(lin,mask=np.broadcast_to(~mask[:,:,None],lin.shape)),axis=0).filled(.5)
    prediction=rho[None]*shading[:,:,None];checks=[]
    for v in range(len(rgb)):
        use=eligible[v]
        if use.sum()<40:continue
        checks.append({'view_index':v,'train':bool(train[v]),'samples':int(use.sum()),
            'before':float(abs(np.log(lin[v,use])-np.log(baseline[use])).mean()),
            'after':float(abs(np.log(lin[v,use])-np.log(np.maximum(prediction[v,use],1e-5))).mean())})
    summary={};accepted=True;rejections=[]
    for group in (True,False):
        rows=[r for r in checks if r['train']==group]
        if not rows:
            accepted=False;rejections.append({'group':'train' if group else 'heldout','reason':'no_supported_views'});continue
        summary['train' if group else 'heldout']={k:float(np.average([r[k] for r in rows],weights=[r['samples'] for r in rows])) for k in ('before','after')}
        error=summary['train' if group else 'heldout'];improved=error['after']<error['before']*(.95 if group else .98)
        accepted&=improved
        if not improved:rejections.append({'group':'train' if group else 'heldout','reason':'insufficient_improvement',**error})
    for row in checks:
        if not row['train'] and row['after']>row['before']+.03:
            accepted=False;rejections.append({'reason':'held_view_regression',**row})
    return {'accepted':bool(accepted),'coefficients':light.tolist(),'checks':checks,'summary':summary,
        'rejections':rejections,
        'radiometric_gauge':'Mean training surface irradiance fixed to 1; absolute albedo is not identified'},shading


def interpolated_shading_normals(mesh,points,faces):
    """Smooth shading on the same surface; geometric visibility stays unchanged."""
    import trimesh
    bary=trimesh.triangles.points_to_barycentric(mesh.triangles[faces],points)
    normal=np.einsum('pi,pij->pj',bary,mesh.vertex_normals[mesh.faces[faces]])
    length=np.linalg.norm(normal,axis=1)
    valid=np.isfinite(normal).all(1)&(length>1e-9)&((normal*mesh.face_normals[faces]).sum(1)>0)
    normal[valid]/=length[valid,None]
    normal[~valid]=mesh.face_normals[faces[~valid]]
    return normal


def estimate_visibility_lighting(calibration_path,mesh_path,output,chromatic=False,robot_shadows=False,smooth_shading=False,full_sphere=False):
    """Geometry-dependent shadowing replaces a normal-only shading model."""
    import trimesh
    from scipy.spatial.transform import Rotation
    from geometry.model_ray_visibility import ModelRayVisibility
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    provenance,data=estimate_rotating_lighting(calibration_path,mesh_path,max_points=12000,return_samples=True,achromatic=True)
    points,rgb,valid,world_normals,records,faces=data
    rot=lambda q:Rotation.from_quat(np.roll(q,-1)).as_matrix()
    normals=world_normals[0]@rot(records[0]['object_quat_wxyz'])
    mesh=trimesh.load(mesh_path,force='mesh',process=False);rays=ModelRayVisibility(mesh.vertices,mesh.faces)
    shading_normals=interpolated_shading_normals(mesh,points,faces) if smooth_shading else normals
    # Only the diffuse cosine uses shading normals. Keep geometric normals for
    # ray offsets, sample validity and later texture-field surface association.
    world_normals=np.asarray([shading_normals@rot(r['object_quat_wxyz']).T for r in records])
    if rays.engine!='embree':raise ValueError('Shadow integration requires the Embree backend')
    count=48 if full_sphere else 24;i=np.arange(count)
    z=1-2*(i+.5)/count if full_sphere else (i+.5)/count
    phi=i*np.pi*(3-np.sqrt(5))
    directions=np.c_[np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z]
    features=np.zeros((len(records),len(points),count+1),np.float32);features[:,:,0]=1
    origins=((points+normals*.00025-rays.origin)*rays.scale).astype(np.float32)
    robot_reports=[]
    for v,record in enumerate(records):
        rotation=rot(record['object_quat_wxyz'])
        robot=None
        if robot_shadows:
            from geometry.robot_visibility import GripperVisibility
            robot=GripperVisibility(record)
            robot_reports.append(robot.report())
            world_origins=(points+normals*.00025)@rotation.T+np.asarray(record['object_pos_xyz'])
        for d,direction in enumerate(directions):
            cosine=world_normals[v]@direction;use=cosine>0
            if not use.any():continue
            beam=np.broadcast_to(direction@rotation,(int(use.sum()),3)).copy().astype(np.float32)
            hit=rays.surface.run(origins[use],beam,dists=np.full(use.sum(),.5*rays.scale,np.float32),output=1)
            visible=hit['primID']<0
            if robot is not None:visible&=robot.directional_unoccluded(world_origins[use],direction)
            features[v,use,d+1]=cosine[use]*visible
    train,_,split=lighting_view_split(records)
    report,shading=fit_shadow_environment(features,rgb,valid,train,chromatic=chromatic)
    field=output/'surface_irradiance.npz'
    np.savez_compressed(field,points=points,normals=normals,irradiance=shading.astype(np.float32))
    report.update({k:provenance[k] for k in ('observations','mesh_sha256','calibration_sha256','source_calibration','source_mesh')})
    report.update(method='shadow_aware_nonnegative_diffuse_environment',chromatic=chromatic,API_calls=0,GT_read=False,measured_depth_used=True,
        shading_normals='barycentric_vertex_normals' if smooth_shading else 'triangle_face_normals',
        geometric_visibility_unchanged=True,
        field=str(field.resolve()),field_sha256=hashlib.sha256(field.read_bytes()).hexdigest(),directions=directions.tolist(),
        heldout=split['basis'],view_split=split,
        scope='Measured-mesh self-shadowing, upper-world-hemisphere environment plus ambient indirect term. Robot cast shadows, specularity and absolute reflectance are not recovered. No missing geometry or texture synthesized.')
    if robot_shadows:
        report.update(robot_shadows=robot_reports,scope='Measured-mesh and known hand/finger CAD directional shadowing. Full arm/camera housing, specularity and absolute albedo/white balance remain unresolved; no missing geometry or texture synthesized.')
    report['environment_domain']='full_sphere' if full_sphere else 'upper_hemisphere'
    if full_sphere:
        report['scope']='Full-sphere directional illumination with measured-mesh self-shadowing and an ambient indirect term. '+(
            'Known hand/finger directional occlusion included. ' if robot_shadows else '')+(
            'Table/full-arm occlusion, specularity and absolute albedo remain unresolved. Validation uses the held-out acquired-view group recorded in view_split; no target asset read.')
    (output/'appearance_balance.json').write_text(json.dumps(report,indent=2));return report


def apply_visibility_lighting(calibration,calibration_path,mesh_path,report_path):
    report=json.loads(Path(report_path).read_text())
    if report.get('accepted') is not True or report.get('GT_read') is not False:raise ValueError('Lighting model did not pass held-camera validation')
    for path,key in ((calibration_path,'calibration_sha256'),(mesh_path,'mesh_sha256'),(report['field'],'field_sha256')):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=report[key]:raise ValueError('Shadow lighting input changed')
    records=calibration['color_observations']
    if len(records)!=len(report['observations']):raise ValueError('Lighting observation count changed')
    for index,(record,audit) in enumerate(zip(records,report['observations'])):
        if (record['step'],record['camera'])!=(audit['step'],audit['camera']):raise ValueError('Lighting observation order changed')
        for key,digest in (('rgb','rgb_sha256'),('mask_npy','mask_sha256'),('depth_npy','depth_sha256')):
            if hashlib.sha256(Path(record[key]).read_bytes()).hexdigest()!=audit[digest]:raise ValueError('Lighting observation changed')
        record['surface_illumination']={'field':report['field'],'sha256':report['field_sha256'],'view_index':index,'heldout_pass':True}
    calibration['visibility_lighting']={'report':str(report_path),'scope':report['scope'],'radiometric_gauge':report['radiometric_gauge']}


def fit_rotating_lighting(rgb,valid,normals_world,train_views,achromatic=False):
    """Separate a shared low-order illumination term using object rotation.

    log RGB = per-surface log reflectance + world normal @ illumination.
    The constant illumination/reflectance gauge is fixed at zero. Unobservable
    illumination components stay zero; static-camera motion cannot identify
    this model. Shadows/specularities are not explained by this approximation.
    Whole acquired views are withheld, not random pixels of the fitted images.
    """
    rgb=np.asarray(rgb,float);valid=np.asarray(valid,bool);normals=np.asarray(normals_world,float)
    train=np.asarray(train_views,bool)
    if rgb.shape!=normals.shape or rgb.shape[:2]!=valid.shape or rgb.shape[-1]!=3 or train.shape!=(len(rgb),):
        raise ValueError('Expected view x surface-point x RGB/normal and a view split')
    valid=valid&np.isfinite(rgb).all(axis=2)&np.isfinite(normals).all(axis=2)
    valid&=(rgb.min(axis=2)>.025)&(rgb.max(axis=2)<.985)
    mask=valid&train[:,None];count=mask.sum(axis=0)
    mean_n=(np.where(mask[:,:,None],normals,0).sum(axis=0)/np.maximum(count[:,None],1))
    log_rgb=np.log(np.maximum(linear_rgb(rgb),1e-5))
    mean_y=np.where(mask[:,:,None],log_rgb,0).sum(axis=0)/np.maximum(count[:,None],1)
    dn=normals-mean_n[None];dy=log_rgb-mean_y[None]
    rotation_support=np.max(np.where(mask,np.linalg.norm(dn,axis=2),0),axis=0)>.08
    fit=mask&(count>=2)[None]&rotation_support[None]
    x=dn[fit];y=dy[fit]
    report={'accepted':False,'model':'log_linear_world_normal_diffuse','API_calls':0,
        'fit_observations':int(len(x)),'rotating_surface_points':int(rotation_support.sum()),
        'scope':'Relative diffuse illumination estimate in identifiable rotation subspace; not absolute albedo, PBR recovery, shadow removal, or unseen texture synthesis.'}
    if len(x)<200 or not train.any() or train.all():
        return dict(report,reason='Insufficient shared rotating surfaces or held-out views')
    _,s,vt=np.linalg.svd(x,full_matrices=False)
    rank=int(np.sum(s>max(.05*s[0],.05))) if s[0]>0 else 0
    report.update(singular_values=s.tolist(),identified_rank=rank)
    if rank<2:return dict(report,reason='Object rotations do not identify at least two illumination components')
    basis=vt[:rank].T;design=x@basis;coef=np.zeros((3,3))
    # Robust per-channel fit. Absolute coefficients are bounded; high-order
    # effects cannot be hidden by arbitrarily amplifying dark pixels.
    for c in range(3):
        weight=np.ones(len(x))
        for _ in range(5):
            z=np.linalg.solve(design.T@(weight[:,None]*design)+.1*np.eye(rank),design.T@(weight*y[:,c]))
            z/=max(1.,float(np.linalg.norm(z)))
            residual=design@z-y[:,c]
            weight=np.minimum(1.,.12/np.maximum(abs(residual),1e-9))
        coef[:,c]=basis@z
    if achromatic:
        # Neutral illumination prior: do not explain material chromaticity by
        # independent channel-specific directional lights on sparse rotations.
        target=np.median(y,axis=1);weight=np.ones(len(x))
        for _ in range(5):
            z=np.linalg.solve(design.T@(weight[:,None]*design)+.1*np.eye(rank),design.T@(weight*target))
            z/=max(1.,float(np.linalg.norm(z)));weight=np.minimum(1.,.12/np.maximum(abs(design@z-target),1e-9))
        coef=np.repeat((basis@z)[:,None],3,axis=1)
    report['achromatic_illumination_assumption']=bool(achromatic)
    max_norm=float(np.max(np.linalg.norm(coef,axis=0)))
    report['illumination_bound_active']=max_norm>.999
    predicted=np.einsum('vpi,ic->vpc',normals,coef)
    reflectance=np.where(mask[:,:,None],log_rgb-predicted,0).sum(axis=0)/np.maximum(count[:,None],1)
    eligible=valid&(count>=2)[None]&rotation_support[None]
    checks=[]
    for v in range(len(rgb)):
        use=eligible[v]
        if use.sum()<64:continue
        before=float(np.mean(abs(log_rgb[v,use]-mean_y[use])))
        after=float(np.mean(abs(log_rgb[v,use]-reflectance[use]-predicted[v,use])))
        checks.append(dict(view_index=v,train=bool(train[v]),samples=int(use.sum()),before_log_MAE=before,after_log_MAE=after))
    accepted=True;summaries={}
    for group in (True,False):
        rows=[r for r in checks if r['train']==group]
        if not rows:accepted=False;continue
        before=float(np.average([r['before_log_MAE'] for r in rows],weights=[r['samples'] for r in rows]))
        after=float(np.average([r['after_log_MAE'] for r in rows],weights=[r['samples'] for r in rows]))
        summaries['train' if group else 'heldout']={'before':before,'after':after}
        accepted&=after<before*(.95 if group else .98)
    accepted&=all(r['after_log_MAE']<=r['before_log_MAE']+.03 for r in checks if not r['train'])
    return dict(report,accepted=bool(accepted),coefficients=coef.tolist(),checks=checks,summary=summaries,
        reason='Held-view validation passed' if accepted else 'Held-view or training improvement was insufficient')


def estimate_rotating_lighting(calibration_path,mesh_path,max_points=16000,return_samples=False,achromatic=False):
    """Use measured depth, tracked poses and robot-aware visibility; never GT."""
    import trimesh
    from scipy.spatial.transform import Rotation
    from geometry.model_ray_visibility import ModelRayVisibility
    from geometry.robot_visibility import GripperVisibility
    calibration_path=Path(calibration_path);mesh_path=Path(mesh_path)
    cal=json.loads(calibration_path.read_text());records=cal['color_observations']
    if any(not r.get('depth_npy') for r in records):raise ValueError('Rotation lighting calibration requires measured RGB-D')
    train,validate,split=lighting_view_split(records)
    mesh=trimesh.load(mesh_path,force='mesh',process=False)
    points,face=trimesh.sample.sample_surface(mesh,max_points,seed=37);normal=mesh.face_normals[face]
    rays=ModelRayVisibility(mesh.vertices,mesh.faces);colours=[];validity=[];world_normals=[];provenance=[]
    def rot(q):return Rotation.from_quat(np.roll(q,-1)).as_matrix()
    for index,r in enumerate(records):
        rgb_path=Path(r['rgb']);depth_path=Path(r['depth_npy']);mask_path=Path(r['mask_npy'])
        rgb=np.asarray(Image.open(rgb_path).convert('RGB'),float)/255
        depth=np.load(depth_path);mask=cv2.erode(np.load(mask_path).astype(np.uint8),np.ones((5,5),np.uint8))>0
        ro=rot(r['object_quat_wxyz']);rc=rot(r['camera_quat_wxyz']);to=np.asarray(r['object_pos_xyz']);tc=np.asarray(r['camera_pos_xyz'])
        world=points@ro.T+to;pc=(world-tc)@rc;k=np.asarray(r['intrinsics'])
        uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:];xy=np.rint(uv).astype(int);h,w=mask.shape
        valid=(pc[:,2]>.01)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        ids=np.flatnonzero(valid);x,y=xy[ids].T
        valid[ids]&=mask[y,x]&np.isfinite(depth[y,x])&(abs(depth[y,x]-pc[ids,2])<.0015)
        eye=(tc-to)@ro;toward=eye-points;toward/=np.maximum(np.linalg.norm(toward,axis=1,keepdims=True),1e-9)
        valid&=(normal*toward).sum(axis=1)>.35
        ids=np.flatnonzero(valid);valid[ids]&=rays.visible(eye,points[ids])
        if r.get('robot_grippers'):
            ids=np.flatnonzero(valid);valid[ids]&=GripperVisibility(r).unoccluded(tc,world[ids])
        if not (train[index] or validate[index]):valid[:]=False
        colours.append(cv2.remap(rgb.astype(np.float32),uv[:,0].astype(np.float32)[:,None],uv[:,1].astype(np.float32)[:,None],cv2.INTER_LINEAR).reshape(-1,3))
        validity.append(valid);world_normals.append(normal@ro.T)
        provenance.append({'step':r['step'],'camera':r['camera'],'samples':int(valid.sum()),
            'rgb_sha256':hashlib.sha256(rgb_path.read_bytes()).hexdigest(),'depth_sha256':hashlib.sha256(depth_path.read_bytes()).hexdigest(),
            'mask_sha256':hashlib.sha256(mask_path.read_bytes()).hexdigest()})
    result=fit_rotating_lighting(colours,validity,world_normals,train,achromatic=achromatic)
    result.update(observations=provenance,GT_read=False,measured_depth_used=True,
        mesh_sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest(),calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        heldout=split['basis'],view_split=split,source_calibration=str(calibration_path),source_mesh=str(mesh_path))
    if return_samples:return result,(points,np.asarray(colours),np.asarray(validity),np.asarray(world_normals),records,face)
    return result


def fit_rotating_materials(source,out,achromatic=False):
    """Optional constant-material prior, fitted after rotation illumination.

    Only already-authored constant shaders are eligible. This cannot flatten a
    texture or infer a hidden marking. Each material needs held-camera support.
    """
    import os,shutil,subprocess,trimesh
    from project_paths import WORKSPACE
    from policy.viga_adapter import BLENDER
    from policy.verification_evidence import geometry_signature
    source=Path(source);out=Path(out)
    if json.loads((source/'metadata.json').read_text()).get('episode_status')!='completed':raise ValueError('Freeze material source first')
    mats=json.loads((source/'texture_report.json').read_text())['portable_materials']
    if not mats or any(m['image'] for m in mats):raise ValueError('Constant-material extension cannot overwrite image textures')
    lighting,data=estimate_rotating_lighting(source/'inputs/cameras.json',source/'mesh.ply',return_samples=True,achromatic=achromatic)
    if not lighting['accepted']:raise ValueError('Rotation lighting did not pass held-camera validation')
    points,rgb,valid,normals,records,_faces=data;coef=np.asarray(lighting['coefficients'])
    light=np.exp(normals@coef);linear=linear_rgb(rgb);train,_,_=lighting_view_split(records)
    scene=trimesh.load(source/'mesh.obj',force='scene',process=False);updates=[];rejected=[];checks=[]
    for material in mats:
        part=scene.geometry.get(material['name'])
        if part is None:raise ValueError('Material geometry identity missing')
        distance=np.concatenate([trimesh.proximity.closest_point(part,p)[1] for p in np.array_split(points,32)])
        support=valid&(distance<.00002)[None]
        fitting=support&train[:,None];held=support&~train[:,None]
        if fitting.sum()<100 or held.sum()<64:
            rejected.append({'material':material['name'],'reason':'insufficient fitting/held-camera support'});continue
        old=np.asarray(material['base_color_linear'][:3]);new=np.clip(np.median((linear/light)[fitting],axis=0),.001,.95)
        rows=[]
        for i in range(len(records)):
            mask=support[i]
            if mask.sum()<32:continue
            rows.append({'material':material['name'],'train':bool(train[i]),'samples':int(mask.sum()),
                'before_linear_MAE':float(abs(linear[i,mask]-old*light[i,mask]).mean()),
                'after_linear_MAE':float(abs(linear[i,mask]-new*light[i,mask]).mean()),'camera':records[i]['camera'],'step':records[i]['step']})
        edit={'portable_material':material['name'],'old_linear_rgb':old.tolist(),'new_linear_rgb':new.tolist()}
        accepted,_=select_material_updates([edit],rows);checks.extend(rows)
        if accepted:updates.append(edit)
        else:rejected.append(dict(edit,reason='material-specific held-camera improvement insufficient'))
    out.mkdir(parents=True,exist_ok=False);shutil.copytree(source/'inputs',out/'inputs')
    shutil.copy2(source/'scene.blend',out/'inputs/prior_scene.blend')
    cal=json.loads((source/'inputs/cameras.json').read_text())
    cal['retained_scene']={'filename':'prior_scene.blend','sha256':hashlib.sha256((out/'inputs/prior_scene.blend').read_bytes()).hexdigest()}
    for key in ('measurement_mesh','fresh_measurement_candidate'):cal.pop(key,None)
    cal['edit_contract']={'stage':'appearance','preserve_geometry':True}
    (out/'inputs/cameras.json').write_text(json.dumps(cal,indent=2))
    code='import bpy\nupdates='+repr(updates)+'''\nmatched=set()
for material in list(bpy.data.materials):
 if not material.use_nodes:continue
 for node in material.node_tree.nodes:
  if node.type!='BSDF_PRINCIPLED' or node.inputs['Base Color'].is_linked:continue
  old=list(node.inputs['Base Color'].default_value[:3])
  for i,edit in enumerate(updates):
   if (material.name==edit['source_name'] if edit.get('source_name') else max(abs(a-b) for a,b in zip(old,edit['old_linear_rgb']))<1e-6):
    node.inputs['Base Color'].default_value=(*edit['new_linear_rgb'],1)
    material.diffuse_color=(*edit['new_linear_rgb'],1);matched.add(i);break
assert len(matched)==len(updates), 'Material identity changed'
'''
    (out/'accepted.py').write_text(code)
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
    env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
    root=Path(__file__).resolve().parents[2]
    with (out/'render.log').open('w') as log:
        subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
            '--python',str(root/'scripts/blender_viga_render.py'),'--',str(out/'accepted.py'),str(out/'renders'),str(out/'scene.blend'),str(out/'inputs/cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=600)
    same=geometry_signature(source/'mesh.ply')==geometry_signature(out/'mesh.ply')
    if not same:raise ValueError('Material update altered geometry')
    report={'candidate_accepted':bool(updates),'API_calls':0,'GT_read':False,'geometry_unchanged':same,
        'lighting':lighting,'updates':updates,'rejected_updates':rejected,'checks':checks,
        'scope':'Constant-material prior with bounded relative illumination and disjoint acquired validation views. World illumination gauge remains approximate. Unknown surface colour continuation is inferred, not observed; no image-texture replacement.'}
    (out/'appearance_balance.json').write_text(json.dumps(report,indent=2))
    (out/'metadata.json').write_text(json.dumps({'episode_status':'completed','framework':'Rotation-conditioned constant material fit',
        'source':str(source),'API_calls':0,'GT_used_for_generation':False,'geometry_unchanged':same,'candidate_accepted':bool(updates)},indent=2))
    return report


def apply_rotating_lighting(calibration,calibration_path,mesh_path,report_path):
    report=json.loads(Path(report_path).read_text())
    if report.get('accepted') is not True or report.get('GT_read') is not False or report.get('measured_depth_used') is not True:
        raise ValueError('Expected validated sensor-only rotating lighting model')
    for path,key in ((calibration_path,'calibration_sha256'),(mesh_path,'mesh_sha256')):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=report.get(key):raise ValueError('Lighting source checkpoint changed')
    coef=np.asarray(report['coefficients'],float)
    if coef.shape!=(3,3) or not np.isfinite(coef).all() or np.max(np.linalg.norm(coef,axis=0))>1.000001:
        raise ValueError('Invalid bounded illumination coefficients')
    records=calibration['color_observations']
    if len(records)!=len(report['observations']):raise ValueError('Lighting observation count changed')
    for r,audit in zip(records,report['observations']):
        if (r['step'],r['camera'])!=(audit['step'],audit['camera']):raise ValueError('Lighting observation order changed')
        for key,sha in (('rgb','rgb_sha256'),('mask_npy','mask_sha256'),('depth_npy','depth_sha256')):
            if hashlib.sha256(Path(r[key]).read_bytes()).hexdigest()!=audit[sha]:raise ValueError('Lighting source pixels changed')
    for r,audit in zip(records,report['observations']):
        r['world_log_illumination']=coef.tolist()
        r['illumination_audit']={'heldout_pass':True,'rgb_sha256':audit['rgb_sha256'],
            'coefficient_sha256':hashlib.sha256(coef.astype('<f8').tobytes()).hexdigest()}
    calibration['rotation_lighting']={'report':str(report_path),'identified_rank':report['identified_rank'],
        'scope':'Relative diffuse reflectance under an explicit zero-ambient-log gauge. Not absolute albedo or recovered specular/roughness.'}


def select_material_updates(updates,checks):
    """A global color improvement must not hide a locally regressing shader."""
    accepted=[];rejected=[]
    for update in updates:
        rows=[r for r in checks if r['material']==update['portable_material']]
        okay=True
        for train in (True,False):
            group=[r for r in rows if r['train']==train]
            if not group:okay=False;continue
            before=np.average([r['before_linear_MAE'] for r in group],weights=[r['samples'] for r in group])
            after=np.average([r['after_linear_MAE'] for r in group],weights=[r['samples'] for r in group])
            okay&=after<.95*before
        okay&=all(r['after_linear_MAE']<=r['before_linear_MAE']+.01 for r in rows if not r['train'])
        (accepted if okay else rejected).append(update)
    return accepted,rejected


def controlled_light_position(view,reference_view,position=(.3,-.3,.6)):
    """Keep a controlled lighting direction fixed in the initial world frame.

    Distance is fixed: this is a directional approximation, not recovered light.
    """
    rotation=np.asarray(view['object_rotation_to_world'],float)
    reference=np.asarray(reference_view['object_rotation_to_world'],float)
    for r in (rotation,reference):
        if r.shape!=(3,3) or not np.isfinite(r).all() or not np.allclose(r.T@r,np.eye(3),atol=1e-5) or np.linalg.det(r)<.999:
            raise ValueError('Invalid observed object rotation for lighting')
    return rotation.T@reference@np.asarray(position,float)


def fit_constant_materials(source,out,world_lighting=False,holdout_ids=None,chromaticity_only=False):
    """One bounded shader-color correction, checked on held capture images.

    This estimates appearance under the current renderer lighting. It cannot
    infer unseen markings, texture or intrinsic albedo. No target CAD is read.
    """
    import os,subprocess,shutil,trimesh
    from project_paths import WORKSPACE
    from policy.viga_adapter import BLENDER
    from policy.verification_evidence import geometry_signature
    from geometry.model_ray_visibility import ModelRayVisibility
    from geometry.robot_visibility import GripperVisibility
    source=Path(source);out=Path(out)
    meta=json.loads((source/'metadata.json').read_text())
    if meta.get('episode_status')!='completed':raise ValueError('Freeze source before material fitting')
    cal=json.loads((source/'inputs/cameras.json').read_text())
    if world_lighting:
        for v in cal['views']:controlled_light_position(v,cal['views'][0])
        cal['lighting_frame']='initial_world_direction'
    textures=json.loads((source/'texture_report.json').read_text())
    mats=textures['portable_materials']
    if any(m['image'] for m in mats):raise ValueError('Constant-shader fit must not overwrite an image texture')
    scene=trimesh.load(source/'mesh.obj',force='scene',process=False)
    full=trimesh.load(source/'mesh.ply',force='mesh',process=False)
    rays=ModelRayVisibility(full.vertices,full.faces)
    render=source/'renders'
    if meta.get('accepted_execution') is not None:render=render/str(meta['accepted_execution'])
    if holdout_ids is not None and not set(holdout_ids).issubset({v['id'] for v in cal['views']}):
        raise ValueError('Declared material holdouts are missing from calibration')
    out.mkdir(parents=True,exist_ok=False);shutil.copytree(source/'inputs',out/'inputs')
    import zipfile
    project=Path(__file__).resolve().parents[2]
    implementation={}
    with zipfile.ZipFile(out/'source_snapshot.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in ('src/geometry/rgb_appearance_balance.py','scripts/calibrate_rgb_appearance.py',
                         'scripts/blender_viga_render.py','scripts/blender_observed_texture.py'):
            data=(project/relative).read_bytes();archive.writestr(relative,data)
            implementation[relative]=hashlib.sha256(data).hexdigest()
    fit_render=render
    if world_lighting:
        # First correct the observation model at unchanged material values.
        # Estimating colors against the OLD light frame then applying them to a
        # different light frame conflates two separate changes.
        shutil.copy2(source/'scene.blend',out/'inputs/prior_scene.blend')
        baseline_cal=dict(cal,retained_scene={'filename':'prior_scene.blend','sha256':hashlib.sha256((out/'inputs/prior_scene.blend').read_bytes()).hexdigest()})
        for key in ('measurement_mesh','fresh_measurement_candidate'):baseline_cal.pop(key,None)
        (out/'inputs/cameras.json').write_text(json.dumps(baseline_cal,indent=2))
        (out/'lighting_baseline.py').write_text('import bpy\n')
        env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
        env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
        root=Path(__file__).resolve().parents[2];fit_render=out/'lighting_baseline'
        with (out/'lighting_baseline.log').open('w') as log:
            subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
                '--python',str(root/'scripts/blender_viga_render.py'),'--',str(out/'lighting_baseline.py'),str(fit_render),str(out/'baseline_scene.blend'),str(out/'inputs/cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=600)
    samples=[];updates=[];sampling_audit=[]
    for material in mats:
        part=scene.geometry.get(material['name'])
        if part is None:raise ValueError('Portable material/geometry identity missing')
        points,ids=trimesh.sample.sample_surface(part,2500,seed=29);normal=part.face_normals[ids]
        material_samples=[]
        for v in cal['views']:
            eye=np.asarray(v['camera_position_object']);rotation=np.asarray(v['camera_rotation_ros_to_object'])
            pc=(points-eye)@rotation;fx,fy,cx,cy=v['intrinsics']
            uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*[fx,fy]+[cx,cy];xy=np.rint(uv).astype(int)
            if v.get('mask'):
                mask=np.asarray(Image.open(source/'inputs'/v['mask']).convert('L'))>127
            else:
                if v.get('phase')!='pregrasp':raise ValueError('Unmasked held views cannot fit materials')
                # Raw calibrated fixtures have no SAM mask. Eroded current
                # alpha only chooses interior candidate pixels, NOT evidence
                # of a correct target silhouette; held-out RGB checks remain.
                alpha=render/f"alpha_{v['id']}.png"
                if alpha.exists():mask=np.asarray(Image.open(alpha).convert('L'))>127
                else:
                    rgba=Image.open(render/f"view_{v['id']}.png")
                    if 'A' not in rgba.getbands():raise ValueError('Unmasked fixture render needs actual alpha')
                    mask=np.asarray(rgba.getchannel('A'))>127
            mask=cv2.erode(mask.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
            good=(pc[:,2]>.01)&(xy[:,0]>=0)&(xy[:,0]<v['width'])&(xy[:,1]>=0)&(xy[:,1]<v['height'])
            index=np.flatnonzero(good);good[index]&=mask[xy[index,1],xy[index,0]]
            delta=eye-points;delta/=np.linalg.norm(delta,axis=1,keepdims=True)
            good&=(normal*delta).sum(1)>.4
            good&=rays.visible(eye,points,tolerance_m=.0003)
            if v.get('robot_grippers'):
                good&=GripperVisibility(dict(v,step=v['capture_index'])).unoccluded(eye,points)
            target=np.asarray(Image.open(source/'inputs'/v['image']).convert('RGB'))/255.
            prediction=np.asarray(Image.open(render/f"view_{v['id']}.png").convert('RGB'))/255.
            fitting=np.asarray(Image.open(fit_render/f"view_{v['id']}.png").convert('RGB'))/255.
            index=np.flatnonzero(good);pixels=xy[index]
            observed=linear_rgb(target[pixels[:,1],pixels[:,0]]);predicted=linear_rgb(prediction[pixels[:,1],pixels[:,0]])
            fit_values=linear_rgb(fitting[pixels[:,1],pixels[:,0]])
            valid=(observed.min(1)>.005)&(observed.max(1)<.98)&(predicted.min(1)>.01)&(fit_values.min(1)>.01)
            sampling_audit.append({'material':material['name'],'view':v['id'],'visible_samples':len(observed),
                'saturated_samples':int((observed.max(1)>=.98).sum()),'retained_samples':int(valid.sum())})
            pixels=pixels[valid];observed=observed[valid];predicted=predicted[valid]
            if len(pixels)<30:continue
            row={'material':material['name'],'view':v['id'],'train':v['id'] not in holdout_ids if holdout_ids is not None else v.get('phase')=='pregrasp',
                'pixels':pixels,'observed':observed,'before':predicted,'fit_baseline':fit_values[valid]}
            material_samples.append(row);samples.append(row)
        training=[r for r in material_samples if r['train']]
        validation=[r for r in material_samples if not r['train']]
        if not training or not validation:continue
        ratios=np.concatenate([r['observed']/r['fit_baseline'] for r in training])
        old=np.asarray(material['base_color_linear'][:3])
        if chromaticity_only:
            new=fit_material_chromaticity(np.concatenate([r['observed'] for r in training]),old)
            gain=new/np.maximum(old,1e-8)
        else:
            gain=np.clip(np.median(ratios,axis=0),.25,4.)
            new=np.clip(old*gain,.001,.95)
        updates.append({'portable_material':material['name'],'source_name':material.get('source_name'),'old_linear_rgb':old.tolist(),
            'new_linear_rgb':new.tolist(),'gain':gain.tolist(),'training_samples':sum(len(r['pixels']) for r in training),
            'heldout_samples':sum(len(r['pixels']) for r in validation)})
    if not updates:raise ValueError('No constant material has both clean fitting and held-out support')
    shutil.copy2(source/'scene.blend',out/'inputs/prior_scene.blend')
    cal['retained_scene']={'filename':'prior_scene.blend','sha256':hashlib.sha256((out/'inputs/prior_scene.blend').read_bytes()).hexdigest()}
    cal.pop('measurement_mesh',None);cal.pop('fresh_measurement_candidate',None)
    (out/'inputs/cameras.json').write_text(json.dumps(cal,indent=2)+'\n')
    code='import bpy\nupdates='+repr(updates)+'''
used={m for obj in bpy.context.scene.objects if obj.type=='MESH' for m in obj.data.materials if m}
resolved=[]
for edit in updates:
 matches=[]
 for material in used:
  if not material.use_nodes:continue
  for node in material.node_tree.nodes:
   if node.type!='BSDF_PRINCIPLED' or node.inputs['Base Color'].is_linked:continue
   old=list(node.inputs['Base Color'].default_value[:3])
   if edit.get('source_name') and material.name!=edit['source_name']:continue
   if max(abs(a-b) for a,b in zip(old,edit['old_linear_rgb']))<1e-6:matches.append((material,node))
 assert len(matches)==1, 'Ambiguous or stale material identity; no colour edit applied'
 resolved.append((*matches[0],edit))
for material,node,edit in resolved:
 node.inputs['Base Color'].default_value=(*edit['new_linear_rgb'],1)
 material.diffuse_color=(*edit['new_linear_rgb'],1)
'''
    (out/'model.py').write_text(code)
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
    env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
    root=Path(__file__).resolve().parents[2]
    with (out/'render.log').open('w') as log:
        subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
            '--python',str(root/'scripts/blender_viga_render.py'),'--',str(out/'model.py'),str(out/'renders'),str(out/'scene.blend'),str(out/'inputs/cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=600)
    def evaluate_render():
        checks=[]
        for row in samples:
            im=np.asarray(Image.open(out/'renders'/f"view_{row['view']}.png").convert('RGB'))/255.;xy=row['pixels']
            after=linear_rgb(im[xy[:,1],xy[:,0]])
            checks.append({'material':row['material'],'view':row['view'],'train':row['train'],'samples':len(xy),
                'before_linear_MAE':float(np.abs(row['before']-row['observed']).mean()),
                'after_linear_MAE':float(np.abs(after-row['observed']).mean()),
                'before_chromaticity_MAE':float(np.abs(rgb_chromaticity(row['before'])-rgb_chromaticity(row['observed'])).mean()),
                'after_chromaticity_MAE':float(np.abs(rgb_chromaticity(after)-rgb_chromaticity(row['observed'])).mean())})
        return checks
    checks=evaluate_render();initial_checks=checks
    metric='chromaticity_MAE' if chromaticity_only else 'linear_MAE'
    def gate_rows(rows):
        return [dict(r,before_linear_MAE=r['before_'+metric],after_linear_MAE=r['after_'+metric]) for r in rows]
    selected,rejected=select_material_updates(updates,gate_rows(checks))
    if rejected:
        # Rebuild from the original checkpoint, retaining only validated
        # material edits. Do not keep a globally better but locally wrong patch.
        code=code.replace('updates='+repr(updates),'updates='+repr(selected),1)
        (out/'model.py').write_text(code)
        with (out/'render.log').open('a') as log:
            subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
                '--python',str(root/'scripts/blender_viga_render.py'),'--',str(out/'model.py'),str(out/'renders'),str(out/'scene.blend'),str(out/'inputs/cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=600)
        checks=evaluate_render()
    def error(train,key):
        rows=[r for r in checks if r['train']==train];return float(np.average([r[key] for r in rows],weights=[r['samples'] for r in rows]))
    same_geometry=geometry_signature(source/'mesh.ply')==geometry_signature(out/'mesh.ply')
    accepted=bool(selected and same_geometry and all(error(t,'after_'+metric)<.95*error(t,'before_'+metric) for t in (True,False))
        and all(r['after_'+metric]<=r['before_'+metric]+.01 for r in checks if not r['train']))
    report={'candidate_accepted':accepted,'method':'constant_material_chromaticity_at_fixed_luminance' if chromaticity_only else 'constant_material_RGB_ratio_proposal_with_actual_render_validation',
        'acceptance_metric':metric,'sampling_audit':sampling_audit,
        'implementation_sha256':implementation,
        'training_metric_before':error(True,'before_'+metric),'training_metric_after':error(True,'after_'+metric),
        'heldout_metric_before':error(False,'before_'+metric),'heldout_metric_after':error(False,'after_'+metric),
        'GT_read':False,'API_calls':0,'geometry_unchanged':same_geometry,'updates':selected,'rejected_updates':rejected,
        'initial_checks':initial_checks,'checks':checks,
        'training_before':error(True,'before_linear_MAE'),'training_after':error(True,'after_linear_MAE'),
        'heldout_before':error(False,'before_linear_MAE'),'heldout_after':error(False,'after_linear_MAE'),
        'source_scene_sha256':cal['retained_scene']['sha256'],'quality_pass':False,
        'lighting_frame':cal.get('lighting_frame','object'),'lighting_recovered':False,
        'heldout_view_ids':holdout_ids,'unmasked_view_selection':'Eroded generated alpha and mesh visibility; not an observed target mask',
        'scope':('Relative chromaticity correction with unchanged previous material luminance; neutral response assumption, no absolute albedo recovery. ' if chromaticity_only else '')+'Fit pregrasp views, validate on held views using the same frozen, visibility/robot-filtered surface pixels. Source generator saw both groups. Constant material continuation is inferred; neither intrinsic reflectance nor unseen texture is recovered.'}
    (out/'appearance_balance.json').write_text(json.dumps(report,indent=2)+'\n')
    fixture=any(v.get('object_pose_source')=='known_static_fixture_calibration' for v in cal['views'])
    (out/'metadata.json').write_text(json.dumps({'episode_status':'completed','GT_used_for_generation':bool(fixture or meta.get('GT_used_for_generation')),'API_calls':0,
        'candidate_accepted':accepted,'method':report['method'],'source':str(source),'quality_accepted':False,
        'GT_geometry_used_for_generation':False,
        'known_fixture_pose_used':fixture,'GT_pose_used_for_generation':fixture,
        'strict_unknown_pose_sensor_only_episode':False,
        'source_generation_provenance':{k:meta.get(k) for k in ('GT_used_for_generation','GT_geometry_used_for_generation','known_fixture_pose_used','source_evaluation_informed')},
        'comparison_label':'Fixed geometry + RGB chromaticity correction (0 API)' if chromaticity_only else 'Fixed geometry + RGB material fit (0 API)'},indent=2)+'\n')
    return report


def solve_gains(count,edges,anchors,bounds=(.5,2.5)):
    anchors=set(anchors);reachable=set(anchors)
    while True:
        previous=set(reachable)
        for edge in edges:
            if edge['i'] in reachable or edge['j'] in reachable:reachable.update((edge['i'],edge['j']))
        if previous==reachable:break
    unknown=sorted(reachable-anchors);indices={i:n for n,i in enumerate(unknown)}
    rows=[];targets=[]
    for edge in edges:
        i,j=edge['i'],edge['j']
        if i not in reachable or j not in reachable or (i in anchors and j in anchors):continue
        row=np.zeros(len(unknown))
        if i in indices:row[indices[i]]=-1
        if j in indices:row[indices[j]]=1
        weight=np.sqrt(min(edge['samples'],400))/(edge['mad_log_luminance']+.03)
        rows.append(row*weight);targets.append(edge['log_ratio_i_over_j']*weight)
    gains=np.ones(count)
    if rows:
        result=lsq_linear(np.array(rows),np.array(targets),bounds=np.log(bounds),tol=1e-10)
        if not result.success:raise ValueError('RGB gain graph did not converge')
        gains[unknown]=np.exp(result.x)
    return gains,sorted(set(range(count))-reachable)


def robust_overlap_edges(rgb,validity,eyes,minimum_samples=64):
    """Reject nonuniform/colour-inconsistent overlap before fitting exposure.

    Columns refer to the same surface samples, not similarly coloured objects.
    Alternating columns are reserved for a held-out photometric check.
    """
    rgb=np.asarray(rgb,float);validity=np.asarray(validity,bool);eyes=np.asarray(eyes,float)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or validity.shape!=rgb.shape[:2] or eyes.shape!=(len(rgb),3):
        raise ValueError('Invalid corresponding surface colour arrays')
    if not np.isfinite(rgb).all() or not np.isfinite(eyes).all() or (rgb<0).any() or (rgb>1).any() or (np.linalg.norm(eyes,axis=1)<1e-9).any():
        raise ValueError('Corresponding colours and camera positions must be finite and bounded')
    if not isinstance(minimum_samples,int) or minimum_samples<4:raise ValueError('At least four overlap samples required for fit and holdout')
    lum=linear_rgb(rgb)@np.array([.2126,.7152,.0722]);edges=[];rejected=[]
    directions=eyes/np.maximum(np.linalg.norm(eyes,axis=1,keepdims=True),1e-12)
    chroma=rgb/np.maximum(rgb.sum(axis=2,keepdims=True),1e-9)
    for i in range(len(rgb)):
        for j in range(i+1,len(rgb)):
            angle=float(np.degrees(np.arccos(np.clip(directions[i]@directions[j],-1,1))))
            shared=validity[i]&validity[j]&(lum[i]>.02)&(lum[j]>.02)&(lum[i]<.85)&(lum[j]<.85)
            ids=np.flatnonzero(shared)
            if angle>60 or len(ids)<minimum_samples:continue
            ratio=np.log(lum[i,ids])-np.log(lum[j,ids]);train=ratio[::2];held=ratio[1::2]
            median=float(np.median(train));mad=float(np.median(np.abs(train-median)))
            chromatic=float(np.median(np.linalg.norm(chroma[i,ids]-chroma[j,ids],axis=1)))
            error=float(np.median(np.abs(held-median)))
            row={'i':i,'j':j,'samples':len(ids),'angle_deg':angle,'log_ratio_i_over_j':median,
                 'mad_log_luminance':mad,'heldout_log_ratios':held.tolist(),
                 'heldout_median_residual':error,'median_chromaticity_distance':chromatic}
            if mad>.12 or error>.15 or chromatic>.08:
                rejected.append({**{k:v for k,v in row.items() if k!='heldout_log_ratios'},'reason':'nonuniform_or_inconsistent_overlap'});continue
            edges.append(row)
    return edges,rejected


def validate_gain_graph(gains,edges):
    """Check held-out corresponding pixels, not the fitted edge medians."""
    checks=[]
    for e in edges:
        held=np.asarray(e['heldout_log_ratios']);before=float(np.median(np.abs(held)))
        after=float(np.median(np.abs(held+np.log(gains[e['i']])-np.log(gains[e['j']]))))
        checks.append({'i':e['i'],'j':e['j'],'before':before,'after':after})
    okay=bool(checks and all(e['after']<=e['before']+.025 for e in checks)
              and np.mean([e['after'] for e in checks])<np.mean([e['before'] for e in checks])-.01)
    return okay,checks


def fit_spatial_gains(rgb,validity,pixel_uv,eyes,anchors,grid_size=4,pair_balanced=False,pair_guarded=False):
    """Smooth per-view log-exposure fields, tested on held-out surface points.

    This is a conditional illumination model, not intrinsic albedo recovery.
    Correspondence/pose errors can still masquerade as photometric changes.
    """
    from scipy.sparse import coo_matrix,vstack,diags
    rgb=np.asarray(rgb,float);valid=np.asarray(validity,bool);uv=np.asarray(pixel_uv,float);eyes=np.asarray(eyes,float)
    if rgb.ndim!=3 or rgb.shape[-1]!=3 or valid.shape!=rgb.shape[:2] or uv.shape!=(*rgb.shape[:2],2):raise ValueError('Invalid spatial overlap arrays')
    if eyes.shape!=(len(rgb),3) or not np.isfinite(eyes).all() or (np.linalg.norm(eyes,axis=1)<1e-9).any():raise ValueError('Invalid spatial camera positions')
    if not np.isfinite(rgb).all() or not np.isfinite(uv).all() or np.any(rgb<0) or np.any(rgb>1):raise ValueError('Invalid RGB/UV values')
    if grid_size not in (3,4,5) or not anchors or any(not 0<=i<len(rgb) for i in anchors):raise ValueError('Invalid gain grid or anchors')
    size=grid_size;count=len(rgb);nodes=size*size;unknown=[i for i in range(count) if i not in anchors];lookup={v:i for i,v in enumerate(unknown)}
    lum=linear_rgb(rgb)@np.array([.2126,.7152,.0722]);chroma=rgb/np.maximum(rgb.sum(axis=-1,keepdims=True),1e-8)
    direction=eyes/np.maximum(np.linalg.norm(eyes,axis=1,keepdims=True),1e-9)
    p=np.clip(uv,0,1)*(size-1);base=np.minimum(np.floor(p).astype(int),size-2);fraction=p-base
    index=[];weight=[]
    for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
        index.append((base[:,:,1]+dy)*size+base[:,:,0]+dx)
        weight.append((fraction[:,:,0] if dx else 1-fraction[:,:,0])*(fraction[:,:,1] if dy else 1-fraction[:,:,1]))
    index=np.stack(index,axis=-1);weight=np.stack(weight,axis=-1)
    pairs=[];reachable=set(anchors)
    for i in range(count):
        for j in range(i+1,count):
            if direction[i]@direction[j]<.5:continue
            shared=valid[i]&valid[j]&(lum[i]>.02)&(lum[j]>.02)&(lum[i]<.85)&(lum[j]<.85)&(np.linalg.norm(chroma[i]-chroma[j],axis=1)<.08)
            ids=np.flatnonzero(shared)
            if len(ids)>=96:pairs.append((i,j,ids))
    while True:
        old=set(reachable)
        for i,j,_ in pairs:
            if i in reachable or j in reachable:reachable.update((i,j))
        if old==reachable:break
    rows=[];cols=[];values=[];targets=[];data_pairs=[];training_counts=[];support=np.zeros((count,nodes),int)
    for i,j,ids in pairs:
        if i not in reachable or j not in reachable or i in anchors and j in anchors:continue
        train=ids[ids%3!=0];held=ids[ids%3==0]
        if len(train)<64 or len(held)<24:continue
        start=len(targets);r=np.arange(start,start+len(train));targets.extend((np.log(lum[i,train])-np.log(lum[j,train])).tolist())
        for view,sign in [(i,-1),(j,1)]:
            np.add.at(support[view],index[view,train].ravel(),1)
            if view in lookup:
                rows.extend(np.repeat(r,4));cols.extend((lookup[view]*nodes+index[view,train]).ravel());values.extend((sign*weight[view,train]).ravel())
        data_pairs.append((i,j,held))
        training_counts.append(len(train))
    grids=np.zeros((count,size,size));unanchored=sorted(set(range(count))-reachable)
    if not targets or not unknown:return {'accepted':False,'log_gain_grids':grids.tolist(),'checks':[],'unanchored_views':unanchored}
    matrix=coo_matrix((values,(rows,cols)),shape=(len(targets),len(unknown)*nodes)).tocsr();target=np.asarray(targets)
    regrows=[];regcols=[];regvalues=[];row=0
    for view in unknown:
        for y in range(size):
            for x in range(size):
                node=lookup[view]*nodes+y*size+x
                for xx,yy in [(x+1,y),(x,y+1)]:
                    if xx>=size or yy>=size:continue
                    regrows.extend([row,row]);regcols.extend([node,lookup[view]*nodes+yy*size+xx]);regvalues.extend([2.,-2.]);row+=1
    regularizer=coo_matrix((regvalues,(regrows,regcols)),shape=(row,len(unknown)*nodes)).tocsr()
    regularizer=vstack([regularizer,diags(np.full(len(unknown)*nodes,.05))],format='csr')
    # Equal influence for view pairs prevents densely overlapping, almost
    # duplicate held frames dominating the few pregrasp/held bridges. Weights
    # depend ONLY on training sample counts, not held-out errors.
    balance=np.concatenate([np.full(n,np.median(training_counts)/n) for n in training_counts]) if pair_balanced else np.ones(len(target))
    robust=np.ones(len(target));solution=np.zeros(len(unknown)*nodes)
    boundaries=np.r_[0,np.cumsum(training_counts)];group_weights=np.ones(len(training_counts))
    for _ in range(10 if pair_guarded else 5):
        weights=np.sqrt(robust*balance)
        a=vstack([diags(weights)@matrix,regularizer],format='csr');b=np.r_[target*weights,np.zeros(regularizer.shape[0])]
        fit=lsq_linear(a,b,bounds=(np.log(.5),np.log(2.5)),lsmr_tol=1e-7,max_iter=60)
        if not fit.success:raise ValueError('Spatial appearance solve failed')
        solution=fit.x;robust=np.minimum(1,.08/np.maximum(np.abs(matrix@solution-target),1e-9))
        if pair_guarded:
            residual=matrix@solution-target
            for k,(lo,hi) in enumerate(zip(boundaries[:-1],boundaries[1:])):
                # Protect weaker overlap bridges using TRAINING residuals;
                # never read the later held-point checks to pick a field.
                if np.median(np.abs(residual[lo:hi]))>np.median(np.abs(target[lo:hi]))+.01:
                    group_weights[k]=min(32.,group_weights[k]*2.)
            balance=np.concatenate([np.full(n,group_weights[k]*(np.median(training_counts)/n if pair_balanced else 1.)) for k,n in enumerate(training_counts)])
    for view in unknown:
        if view in reachable:grids[view]=solution[lookup[view]*nodes:(lookup[view]+1)*nodes].reshape(size,size)
    # Unsupported grid nodes remain neutral; validation uses this deployed
    # field, not the unconstrained optimizer output.
    grids.reshape(count,-1)[support<24]=0
    corrections=(grids.reshape(count,-1)[np.arange(count)[:,None,None],index]*weight).sum(axis=-1)
    checks=[]
    for i,j,held in data_pairs:
        diff=np.log(lum[i,held])-np.log(lum[j,held]);corrected=diff+corrections[i,held]-corrections[j,held]
        checks.append({'i':i,'j':j,'points':len(held),'before':float(np.median(np.abs(diff))),'after':float(np.median(np.abs(corrected)))})
    accepted=bool(checks and all(c['after']<=c['before']+.025 for c in checks) and np.mean([c['after'] for c in checks])<np.mean([c['before'] for c in checks])-.01)
    return {'accepted':accepted,'log_gain_grids':grids.tolist() if accepted else np.zeros_like(grids).tolist(),
            'pair_balanced_training':bool(pair_balanced),'pair_weight_source':'training sample counts and residuals' if pair_guarded else 'training sample count only',
            'pair_guarded_training':bool(pair_guarded),'maximum_training_pair_weight':float(group_weights.max()),
            'proposed_log_gain_grids':grids.tolist(),'checks':checks,'unanchored_views':unanchored,'support_counts':support.tolist(),
            'scope':'Bounded smooth log-gain fields; held-out generated-surface samples. Conditional illumination correction, not measured albedo or pose validation.'}


def estimate_mesh_overlap(calibration_path,mesh_path,max_points=12000,spatial=False,pair_balanced=False,pair_guarded=False):
    """Optional generated-surface overlap diagnostic; no sensor depth/MVS/GT.

    Visibility and projection are conditional on the supplied generated mesh
    and estimated poses. This cannot certify correspondences or recover albedo.
    """
    import trimesh
    from geometry.model_ray_visibility import ModelRayVisibility
    calibration_path=Path(calibration_path);cal=json.loads(calibration_path.read_text());views=cal['views']
    mesh=trimesh.load(mesh_path,force='mesh',process=False)
    points,faces=trimesh.sample.sample_surface(mesh,max_points,seed=np.random.default_rng(37))
    normals=mesh.face_normals[faces];rays=ModelRayVisibility(mesh.vertices,mesh.faces)
    colours=[];validity=[];eyes=[];anchors=[];provenance=[];coordinates=[]
    for index,v in enumerate(views):
        # RGB-D recordings still contain valid RGB. This estimator uses only
        # RGB/masks and generated-mesh projection; keep modality provenance
        # instead of forcing callers to erase the depth declaration.
        if v.get('phase')=='pregrasp':anchors.append(index)
        image=calibration_path.parent/v['image'];mask_path=calibration_path.parent/v['mask']
        rgb=np.asarray(Image.open(image).convert('RGB'),np.float32)/255
        mask=cv2.erode((np.asarray(Image.open(mask_path).convert('L'))>127).astype(np.uint8),np.ones((5,5),np.uint8))>0
        eye=np.asarray(v['camera_position_object']);eyes.append(eye);pc=(points-eye)@np.asarray(v['camera_rotation_ros_to_object'])
        k=np.asarray(v['intrinsics']);uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:]
        h,w=mask.shape;xy=np.rint(uv).astype(int);valid=(pc[:,2]>0)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        ids=np.flatnonzero(valid);valid[ids]&=mask[xy[ids,1],xy[ids,0]]
        toward=eye-points;toward/=np.maximum(np.linalg.norm(toward,axis=1,keepdims=True),1e-12)
        valid&=(normals*toward).sum(axis=1)>.3
        ids=np.flatnonzero(valid);valid[ids]&=rays.visible(eye,points[ids])
        colours.append(cv2.remap(rgb,uv[:,0].astype(np.float32)[:,None],uv[:,1].astype(np.float32)[:,None],cv2.INTER_LINEAR).reshape(-1,3))
        coordinates.append(uv/[max(1,w-1),max(1,h-1)])
        validity.append(valid);provenance.append({'view_id':v['id'],'step':v.get('capture_index'),'camera':v.get('source_camera'),
            'rgb_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),'mask_sha256':hashlib.sha256(mask_path.read_bytes()).hexdigest(),'supported_samples':int(valid.sum())})
    if not anchors:raise ValueError('No declared initial RGB anchor')
    edges,rejected=robust_overlap_edges(colours,validity,eyes)
    gains,unanchored=solve_gains(len(views),edges,anchors)
    okay,checks=validate_gain_graph(gains,edges)
    for row,g in zip(provenance,gains):row['proposed_linear_gain']=float(g);row['linear_rgb_gain']=float(g) if okay else 1.
    result={'accepted_photometric_model':okay,'observations':provenance,'anchors':anchors,'unanchored_view_indices':unanchored,
        'edges':[{k:v for k,v in e.items() if k!='heldout_log_ratios'} for e in edges],'rejected_edges':rejected,'heldout_checks':checks,
        'mesh_sha256':hashlib.sha256(Path(mesh_path).read_bytes()).hexdigest(),
        'calibration_sha256':hashlib.sha256(calibration_path.read_bytes()).hexdigest(),'GT_read':False,'sensor_depth_used':False,
        'source_observations_include_depth':any(v.get('has_measured_depth',False) for v in views),
        'scope':'Conditional generated-mesh correspondences with photometric holdout; not independent pose validation, intrinsic albedo, or spatial shadow correction. Unanchored/rejected gains remain one.'}
    if spatial:result['spatial_model']=fit_spatial_gains(colours,validity,coordinates,eyes,anchors,pair_balanced=pair_balanced,pair_guarded=pair_guarded)
    return result


def estimate(calibration_path,mvs,max_points=8000):
    calibration_path=Path(calibration_path);mvs=Path(mvs)
    cal=json.loads(calibration_path.read_text());protocol=json.loads((mvs/'protocol.json').read_text())
    if protocol.get('sensor_depth_used') is not False or protocol.get('GT_used_for_generation') is not False or protocol.get('learned_depth_used'):
        raise ValueError('Appearance balance requires audited RGB correspondence surfaces')
    observations=cal['color_observations']
    if any(r.get('depth_npy') for r in observations):raise ValueError('Sensor depth is not allowed in RGB appearance balance')
    lookup={(r['step'],r['camera']):r for r in observations}
    records=[r for r in protocol['records'] if (r['step'],r['camera']) in lookup]
    xyz=np.load(mvs/'target_points.npz')['xyz'];rng=np.random.default_rng(37)
    if len(xyz)>max_points:xyz=xyz[rng.choice(len(xyz),max_points,replace=False)]
    if len(xyz)<100:raise ValueError('Insufficient RGB surface points for shared appearance')
    colours=[];validity=[];eyes=[];anchors=[];provenance=[]
    for index,r in enumerate(records):
        source=lookup[(r['step'],r['camera'])]
        if source.get('clean_geometry_reference'):anchors.append(index)
        pose=np.array(r['T_object_camera']);pc=(xyz-pose[:3,3])@pose[:3,:3];eyes.append(pose[:3,3])
        k=np.array(r['intrinsics']);uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:]
        mask=cv2.erode(np.load(r['mask_path']).astype(np.uint8),np.ones((3,3),np.uint8))>0
        depth=read_colmap_map(mvs/'workspace/stereo/depth_maps'/(r['name']+'.geometric.bin'))
        h,w=mask.shape;xy=np.rint(uv).astype(int);inside=(pc[:,2]>.01)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        idx=np.where(inside)[0];x,y=xy[idx].T
        valid=np.zeros(len(xyz),bool);valid[idx]=mask[y,x]&np.isfinite(depth[y,x])&(np.abs(depth[y,x]-pc[idx,2])<=.0015)
        full=np.asarray(Image.open(source['rgb']).convert('RGB'));x0,y0,x1,y1=r['crop_xyxy'];crop=full[y0:y1,x0:x1]
        if crop.shape[:2]!=mask.shape:raise ValueError('RGB crop and stereo raster disagree')
        rgb=cv2.remap(crop.astype(np.float32)/255,uv[:,0].astype(np.float32)[:,None],uv[:,1].astype(np.float32)[:,None],cv2.INTER_LINEAR).reshape(-1,3)
        lum=linear_rgb(rgb)@np.array([.2126,.7152,.0722]);valid&=(lum>.015)&(lum<.9)
        colours.append(rgb);validity.append(valid)
        provenance.append({'step':r['step'],'camera':r['camera'],'rgb_sha256':hashlib.sha256(Path(source['rgb']).read_bytes()).hexdigest(),
            'mask_sha256':hashlib.sha256(Path(source['mask_npy']).read_bytes()).hexdigest(),'clean_anchor':index in anchors,'supported_samples':int(valid.sum())})
    if not anchors:raise ValueError('No clean RGB appearance anchor')
    edges,rejected=robust_overlap_edges(colours,validity,eyes)
    edges=[e for e in edges if e['angle_deg']<=45]
    gains,unanchored=solve_gains(len(records),edges,anchors)
    okay,checks=validate_gain_graph(gains,edges)
    for r,g in zip(provenance,gains):r['proposed_linear_gain']=float(g);r['linear_rgb_gain']=float(g) if okay else 1.
    if not okay:gains=np.ones(len(records))
    before=[abs(e['log_ratio_i_over_j']) for e in edges]
    after=[abs(e['log_ratio_i_over_j']+np.log(gains[e['i']])-np.log(gains[e['j']])) for e in edges]
    return {'method':'Bounded scalar linear-RGB gain graph from common RGB-stereo surface samples; all clean references fixed at1',
        'GT_read':False,'sensor_depth_used':False,'calibration_sha256':hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        'source_calibration':str(calibration_path),'mvs':str(mvs),'sampled_points':len(xyz),'fixed_seed':37,
        'constraints':{'gain_bounds':[.5,2.5],'minimum_shared_points':64,'maximum_pair_angle_deg':45,'RGB_surface_consistency_m':.0015},
        'observations':provenance,'edges':[{k:v for k,v in e.items() if k!='heldout_log_ratios'} for e in edges],
        'rejected_edges':rejected,'accepted_photometric_model':okay,'heldout_checks':checks,'unanchored_view_indices':unanchored,
        'median_pair_log_error_before':float(np.median(before)) if before else None,
        'median_pair_log_error_after':float(np.median(after)) if after else None,
        'scope':'Approximate observed-illumination normalization only. No reference color matching, spatial shadow removal, albedo recovery or unseen texture synthesis. Disconnected views keep gain1.'}


def apply_balance(calibration,calibration_path,report_path):
    report=json.loads(Path(report_path).read_text())
    if report.get('accepted_photometric_model') is not True:
        raise ValueError('Appearance model has no passed corresponding-pixel holdout; recalibrate before applying')
    if report.get('GT_read') is not False or report.get('sensor_depth_used') is not False:
        raise ValueError('Appearance calibration provenance is not RGB-only')
    if report['calibration_sha256']!=hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest():
        raise ValueError('Appearance gains belong to a different calibration')
    rows={(r['step'],r['camera']):r for r in report['observations']}
    for r in calibration['color_observations']:
        row=rows.get((r['step'],r['camera']))
        if row is None:continue
        for field,hash_field in [('rgb','rgb_sha256'),('mask_npy','mask_sha256')]:
            if hashlib.sha256(Path(r[field]).read_bytes()).hexdigest()!=row[hash_field]:raise ValueError('Appearance source bytes changed')
        gain=float(row['linear_rgb_gain'])
        if not np.isfinite(gain) or not .5<=gain<=2.500001:raise ValueError('Appearance gain exceeds declared bounds')
        r['observed_linear_gain']=gain
    calibration['appearance_balance']={'report':str(Path(report_path).resolve()),'report_sha256':hashlib.sha256(Path(report_path).read_bytes()).hexdigest(),'scope':report['scope']}


def apply_raw_spatial_balance(calibration,calibration_path,mesh_path,report_path):
    """Apply an accepted field to exact original RGB frames, retaining depth/FK.

    Unlike crop_observations, no synthetic camera records are constructed.
    All frame identities, image bytes, masks and projections must match.
    """
    import copy
    from sensing.vision_geometry import camera,transform
    path=Path(calibration_path);report=json.loads(Path(report_path).read_text())
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if report.get('GT_read') is not False or report.get('sensor_depth_used') is not False or not report.get('spatial_model',{}).get('accepted'):
        raise ValueError('No accepted RGB spatial field')
    if sha(path)!=report['calibration_sha256'] or sha(mesh_path)!=report['mesh_sha256']:
        raise ValueError('Spatial field calibration/mesh mismatch')
    source=json.loads(path.read_text());views=source['views'];rows=report['observations'];grids=report['spatial_model']['log_gain_grids']
    if not len(views)==len(rows)==len(grids):raise ValueError('Spatial field view count mismatch')
    indexed={}
    for view,row,grid in zip(views,rows,grids):
        key=(view.get('capture_index'),view.get('source_camera'))
        if key in indexed or key!=(row['step'],row['camera']):raise ValueError('Ambiguous spatial frame identity')
        if sha(path.parent/view['image'])!=row['rgb_sha256'] or sha(path.parent/view['mask'])!=row['mask_sha256']:
            raise ValueError('Spatial field RGB/mask bytes changed')
        grid=np.asarray(grid,float)
        if grid.ndim!=2 or grid.shape[0]!=grid.shape[1] or grid.shape[0] not in (3,4,5) or not np.isfinite(grid).all() or grid.min()<np.log(.5)-1e-8 or grid.max()>np.log(2.5)+1e-8:
            raise ValueError('Invalid bounded spatial gain field')
        indexed[key]=(view,row,grid)
    result=[];keys=[]
    for record in calibration.get('color_observations',[]):
        key=(record['step'],record['camera']);keys.append(key)
        if key not in indexed or 'observed_log_gain_grid' in record:raise ValueError('Missing frame or already applied spatial field')
        view,row,grid=indexed[key]
        if sha(record['rgb'])!=row['rgb_sha256'] or list(record['intrinsics'])!=view['intrinsics']:
            raise ValueError('Spatial field requires exact raw RGB and intrinsic pixels')
        world,_=camera(record)
        local=np.linalg.inv(transform(record['object_pos_xyz'],record['object_quat_wxyz']))@world
        if not np.allclose(local[:3,3],view['camera_position_object'],atol=1e-7,rtol=0) or not np.allclose(local[:3,:3],view['camera_rotation_ros_to_object'],atol=1e-7,rtol=0):
            raise ValueError('Spatial field requires the same calibrated pose')
        mask=np.load(record['mask_npy'],allow_pickle=False).astype(bool)
        if not np.array_equal(mask,np.asarray(Image.open(path.parent/view['mask']).convert('L'))>127):
            raise ValueError('Spatial field requires the exact foreground mask')
        r=copy.deepcopy(record);r['observed_log_gain_grid']=grid.tolist()
        r['observed_gain_audit']={'heldout_pass':True,'rgb_sha256':row['rgb_sha256'],
            'grid_sha256':hashlib.sha256(grid.astype('<f8').tobytes()).hexdigest(),'report_sha256':sha(report_path)}
        result.append(r)
    if len(keys)!=len(set(keys)) or set(keys)!=set(indexed):raise ValueError('Spatial field must cover all and only original records')
    calibration['color_observations']=result
    calibration['appearance_balance']={'raw_frame_spatial':True,'report':str(Path(report_path).resolve()),
        'scope':'Conditional RGB overlap normalization; exact original records, depth and robot state retained. No intrinsic albedo or GT colour claim.'}


def crop_observations(calibration_path,destination,report_path=None,mesh_path=None):
    """Export explicit calibrated crops, optionally with audited spatial gains.

    Crop fields cannot be applied to full raw camera frames without a crop
    transform. This separate path makes that input change explicit.
    """
    import shutil
    from scipy.spatial.transform import Rotation
    path=Path(calibration_path);destination=Path(destination);cal=json.loads(path.read_text());report=None
    if report_path is not None:
        report=json.loads(Path(report_path).read_text())
        if report.get('GT_read') is not False or report.get('sensor_depth_used') is not False or not report.get('spatial_model',{}).get('accepted'):
            raise ValueError('No accepted RGB-only spatial model')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=report['calibration_sha256'] or mesh_path is None or hashlib.sha256(Path(mesh_path).read_bytes()).hexdigest()!=report['mesh_sha256']:
            raise ValueError('Spatial gain checkpoint/calibration mismatch')
        if len(report['observations'])!=len(cal['views']) or len(report['spatial_model']['log_gain_grids'])!=len(cal['views']):raise ValueError('Spatial view count mismatch')
    # Validate every source before writing output observations.
    for i,v in enumerate(cal['views']):
        if v.get('has_measured_depth'):raise ValueError('RGB-only crop observations cannot include sensor depth')
        if report:
            for key,sha in [('image','rgb_sha256'),('mask','mask_sha256')]:
                if hashlib.sha256((path.parent/v[key]).read_bytes()).hexdigest()!=report['observations'][i][sha]:raise ValueError('Spatial gain source bytes changed')
    destination.mkdir(parents=True,exist_ok=True);rows=[]
    for i,v in enumerate(cal['views']):
        rgb=destination/f'appearance_view_{i}.png';mask=destination/f'appearance_mask_{i}.npy'
        source=path.parent/v['image']
        if source.resolve()!=rgb.resolve():shutil.copy2(source,rgb)
        np.save(mask,np.array(Image.open(path.parent/v['mask']).convert('L'))>127)
        q=Rotation.from_matrix(v['camera_rotation_ros_to_object']).as_quat()
        r={'step':v.get('capture_index',0),'camera':v.get('source_camera',str(v['id'])),'rgb':str(rgb.resolve()),'mask_npy':str(mask.resolve()),
           'intrinsics':v['intrinsics'],'camera_pos_xyz':v['camera_position_object'],'camera_quat_wxyz':[float(q[3]),*q[:3].tolist()],
           'object_pos_xyz':[0,0,0],'object_quat_wxyz':[1,0,0,0],'phase':v.get('phase'),
           'clean_geometry_reference':v.get('phase')=='pregrasp','object_pose_source':v.get('object_pose_source'),'tracking_confidence':.55}
        for key in ('robot_grippers','robot_state_step','RGB_pose_validation','registration_valid','tracking_confidence','clean_geometry_reference'):
            if key in v:r[key]=v[key]
        if report:
            grid=np.array(report['spatial_model']['log_gain_grids'][i],float);r['observed_log_gain_grid']=grid.tolist()
            r['observed_gain_audit']={'heldout_pass':True,'rgb_sha256':report['observations'][i]['rgb_sha256'],
                'grid_sha256':hashlib.sha256(grid.astype('<f8').tobytes()).hexdigest(),'report_sha256':hashlib.sha256(Path(report_path).read_bytes()).hexdigest()}
        rows.append(r)
    return rows


def censored_residual(predicted,observed,saturation=.98,black=.001):
    """Clipped camera samples are inequalities, not discarded whole RGB rows."""
    predicted=np.asarray(predicted,float);observed=np.asarray(observed,float)
    residual=predicted-observed
    return np.where(observed>=saturation,np.minimum(predicted-saturation,0),
                    np.where(observed<=black,np.maximum(predicted-black,0),residual))


def fit_calibrated_materials(source,out,lighting_path,holdout_ids=(6,7),iterations=6):
    """Fixed geometry/material identities, calibrated-light finite differences.

    Inverse-rendering separation follows nvdiffrec's material/light distinction;
    this CPU Blender implementation is not nvdiffrec. Calibration is supplied
    independently of target reflectance. Retains saturated channels as bounds,
    fits training views only, validates actual held renders. No target CAD read.
    """
    import os,subprocess,shutil,zipfile,trimesh
    from scipy.optimize import least_squares
    from project_paths import WORKSPACE
    from policy.viga_adapter import BLENDER
    from policy.verification_evidence import geometry_signature
    from geometry.model_ray_visibility import ModelRayVisibility
    source=Path(source).resolve();out=Path(out).resolve();lighting_path=Path(lighting_path).resolve()
    calibration=json.loads((source/'inputs/cameras.json').read_text());lighting=json.loads(lighting_path.read_text())
    if lighting.get('schema')!='calibrated_static_area_v1':raise ValueError('Explicit acquisition calibration required')
    if set(holdout_ids)-{v['id'] for v in calibration['views']}:raise ValueError('Missing held calibration views')
    for view in calibration['views']:
        if view.get('object_pose_source')!='known_static_fixture_calibration':raise ValueError('Only fixed calibrated fixtures supported')
        if hashlib.sha256((source/'inputs'/view['image']).read_bytes()).hexdigest()!=lighting['input_sha256'].get(view['image']):
            raise ValueError('Capture lighting is not bound to these RGB files')
    out.mkdir(parents=True,exist_ok=False);shutil.copytree(source/'inputs',out/'inputs')
    shutil.copy2(source/'scene.blend',out/'inputs/prior_scene.blend')
    calibration.update(capture_lighting=lighting,radiometric_output=True,geometry_diagnostics=False,
        retained_scene={'filename':'prior_scene.blend','sha256':hashlib.sha256((out/'inputs/prior_scene.blend').read_bytes()).hexdigest()},
        edit_contract={'stage':'appearance','preserve_geometry':True})
    for key in ('measurement_mesh','fresh_measurement_candidate'):calibration.pop(key,None)
    (out/'inputs/cameras.json').write_text(json.dumps(calibration,indent=2))
    root=Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(out/'source_snapshot.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in ('src/geometry/rgb_appearance_balance.py','scripts/calibrate_rgb_appearance.py','scripts/blender_viga_render.py','scripts/blender_observed_texture.py'):
            z.write(root/f,f)
    materials=json.loads((source/'texture_report.json').read_text())['portable_materials']
    if any(m.get('image') for m in materials):raise ValueError('Do not replace UV appearance with constant materials')
    original=np.array([m['base_color_linear'][:3] for m in materials]);names=[m['name'] for m in materials]
    def program(colours):
        edits=[{'source_name':m.get('source_name'),'old':m['base_color_linear'][:3],'new':c.tolist()} for m,c in zip(materials,colours)]
        return 'import bpy\nedits='+repr(edits)+'''
used={m for obj in bpy.context.scene.objects if obj.type=='MESH' for m in obj.data.materials if m}
resolved=[]
for e in edits:
 matches=[]
 for m in used:
  if not m.use_nodes:continue
  for n in m.node_tree.nodes:
   if n.type!='BSDF_PRINCIPLED' or n.inputs['Base Color'].is_linked:continue
   if (m.name==e['source_name'] if e['source_name'] else max(abs(a-b) for a,b in zip(n.inputs['Base Color'].default_value[:3],e['old']))<1e-6):matches.append((m,n))
 if len(matches)!=1:raise ValueError('Ambiguous material identity')
 resolved.append((matches[0],e))
for (m,n),e in resolved:
 n.inputs['Base Color'].default_value=(*e['new'],1);m.diffuse_color=(*e['new'],1)
'''
    env={k:v for k,v in os.environ.items() if not any(w in k.upper() for w in ('KEY','TOKEN','AUTH','SECRET'))}
    env.update(LD_LIBRARY_PATH=str(WORKSPACE/'omnisugar/envs/isaac/lib'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
    def render(colours,tag):
        code=out/'model.py';code.write_text(program(colours))
        with (out/'render.log').open('a') as log:
            log.write('\nCAPTURE FIT '+tag+'\n');log.flush()
            subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
                '--python',str(root/'scripts/blender_viga_render.py'),'--',str(code),str(out/'renders'),str(out/'scene.blend'),str(out/'inputs/cameras.json')],
                env=env,stdout=log,stderr=log,check=True,timeout=900)
        return {v['id']:np.load(out/'renders'/f"linear_{v['id']}.npy") for v in calibration['views']}
    baseline=render(original,'same capture light baseline')
    scene=trimesh.load(source/'mesh.obj',force='scene',process=False);mesh=trimesh.load(source/'mesh.ply',force='mesh',process=False)
    rays=ModelRayVisibility(mesh.vertices,mesh.faces);samples=[]
    for index,material in enumerate(materials):
        part=scene.geometry[material['name']];points,faces=trimesh.sample.sample_surface(part,4000,seed=29);normals=part.face_normals[faces]
        for v in calibration['views']:
            eye=np.array(v['camera_position_object']);pc=(points-eye)@np.array(v['camera_rotation_ros_to_object']);k=np.array(v['intrinsics'])
            xy=np.rint(pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:]).astype(int)
            valid=(pc[:,2]>.01)&(xy[:,0]>=0)&(xy[:,0]<v['width'])&(xy[:,1]>=0)&(xy[:,1]<v['height'])
            toward=eye-points;toward/=np.maximum(np.linalg.norm(toward,axis=1,keepdims=True),1e-12)
            valid&=(normals*toward).sum(1)>.4;valid&=rays.visible(eye,points,tolerance_m=.0003)
            # Reject edge pixels using the model's silhouette; this mask is a
            # sampling guard, never a claim that the observed outline matches.
            im=Image.open(out/'renders'/f"view_{v['id']}.png")
            mask=cv2.erode((np.asarray(im.getchannel('A'))>250).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
            ids=np.flatnonzero(valid);valid[ids]&=mask[xy[ids,1],xy[ids,0]];xy=np.unique(xy[valid],axis=0)
            if len(xy)<20:continue
            rgb=np.asarray(Image.open(source/'inputs'/v['image']).convert('RGB'))/255.
            samples.append({'material':index,'view':v['id'],'train':v['id'] not in holdout_ids,'xy':xy,'observed':linear_rgb(rgb[xy[:,1],xy[:,0]])})
    if not samples or not any(not s['train'] for s in samples):raise ValueError('No held evidence')
    def pixels(images,s):return images[s['view']][s['xy'][:,1],s['xy'][:,0]]
    def metrics(images):
        return [{'material':names[s['material']],'view':s['view'],'train':s['train'],'samples':len(s['xy']),
                 'error':float(np.abs(censored_residual(pixels(images,s),s['observed'])).mean())} for s in samples]
    def score(rows,train):
        group=[r for r in rows if r['train']==train]
        return float(np.average([r['error'] for r in group],weights=[r['samples'] for r in group]))
    before=metrics(baseline);black=render(np.zeros_like(original),'black material finite difference');white=render(np.ones_like(original),'white material finite difference')
    derivatives={v:np.maximum(white[v]-black[v],1e-5) for v in white}
    colours=original.copy();current=baseline;best_train=score(before,True);history=[]
    for iteration in range(iterations):
        proposal=colours.copy()
        for m in range(len(materials)):
            rows=[s for s in samples if s['material']==m and s['train']]
            if len(rows)<2:continue
            observed=np.concatenate([s['observed'] for s in rows]);predicted=np.concatenate([pixels(current,s) for s in rows]);derivative=np.concatenate([pixels(derivatives,s) for s in rows])
            def residual(c):return censored_residual(predicted+derivative*(c-colours[m]),observed).ravel()
            fit=least_squares(residual,np.clip(colours[m],.001,.95),bounds=(.001,.95),loss='soft_l1',f_scale=.03,max_nfev=80)
            proposal[m]=fit.x
        candidate=render(proposal,f'fit {iteration+1}');checks=metrics(candidate);value=score(checks,True)
        history.append({'iteration':iteration+1,'training_error':value,'selected_by':'training only','colours':proposal.tolist()})
        if value>=best_train:break
        improvement=(best_train-value)/max(best_train,1e-12)
        best_train=value;colours=proposal;current=candidate
        if improvement<.01:break
    # Evaluate held images only after training selection. Per-material vetoes
    # prevent a global improvement from publishing a locally worse colour.
    checks=metrics(current);accepted_material=[];rejected_material=[]
    for m,name in enumerate(names):
        good=True
        for train in (True,False):
            ids=[i for i,r in enumerate(before) if r['material']==name and r['train']==train]
            if not ids:good=False;continue
            weights=[before[i]['samples'] for i in ids]
            b=np.average([before[i]['error'] for i in ids],weights=weights);a=np.average([checks[i]['error'] for i in ids],weights=weights)
            good&=a<.95*b
            if not train:good&=all(checks[i]['error']<=before[i]['error']+.01 for i in ids)
        (accepted_material if good else rejected_material).append(name)
        if not good:colours[m]=original[m]
    current=render(colours,'final per-material held check');checks=metrics(current)
    same=geometry_signature(source/'mesh.ply')==geometry_signature(out/'mesh.ply')
    accepted=bool(accepted_material and same and score(checks,False)<.95*score(before,False) and score(checks,True)<.95*score(before,True))
    report={'method':'calibrated_lighting_censored_inverse_material_fit','candidate_accepted':accepted,'API_calls':0,'GT_geometry_or_material_read':False,
        'known_capture_lighting':True,'geometry_unchanged':same,'baseline_checks':before,'final_checks':checks,'history':history,
        'training_before':score(before,True),'training_after':score(checks,True),'heldout_before':score(before,False),'heldout_after':score(checks,False),
        'accepted_materials':accepted_material,'rejected_materials':rejected_material,'source':str(source),'holdout_view_ids':list(holdout_ids),
        'old_linear_rgb':original.tolist(),'new_linear_rgb':colours.tolist(),
        'saturated_channels':int(sum((s['observed']>=.98).sum() for s in samples)),'sample_channels':int(sum(s['observed'].size for s in samples)),
        'scope':'Known static capture light, fixed existing BRDF roughness/metallicity; finite differences approximate indirect light. No robot episode or unknown-light albedo claim.'}
    (out/'appearance_balance.json').write_text(json.dumps(report,indent=2))
    meta=json.loads((source/'metadata.json').read_text())
    meta.update(episode_status='completed',source=str(source),method=report['method'],API_calls=0,api_used=False,
        candidate_accepted=accepted,quality_accepted=False,full_asset_accepted=False,robot_reexecuted=False,
        comparison_label='Calibrated light + material fit (0 API)',known_capture_lighting=True,known_fixture_pose_used=True)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));shutil.copy2(out/'model.py',out/'accepted.py')
    return report
