"""Frozen RGB-only bundle adjustment with calibrated clean poses fixed.

This diagnoses held-object visual registration. It does not change the camera
FK/calibration or read a reference mesh. Unconnected/weak views stay fixed.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,os,shutil,sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from sensing.rgb_correspondence import initialize_static_map


def refine(source,output,gpu='3',fixed_points=False,database_cache=None,component_anchors=False):
    sys.path.insert(0,os.getenv('PYCOLMAP_ROOT',str(WORKSPACE/'omnisugar/software/pycolmap-cuda12')))
    import pycolmap as p
    source=Path(source);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((source/'protocol.json').read_text());records=protocol['records']
    if protocol.get('sensor_depth_used') is not False or protocol.get('GT_used_for_generation') is not False:raise ValueError('Untrusted MVS provenance')
    reconstruction=p.Reconstruction(str(source/'workspace/sparse'));masks=output/'masks';masks.mkdir()
    for rec in records:Image.fromarray(np.load(rec['mask_path']).astype('uint8')*255).save(masks/(rec['name']+'.png'))
    database=output/'features.db';reader=p.ImageReaderOptions();reader.camera_model='PINHOLE';reader.mask_path=masks
    feature=p.FeatureExtractionOptions();feature.num_threads=4;feature.gpu_index=gpu
    if database_cache:shutil.copy2(database_cache,database)
    else:p.extract_features(database,source/'workspace/images',camera_mode=p.CameraMode.PER_IMAGE,reader_options=reader,extraction_options=feature,device=p.Device.cuda)
    with p.Database.open(database) as db:
        for image_id,image in reconstruction.images.items():
            observed=db.read_image_with_name(image.name)
            if observed.image_id!=image_id or observed.camera_id!=image.camera_id:raise ValueError('Feature database/image IDs differ from calibrated model')
            db.update_camera(reconstruction.cameras[image.camera_id])
    matching=p.FeatureMatchingOptions();matching.num_threads=4;matching.gpu_index=gpu;matching.guided_matching=True
    if not database_cache:p.match_exhaustive(database,matching_options=matching,device=p.Device.cuda)
    options=p.IncrementalPipelineOptions();options.num_threads=4
    options.ba_refine_focal_length=False;options.ba_refine_principal_point=False;options.ba_refine_extra_params=False;options.ba_refine_sensor_from_rig=False
    options.mapper.fix_existing_frames=True;options.mapper.filter_max_reproj_error=8;options.mapper.max_focal_length_ratio=100
    options.triangulation.max_focal_length_ratio=100;options.triangulation.ignore_two_view_tracks=False
    options.triangulation.complete_max_reproj_error=8;options.triangulation.merge_max_reproj_error=8
    triangulated=output/'triangulated';triangulated.mkdir()
    original={i:image.cam_from_world().matrix().copy() for i,image in reconstruction.images.items()}
    reconstruction=p.triangulate_points(reconstruction,database,source/'workspace/images',triangulated,options=options)
    if any(np.max(np.abs(original[i]-im.cam_from_world().matrix()))>1e-8 for i,im in reconstruction.images.items()):raise ValueError('Triangulation unexpectedly altered fixed input poses')
    reconstruction.update_point_3d_errors();before=float(reconstruction.compute_mean_reprojection_error())
    if reconstruction.num_points3D()<20:raise ValueError('Too few target RGB tracks for pose refinement')
    anchors={i for i,im in reconstruction.images.items() if next(r for r in records if r['name']==im.name)['phase']=='pregrasp'}
    neighbors={i:set() for i in reconstruction.images};tracks={i:0 for i in reconstruction.images}
    for point in reconstruction.points3D.values():
        ids={element.image_id for element in point.track.elements}
        for i in ids:neighbors[i]|=ids;tracks[i]+=1
    connected=set(anchors)
    while True:
        expanded=connected|{j for i in connected for j in neighbors[i]}
        if expanded==connected:break
        connected=expanded
    config=p.BundleAdjustmentConfig()
    fixed=set()
    local_anchors=set()
    if component_anchors:
        if not fixed_points:raise ValueError('Disconnected-component refinement requires fixed metric points')
        remaining=set(reconstruction.images)-connected
        while remaining:
            component={min(remaining)}
            while True:
                expanded=component|{j for i in component for j in neighbors[i] if j in remaining}
                if expanded==component:break
                component=expanded
            local_anchors.add(max(component,key=lambda i:tracks[i]));remaining-=component
    for i,im in reconstruction.images.items():
        config.add_image(i);config.set_constant_cam_intrinsics(im.camera_id)
        if i in anchors or (i not in connected and not component_anchors) or i in local_anchors or tracks[i]<12:
            config.set_constant_rig_from_world_pose(im.frame_id);fixed.add(i)
    ba=p.BundleAdjustmentOptions();ba.refine_focal_length=False;ba.refine_principal_point=False;ba.refine_extra_params=False;ba.refine_sensor_from_rig=False
    ba.refine_points3D=not fixed_points
    ba.ceres.loss_function_type=p.LossFunctionType.CAUCHY;ba.ceres.loss_function_scale=2.;ba.ceres.solver_options.num_threads=4
    ba.print_summary=False;p.create_default_bundle_adjuster(ba,config,reconstruction).solve()
    reconstruction.update_point_3d_errors();after=float(reconstruction.compute_mean_reprojection_error())
    changes=[]
    for i,im in reconstruction.images.items():
        old=np.eye(4);old[:3]=original[i];new=np.eye(4);new[:3]=im.cam_from_world().matrix()
        old,new=np.linalg.inv(old),np.linalg.inv(new)
        changes.append({'image_id':i,'name':im.name,'fixed':i in fixed,'target_tracks':tracks[i],
            'translation_change_m':float(np.linalg.norm(new[:3,3]-old[:3,3])),
            'rotation_change_deg':float(np.degrees(Rotation.from_matrix(new[:3,:3]@old[:3,:3].T).magnitude())),
            'T_object_camera':new.tolist()})
    accepted=bool(after<before and all(r['translation_change_m']<.02 and r['rotation_change_deg']<15 for r in changes))
    report={'method':'masked_RGB_SIFT_tracks_bundle_adjustment','GT_read':False,'sensor_depth_used':False,'fixed_triangulated_points':fixed_points,
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'input_records':[{'name':r['name'],'step':r['step'],'camera':r['camera'],'rgb_sha256':r['rgb_sha256']} for r in records],
        'metric_gauge':'All clean/pregrasp camera-relative poses fixed; camera intrinsics fixed. Optional disconnected groups retain fixed triangulated metric points and one highest-track pose per component.',
        'disconnected_component_anchors':sorted(local_anchors),'component_refinement_enabled':component_anchors,
        'points3D':reconstruction.num_points3D(),'before_mean_reprojection_px':before,'after_mean_reprojection_px':after,
        'accepted':accepted,'changes':changes,'limits':'Development registration diagnostic; reprojection fit is not GT pose accuracy.'}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    if accepted:
        refined=output/'refined';refined.mkdir();reconstruction.write(refined)
    return report



def refine_static_map(source,observations,output):
    import time
    import os
    from sensing.rgb_pose_guard import fit_static_landmark_pose
    refs,extract,matches,raw,records,protocol,data,start=initialize_static_map(source,observations,output)
    output=Path(output)
    incremental=os.getenv('RGB_MVS_INCREMENTAL_CHAIN','0')=='1'
    proposals={};chain_audits=[]
    if incremental:
        from sensing.rgb_correspondence import RGBLandmarkChain
        from sensing.vision_geometry import transform
        chain=RGBLandmarkChain(refs,extract,matches,optimize_every=int(os.getenv('RGB_CHAIN_BA_EVERY','0')),
            bridge_keyframes=int(os.getenv('RGB_CHAIN_BRIDGE_KEYFRAMES','0')))
        # Freeze the last packet for each camera/timestamp. Earlier duplicates
        # may precede an explicit RGB mask review at the same robot pose.
        stream={(r['step'],r['camera']):r for r in raw if r['phase']=='held' and r['camera']=='wrist_right'}
        stream.update({(r['step'],r['camera']):r['source_record'] for r in records if r['phase']=='held' and r['camera']=='wrist_right'})
        for key in sorted(stream):
            r=stream[key]
            if r['step']>max(v['step'] for v in records):break
            prior=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
            candidate,audit=chain.track(r,prior)
            proposals[key]=(candidate,audit,hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest(),r['mask_npy'])
            chain_audits.append({'step':r['step'],'camera':r['camera'],**audit})
    changes=[];audits=[]
    for r in records:
        old=np.array(r['T_object_camera']);change={'name':r['name'],'fixed':True,'T_object_camera':old.tolist(),
            'translation_change_m':0.,'rotation_change_deg':0.}
        if r['phase']=='pregrasp':changes.append(change);continue
        proposal=proposals.get((r['step'],r['camera']))
        if proposal is not None:
            new,audit,rgb_hash,mask_path=proposal
            if rgb_hash!=r['rgb_sha256'] or not np.array_equal(np.load(mask_path),np.load(r['source_record']['mask_npy'])):
                raise ValueError('Incremental proposal and selected image/mask differ')
            audit=dict(audit,name=r['name']);audits.append(audit)
            if new is not None:change.update(T_object_camera=new.tolist(),fixed=False,
                translation_change_m=audit['translation_change_m'],rotation_change_deg=audit['rotation_change_deg'])
            changes.append(change);continue
        xy,desc=extract(r['source_record']);links={}
        for a in refs:
            for i,j in matches(a['desc'],desc):
                if int(i) in a['landmarks']:links.setdefault(int(j),[]).append(a['landmarks'][int(i)])
        valid={k:np.median(v,axis=0) for k,v in links.items()
            if np.max(np.linalg.norm(v-np.median(v,axis=0),axis=1))<=.002}
        pixels=np.array([xy[k] for k in valid]).reshape(-1,2);points=np.array(list(valid.values())).reshape(-1,3)
        new,audit=fit_static_landmark_pose(points,pixels,r['source_record']['intrinsics'],old)
        audit['name']=r['name'];audits.append(audit)
        if new is not None:change.update(T_object_camera=new.tolist(),fixed=False,
            translation_change_m=audit['translation_change_m'],rotation_change_deg=audit['rotation_change_deg'])
        changes.append(change)
    report={'method':'Static RGB map with causal incremental SIFT/LK chain' if incremental else 'Static pregrasp multi-partner RGB triangulation with withheld-landmark PnP',
        'incremental_chain':incremental,'chain_audits':chain_audits,
        'GT_read':False,'sensor_depth_used':False,'API_calls':0,'accepted':any(a['accepted'] for a in audits),
        'partial_registration':True,'unregistered_held_views':[a['name'] for a in audits if not a['accepted']],
        'seconds':time.monotonic()-start,'static_views':len(refs),'static_landmarks_by_view':[len(r['landmarks']) for r in refs],
        'static_view_keys':[[r['record']['step'],r['record']['camera']] for r in refs],
        'static_input_hashes':[{'step':r['record']['step'],'camera':r['record']['camera'],
            'RGB_sha256':hashlib.sha256(Path(r['record']['rgb']).read_bytes()).hexdigest(),
            'mask_sha256':hashlib.sha256(Path(r['record']['mask_npy']).read_bytes()).hexdigest()} for r in refs],
        'changes':changes,'audits':audits,'source_observations_sha256':hashlib.sha256(data).hexdigest(),
        'anchored_map_optimizations':chain.optimizations if incremental else [],
        'chain_settings':{'optimize_every':chain.optimize_every,'bridge_keyframes':chain.bridge_limit,'recent_views':chain.recent_views} if incremental else None,
        'input_records':[{'name':r['name'],'step':r['step'],'camera':r['camera'],'rgb_sha256':r['rgb_sha256']} for r in records],
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'guard_sha256':hashlib.sha256((ROOT/'src/sensing/rgb_pose_guard.py').read_bytes()).hexdigest(),
        'limits':'Partial offline relocalization. Unregistered views retain uncertain poses. Independent landmark reprojection is not absolute accuracy; no robot rerun or live hand-prior update.'}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    from zipfile import ZipFile,ZIP_DEFLATED
    with ZipFile(output/'source_snapshot.zip','w',ZIP_DEFLATED) as archive:
        for name in ('scripts/refine_rgb_poses.py','src/sensing/rgb_correspondence.py','src/sensing/rgb_pose_guard.py','src/sensing/vision_geometry.py','scripts/_bootstrap.py','src/project_paths.py'):
            archive.write(ROOT/name,name)
    return report


def refine_chain(source,observations,frames,output,mask_report=None):
    """Freeze a causal registration proposal from an explicit RGB stream.

    Separate source/stream hashes expose known-instance replay experiments.
    No existing observation poses or reconstruction artifacts are overwritten.
    """
    import time
    from sensing.rgb_correspondence import RGBLandmarkChain
    from sensing.vision_geometry import transform
    output=Path(output)
    refs,extract,matches,_,_,_,_,start=initialize_static_map(source,observations,output)
    raw=Path(frames).read_bytes();records=[json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    masks={}
    if mask_report is not None:
        for r in json.loads(Path(mask_report).read_text())['rows']:
            masks[(r['source_record']['camera'],r['step'])]=r['mask_npy']
    chain=RGBLandmarkChain(refs,extract,matches,optimize_every=int(os.getenv('RGB_CHAIN_BA_EVERY','0')),
        bridge_keyframes=int(os.getenv('RGB_CHAIN_BRIDGE_KEYFRAMES','0')));rows=[]
    for r in sorted(records,key=lambda r:(r['step'],r['camera'])):
        if r['phase']!='held' or r['camera']!='wrist_right':continue
        r=dict(r)
        if mask_report is not None:
            if (r['camera'],r['step']) not in masks:raise ValueError('Temporal mask missing for selected RGB')
            r['mask_npy']=masks[(r['camera'],r['step'])]
        prior=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
        candidate,audit=chain.track(r,prior)
        rows.append({'step':r['step'],'camera':r['camera'],'accepted':candidate is not None,'audit':audit,
            'T_object_camera':candidate.tolist() if candidate is not None else None,'prior':prior.tolist(),
            'source_record':r,'rgb_sha256':hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest(),
            'mask_sha256':hashlib.sha256(Path(r['mask_npy']).read_bytes()).hexdigest()})
    report={'method':'Causal SIFT plus forward/backward LK and bounded incremental metric RGB map',
        'API_calls':0,'GT_read':False,'sensor_depth_used':False,'static_source':str(source),
        'source_observations_sha256':hashlib.sha256((Path(observations)/'observations.jsonl').read_bytes()).hexdigest(),
        'stream_observations_sha256':hashlib.sha256(raw).hexdigest(),
        'mask_report_sha256':hashlib.sha256(Path(mask_report).read_bytes()).hexdigest() if mask_report else None,
        'frames':len(rows),'accepted':sum(r['accepted'] for r in rows),'seconds':time.monotonic()-start,'rows':rows,
        'anchored_map_optimizations':chain.optimizations,
        'chain_settings':{'optimize_every':chain.optimize_every,'bridge_keyframes':chain.bridge_limit,'recent_views':chain.recent_views},
        'limits':'Per-frame proposals only; rejection never substitutes a prior as verified pose. Derived landmarks are correlated; no autonomous system success or live hand-prior update implied.'}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    from zipfile import ZipFile,ZIP_DEFLATED
    with ZipFile(output/'source_snapshot.zip','w',ZIP_DEFLATED) as archive:
        for name in ('scripts/refine_rgb_poses.py','src/sensing/rgb_correspondence.py','src/sensing/rgb_pose_guard.py','src/sensing/vision_geometry.py','scripts/_bootstrap.py','src/project_paths.py'):
            archive.write(ROOT/name,name)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--gpu',default='3')
    parser.add_argument('--fixed-points',action='store_true');parser.add_argument('--database-cache',type=Path)
    parser.add_argument('--component-anchors',action='store_true',help='Refine disconnected target-view groups with fixed metric points and a local fixed camera')
    parser.add_argument('--static-map',type=Path,help='Use this frozen, visually stabilized RGB observation directory as a static landmark map; CPU, no API')
    parser.add_argument('--chain-observations',type=Path,help='Causally register this RGB JSONL stream against --static-map without changing input records')
    parser.add_argument('--chain-masks',type=Path,help='Optional causal video mask report for the same stream')
    a=parser.parse_args()
    if a.chain_observations:
        if not a.static_map:parser.error('--chain-observations requires --static-map')
        refine_chain(a.source,a.static_map,a.chain_observations,a.output,a.chain_masks)
        raise SystemExit(0)
    r=refine_static_map(a.source,a.static_map,a.output) if a.static_map else refine(a.source,a.output,a.gpu,a.fixed_points,a.database_cache,a.component_anchors)
    print(json.dumps({k:v for k,v in r.items() if k!='changes'}),flush=True)
