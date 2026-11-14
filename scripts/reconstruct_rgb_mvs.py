"""Calibrated COLMAP RGB MVS baseline; all geometry is inferred from images."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh
from sensing.vision_geometry import transform,pose_fields
from sensing.rgb_pose_guard import apply_pose_refinement


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--phase',choices=['pregrasp','all'],default='pregrasp');parser.add_argument('--gpu',default='3');parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--max-views',type=int,default=24)
    pose_options=parser.add_mutually_exclusive_group()
    pose_options.add_argument('--refined-pose-report',type=Path)
    pose_options.add_argument('--static-map-poses',action='store_true',help='Attempt held-out-validated static RGB landmark relocalization before dense fusion')
    parser.add_argument('--prepare-only',action='store_true',help='Write calibrated RGB inputs without running dense fusion or producing a model')
    parser.add_argument('--view-selection',choices=['diversity','overlap_groups','capture_groups'],default='diversity')
    args=parser.parse_args();source=args.source.resolve()
    if json.loads((source/'status.json').read_text())['state']!='completed':raise ValueError('Freeze source first')
    sys.path.insert(0,os.getenv('PYCOLMAP_ROOT',str(WORKSPACE/'omnisugar/software/pycolmap-cuda12')))
    import pycolmap
    if not pycolmap.has_cuda:raise RuntimeError('COLMAP dense stereo requires CUDA')
    output=(args.output_dir or source/'evaluation'/('rgb_mvs_'+args.phase)).resolve();output.mkdir(parents=True,exist_ok=False)
    workspace=output/'workspace';images=workspace/'images';sparse=workspace/'sparse';stereo=workspace/'stereo'
    for directory in [images,sparse,stereo/'depth_maps',stereo/'normal_maps',stereo/'consistency_graphs']:directory.mkdir(parents=True)
    raw=[json.loads(l) for l in (source/'observations.jsonl').read_text().splitlines() if l.strip()]
    geometry=json.loads((source/'vision/initial_geometry.json').read_text());bounds=np.array(geometry['bounds_world_m']);origin=bounds.mean(0)
    declaration=json.loads((source/'snapshot.json').read_text()) if (source/'snapshot.json').exists() else {}
    clean_keys={tuple(k) for k in declaration['clean_reference_keys']} if 'clean_reference_keys' in declaration else None
    from itertools import product
    corners=np.array(list(product(*zip(bounds[0]-origin-.008,bounds[1]-origin+.008))))
    records=[];camera_lines=[];image_lines=[];candidates=[]
    for rec in raw:
        if not rec.get('tracking_valid') or args.phase=='pregrasp' and rec.get('phase')!='pregrasp':continue
        if args.phase=='pregrasp' and clean_keys is not None and (rec['step'],rec['camera']) not in clean_keys:continue
        if rec.get('depth_npy'):raise ValueError('MVS baseline refuses sensor depth')
        if rec.get('object_pose_source') not in ('visual_tracking','visually_validated_hand_prior','calibrated_multiview_initialization','visual_static_reference_consensus'):raise ValueError('Untrusted object pose provenance')
        if any(s in rec.get('mask_source','') for s in ['renderer','semantic']):raise ValueError('Untrusted mask provenance')
        mask=np.load(rec['mask_npy']).astype(bool);h,w=mask.shape
        if mask.sum()<50 or mask.mean()>.65 or any((mask[0].any(),mask[-1].any(),mask[:,0].any(),mask[:,-1].any())):continue
        t=np.linalg.inv(transform(rec['object_pos_xyz'],rec['object_quat_wxyz']))@transform(rec['camera_pos_xyz'],rec['camera_quat_wxyz'])
        if any(np.linalg.norm(t[:3,3]-old[2][:3,3])<.003 and Rotation.from_matrix(t[:3,:3].T@old[2][:3,:3]).magnitude()<np.radians(2) for old in candidates):continue
        candidates.append((rec,mask,t))
    if len(candidates)>args.max_views:
        if args.max_views<3:raise ValueError('MVS needs at least three views')
        # Preserve clean anchors, then spread samples over actually acquired
        # object-relative camera directions. No source mesh or GT is consulted.
        selected=[i for i,(r,_,_) in enumerate(candidates) if r['phase']=='pregrasp' and
            (clean_keys is None or (r['step'],r['camera']) in clean_keys)][:args.max_views]
        if not selected:selected=[0]
        if args.view_selection in ('overlap_groups','capture_groups'):
            from geometry.rgb_view_selection import select_overlap_groups
            priority=[]
            if args.view_selection=='capture_groups':
                priority=sorted([i for i,(r,_,_) in enumerate(candidates) if r.get('recovered_from_published_observation')
                    and r.get('phase')=='held' and r['camera']=='wrist_right'],
                    key=lambda i:candidates[i][0]['step'],reverse=True)[:3]
            selected=select_overlap_groups(candidates,selected,args.max_views,priority_indices=priority)
        else:
            features=np.array([np.r_[t[:3,3]/np.linalg.norm(t[:3,3]),.25*np.log(np.linalg.norm(t[:3,3]))] for _,_,t in candidates])
            while len(selected)<args.max_views:
                distances=np.linalg.norm(features[:,None]-features[selected][None],axis=2).min(axis=1);distances[selected]=-1
                selected.append(int(distances.argmax()))
        candidates=[candidates[i] for i in sorted(selected)]
    refined=None;refined_path=args.refined_pose_report
    if args.refined_pose_report:
        refined=json.loads(args.refined_pose_report.read_text())
        if not refined.get('accepted') or refined.get('GT_read') is not False or refined.get('sensor_depth_used') is not False:
            raise ValueError('Pose refinement failed or has untrusted provenance')
    for rec,mask,t in candidates:
        h,w=mask.shape
        y,x=np.where(mask);x0=max(0,int(x.min())-24);y0=max(0,int(y.min())-24);x1=min(w,int(x.max())+25);y1=min(h,int(y.max())+25)
        image=Image.open(rec['rgb']).convert('RGB').crop((x0,y0,x1,y1));crop_mask=mask[y0:y1,x0:x1]
        idx=len(records)+1;name=f'view_{idx:03d}.png';image.save(images/name);np.save(output/f'mask_{idx:03d}.npy',crop_mask)
        if refined:
            identity={'name':name,'step':rec['step'],'camera':rec['camera'],'rgb_sha256':hashlib.sha256(Path(rec['rgb']).read_bytes()).hexdigest()}
            if identity!=next((r for r in refined['input_records'] if r['name']==name),None):raise ValueError('Refined pose does not belong to these selected RGB images')
            change=next(r for r in refined['changes'] if r['name']==name)
            rec,t=apply_pose_refinement(rec,t,change,refined,args.refined_pose_report.resolve())
        fx,fy,cx,cy=rec['intrinsics'];intrinsics=[fx,fy,cx-x0,cy-y0];cam_from_obj=np.linalg.inv(t)
        quat=Rotation.from_matrix(cam_from_obj[:3,:3]).as_quat()[[3,0,1,2]]
        colmap_intrinsics=[fx,fy,cx-x0+.5,cy-y0+.5]
        camera_lines.append(f'{idx} PINHOLE {image.width} {image.height} '+' '.join(map(str,colmap_intrinsics)))
        image_lines.append(f'{idx} '+' '.join(map(str,[*quat,*cam_from_obj[:3,3]]))+f' {idx} {name}\n')
        pc=(corners-t[:3,3])@t[:3,:3]
        records.append({'name':name,'camera':rec['camera'],'step':rec['step'],'phase':rec['phase'],
            'T_object_camera':t.tolist(),'intrinsics':intrinsics,'colmap_intrinsics':colmap_intrinsics,'crop_xyxy':[x0,y0,x1,y1],
            'rgb_sha256':hashlib.sha256(Path(rec['rgb']).read_bytes()).hexdigest(),'mask_path':str(output/f'mask_{idx:03d}.npy'),
            'depth_range':[max(.02,float(pc[:,2].min())),float(pc[:,2].max())],'source_record':rec})
    if len(records)<3:raise ValueError('Need at least three distinct calibrated visible views')
    static_repair=None
    if args.static_map_poses:
        # This stage needs selected images/calibration, not a dense model.
        # Register before stereo so incompatible poses do not first become
        # a fused cloud and then an apparently well-supported wrong surface.
        provisional={'records':records,'sensor_depth_used':False,'GT_used_for_generation':False,
            'source_observations_sha256':hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest()}
        (output/'protocol.json').write_text(json.dumps(provisional,indent=2))
        from refine_rgb_poses import refine_static_map
        refined=refine_static_map(output,source,output/'pose_repair')
        refined_path=output/'pose_repair/report.json'
        static_repair={'report':str(refined_path),'accepted':refined['accepted'],
            'corrected_views':[r['name'] for r in refined['changes'] if not r['fixed']],
            'unregistered_held_views':refined['unregistered_held_views'],
            'scope':'Partial RGB relocalization; unregistered poses remain uncertain. No live hand-prior update.'}
        image_lines=[]
        for idx,(record,change) in enumerate(zip(records,refined['changes']),1):
            if record['name']!=change['name']:raise ValueError('Static pose repair changed image ordering')
            record['source_record'],t=apply_pose_refinement(record['source_record'],record['T_object_camera'],change,refined,refined_path)
            record['T_object_camera']=t.tolist()
            cam_from_obj=np.linalg.inv(t);quat=Rotation.from_matrix(cam_from_obj[:3,:3]).as_quat()[[3,0,1,2]]
            image_lines.append(f'{idx} '+' '.join(map(str,[*quat,*cam_from_obj[:3,3]]))+f' {idx} {record["name"]}\n')
            pc=(corners-t[:3,3])@t[:3,:3];record['depth_range']=[max(.02,float(pc[:,2].min())),float(pc[:,2].max())]
    directions=np.array([np.array(r['T_object_camera'])[:3,3] for r in records]);directions/=np.linalg.norm(directions,axis=1)[:,None]
    for i,rec in enumerate(records):
        angles=np.degrees(np.arccos(np.clip(directions@directions[i],-1,1)))
        # Opposite sides of an opaque object do not supply stereo evidence for
        # one another. Repetitive fur especially makes all-to-all false matches.
        rec['matching_sources']=[r['name'] for j,r in enumerate(records) if j!=i and angles[j]<=80]
        rec['source_selection']='Object-relative camera angle <=80 degrees; no GT or sensor depth'
        if len(rec['matching_sources'])<2:
            rec['matching_sources']=[records[j]['name'] for j in np.argsort(angles) if j!=i][:2]
            rec['weak_overlap']=True
    (sparse/'cameras.txt').write_text('\n'.join(camera_lines)+'\n');(sparse/'images.txt').write_text('\n'.join(image_lines)+'\n');(sparse/'points3D.txt').write_text('')
    reconstruction=pycolmap.Reconstruction(str(sparse));reconstruction.write(str(sparse))
    protocol={'method':'COLMAP calibrated RGB PatchMatch MVS','pycolmap_version':pycolmap.__version__,'records':records,
        'pose_refinement':str(refined_path.resolve()) if refined and refined['accepted'] else False,
        'static_pose_repair':static_repair,'sensor_depth_used':False,'GT_used_for_generation':False,'api_calls':0,'pixel_convention':'opencv_to_colmap_plus_half',
        'depth_interpretation':'Estimated by RGB multi-view correspondence, not simulator/sensor depth',
        'max_views':args.max_views,'view_selection':args.view_selection,'source_observations_sha256':hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest(),
        'source_camera_selection':'Visible unclipped predicted masks; baseline >=3 mm or rotation >=2 degrees; clean anchors plus '+args.view_selection}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    if args.prepare_only:
        print(json.dumps({'output':str(output),'scope':'calibrated_input_preparation_only','model_produced':False,
            'static_pose_repair':static_repair}),flush=True);return
    for geometric in [False,True]:
        for rec in records:
            sources=rec['matching_sources']
            config=output/'patch-match.cfg';config.write_text(rec['name']+'\n'+', '.join(sources)+'\n')
            opts=pycolmap.PatchMatchOptions();opts.gpu_index=args.gpu;opts.num_threads=4;opts.cache_size=2
            opts.depth_min,opts.depth_max=rec['depth_range'];opts.geom_consistency=geometric
            opts.filter_min_ncc=.3;opts.filter_min_num_consistent=2
            print('MVS',rec['name'],'geometric',geometric,'depth range',rec['depth_range'],flush=True)
            pycolmap.patch_match_stereo(str(workspace),options=opts,config_path=str(config))
    (stereo/'fusion.cfg').write_text('\n'.join(r['name'] for r in records)+'\n')
    # Known-pose models contain no sparse point tracks, hence no sparse overlap
    # graph. COLMAP documents min_num_pixels=1 for this case. Geometric depth
    # filtering still requires two source-view agreements before fusion.
    opts=pycolmap.StereoFusionOptions();opts.min_num_pixels=1;opts.num_threads=4
    pycolmap.stereo_fusion(str(output/'fused.ply'),str(workspace),input_type='geometric',options=opts,output_type='ply')
    cloud=trimesh.load(output/'fused.ply',process=False)
    # Target selection uses the predicted masks and RGB-derived metric box.
    if not hasattr(cloud,'vertices') or not len(cloud.vertices):raise ValueError('MVS fusion produced no points; inspect depth/filter diagnostics')
    xyz=np.asarray(cloud.vertices);support=np.zeros(len(xyz),int)
    for rec in records:
        t=np.array(rec['T_object_camera']);pc=(xyz-t[:3,3])@t[:3,:3];fx,fy,cx,cy=rec['intrinsics'];uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-6)*[fx,fy]+[cx,cy]
        xy=np.rint(uv).astype(int);mask=np.load(rec['mask_path']);h,w=mask.shape;valid=(pc[:,2]>.01)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        ids=np.flatnonzero(valid);support[ids]+=mask[xy[ids,1],xy[ids,0]]
    keep=(support>=2)&np.all(xyz>bounds[0]-origin-.008,axis=1)&np.all(xyz<bounds[1]-origin+.008,axis=1)
    from geometry.rgb_mvs_constraints import read_colmap_map
    depth_support=[]
    for rec in records:
        mask=np.load(rec['mask_path']).astype(bool)
        depth=read_colmap_map(stereo/'depth_maps'/(rec['name']+'.geometric.bin'))
        lo,hi=rec['depth_range'];valid=mask&np.isfinite(depth)&(depth>=lo)&(depth<=hi)
        position=np.array(rec['T_object_camera'])[:3,3]
        depth_support.append({'step':rec['step'],'camera':rec['camera'],'phase':rec['phase'],
            'back_facing_cosine':float(-position[2]/np.linalg.norm(position)),
            'valid_stereo_pixels':int(valid.sum()),'mask_pixels':int(mask.sum()),
            'stereo_supported_mask_fraction':float(valid.sum()/max(1,mask.sum()))})
    protocol.update(fused_points=len(xyz),target_supported_points=int(keep.sum()),per_view_stereo_support=depth_support)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2));np.savez_compressed(output/'target_points.npz',xyz=xyz[keep],support=support[keep])
    # Keep the native PLY normals for a later, separately validated meshing step.
    print(json.dumps({'output':str(output),'fused_points':len(xyz),'target_points':int(keep.sum())}),flush=True)


if __name__=='__main__':main()
