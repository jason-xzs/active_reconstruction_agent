"""API-select a visible part, segment it, then fit a local RGB-constrained shape."""
from _bootstrap import ROOT
import argparse,copy,hashlib,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image
import trimesh
from sensing.visual_perception import ImagePerception
from sensing.mask_review_coordinates import restore_full_image_grounding
from geometry.rgb_visual_hull import reconstruct
from geometry.rgb_part_fit import fit_ellipsoid
from sensing.vision_geometry import transform


def segment_parts(engine,selected,grounding,out,crops,max_repairs=2):
    """Bounded same-RGB recovery; an invalid view never erases valid part masks."""
    masks=[];accepted=[];rejected=[];repairs=[]
    for i,r in enumerate(selected):
        name=f'view_{i}';prompt=grounding[name];rgb=np.asarray(Image.open(r['rgb']).convert('RGB'))
        record=dict(r,camera=name)
        if not prompt['visible'] or prompt['occluded_by_robot']:
            rejected.append({'step':r['step'],'camera':r['camera'],'reason':'part_invisible_or_robot_occluded'});continue
        mask,score=engine.segment(record,rgb,None,prompt)
        if mask.sum()<20 and len(repairs)<max_repairs:
            revised=engine.ground([record],review_masks=[mask],crop_boxes={name:prompt},rejected_prompts={name:prompt})
            prompt=revised[name]
            if prompt['visible'] and not prompt['occluded_by_robot']:
                mask,score=engine.segment(record,rgb,None,prompt)
            else:mask=np.zeros(rgb.shape[:2],bool);score=0.
            repairs.append({'step':r['step'],'camera':r['camera'],'pixels_after':int(mask.sum()),
                'same_RGB':True,'GT_read':False,'occluded_by_robot':prompt['occluded_by_robot']})
        if mask.sum()<20:
            rejected.append({'step':r['step'],'camera':r['camera'],'reason':'invalid_part_segmentation_after_bounded_recovery'});continue
        path=out/'vision/masks'/f'{name}.npy';np.save(path,mask);masks.append(mask)
        r.update(mask_npy=str(path),mask_source='SAM2.1_RGB_API_selected_part',segmentation_score=score)
        accepted.append(r)
        overlay=rgb.copy();overlay[~mask]=(overlay[~mask]*.12).astype(np.uint8)
        Image.fromarray(overlay).crop((crops[name][0],crops[name][1],crops[name][0]+crops[name][2],crops[name][1]+crops[name][3])).save(out/f'part_mask_{i}.png')
    (out/'part_view_selection.json').write_text(json.dumps({'accepted_keys':[(r['step'],r['camera']) for r in accepted],
        'rejected':rejected,'same_frame_prompt_repairs':repairs,'repair_API_budget':max_repairs,
        'held_reference_policy':'Only stereo-supported poses and RGB-grounded unobstructed semantic part masks','GT_used':False},indent=2))
    return accepted,masks


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--depth-surface',action='store_true',help='Fuse registered measured RGB-D surfaces without API or target CAD');p.add_argument('--voxel-m',type=float,default=.001)
    p.add_argument('--depth-complete',action='store_true',help='Propose screened Poisson completion of a frozen measured mesh; check recorded depth/free space, no API')
    p.add_argument('--export-blender',action='store_true',help='Export the measured surface as an editable Blender asset with observed RGB; only with --depth-surface, no API')
    p.add_argument('--depth-fit',type=Path,help='Fit the current Blender surface to registered RGB-D; independent camera or separated acquired-view holdout')
    p.add_argument('--depth-cut',type=Path,help='Propose topology subtraction from measured free space; independent acquired-view validation, no API')
    p.add_argument('--target',help='Semantic part request for RGB fitting; exact existing Blender object name with --depth-fit');p.add_argument('--include-held',action='store_true')
    p.add_argument('--component-proxies',type=Path,help='Offline named-group XYZ/scale fit from generated ellipsoid proxies and clean inputs/cameras.json; no API')
    p.add_argument('--surface-evidence',action='store_true',help='Extract static three-view surface tracks from prepared RGB and masks; no API/GT')
    p.add_argument('--mesh-edges',action='store_true',help='Fit actual named mesh crease edges to calibrated RGB and render the candidate; no API/GT')
    p.add_argument('--visible-part-mask',action='store_true',help='Fit full visible part masks including occlusion by frozen neighbors; requires --mesh-edges --target --segment-active-part')
    p.add_argument('--axial-rotation',action='store_true',help='Also fit up to 30 degrees around an existing symmetric part axis; mesh-edges only')
    p.add_argument('--segment-active-part',action='store_true',help='Use local SAM masks seeded from the visible current part to exclude surrounding RGB edges; no API')
    p.add_argument('--part-prompts',type=Path,help='Optional explicit RGB-only SAM prompts by view ID; records manual provenance, no API')
    p.add_argument('--ground-active-part',help='Explicit paid RGB grounding of this part description, independent of the generated shape; requires --segment-active-part')
    p.add_argument('--program-parameter',type=Path,help='Bounded named primitive-argument JSON; actual Blender CSG fitting to RGB, no API')
    p.add_argument('--holdout-views',type=int,nargs='*',default=[6,7])
    p.add_argument('--matcher',choices=['sift','lightglue'],default='lightglue')
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    if a.axial_rotation and not a.mesh_edges:p.error('--axial-rotation requires --mesh-edges')
    if a.segment_active_part and not (a.mesh_edges and a.target):p.error('--segment-active-part requires --mesh-edges and --target')
    if a.part_prompts and not a.segment_active_part:p.error('--part-prompts requires --segment-active-part')
    if a.ground_active_part and (not a.segment_active_part or a.part_prompts):p.error('--ground-active-part requires --segment-active-part and cannot use manual prompts')
    if a.visible_part_mask and not (a.mesh_edges and a.target and a.segment_active_part):p.error('--visible-part-mask requires --mesh-edges, --target and --segment-active-part')
    if a.visible_part_mask and a.axial_rotation:p.error('Visible-mask fitting currently preserves part orientation')
    if a.export_blender and not (a.depth_surface or a.depth_complete):p.error('--export-blender requires --depth-surface or --depth-complete')
    if sum(bool(x) for x in (a.depth_surface,a.depth_complete,a.depth_fit,a.depth_cut,a.surface_evidence,a.mesh_edges,a.component_proxies,a.program_parameter))>1:p.error('Choose one fitting mode')
    if a.depth_complete:
        from geometry.measurement_geometry import complete_measured_surface
        history=json.loads((source/'online_history.json').read_text()) if (source/'online_history.json').exists() else None
        last=source/history[-1]['model_dir'] if history else source
        records=json.loads((last/'inputs/cameras.json').read_text())['color_observations']
        mesh=trimesh.load(source/'mesh.ply',force='mesh',process=True)
        candidate,report=complete_measured_surface(mesh,records,out)
        if a.export_blender and report['candidate_accepted']:export_measured_asset(source,out,records=records,completion=report)
        print(json.dumps(report,indent=2));return
    if a.depth_cut:
        print(json.dumps(cut_measured_scene(source,out,a.depth_cut.resolve(),voxel=a.voxel_m),indent=2));return
    if a.depth_fit:
        report=fit_measured_scene(source,out,a.depth_fit.resolve(),target=a.target)
        print(json.dumps(report,indent=2));return
    if a.depth_surface:
        from geometry.measurement_geometry import fuse_measured_depth
        from reconstruction import load_observations
        out.mkdir(parents=True,exist_ok=False)
        mesh,points,colors,report=fuse_measured_depth(load_observations(source/'observations.jsonl'),a.voxel_m)
        mesh.export(out/'mesh.ply');mesh.export(out/'mesh.glb');np.savez_compressed(out/'measurement_points.npz',xyz=points,rgb=colors)
        report['source']=str(source);report['API_calls']=0
        (out/'measurement_evidence.json').write_text(json.dumps(report,indent=2))
        if a.export_blender:export_measured_asset(source,out)
        print(json.dumps(report,indent=2));return
    if a.program_parameter:
        from geometry.rgb_aperture_fit import fit_program_parameter
        report=fit_program_parameter(source,out,json.loads(a.program_parameter.read_text()),a.holdout_views)
        print(json.dumps(report,indent=2));return
    if a.mesh_edges:
        import subprocess,os
        from geometry.rgb_silhouette_fit import fit_mesh_edges,fitting_calibration
        from policy.viga_adapter import BLENDER,validate_scene_code
        from project_paths import WORKSPACE
        if json.loads((source/'metadata.json').read_text()).get('episode_status')!='completed':raise ValueError('Freeze generation before numerical fitting')
        cal=fitting_calibration(source);views=cal['views'];parts={}
        needs_evaluated=False
        with np.load(source/'editable_geometry.npz',allow_pickle=False) as data:
            manifest=json.loads(str(data['manifest']))
            for name,key in [('scene.blend','scene_sha256'),('mesh.ply','export_sha256')]:
                if hashlib.sha256((source/name).read_bytes()).hexdigest()!=manifest[key]:raise ValueError('Stale editable geometry')
            for row in manifest['objects']:
                if row['partition_block_reason'] and not row['partition_block_reason'].startswith('Apply object transforms'):
                    needs_evaluated=True
                v=data[row['array_prefix']+'_vertices'];m=np.array(row['matrix_world'])
                parts[row['name']]={'vertices':v@m[:3,:3].T+m[:3,3],'faces':data[row['array_prefix']+'_faces']}
        images=[np.array(Image.open(source/'inputs'/v['image']).convert('RGB')) for v in views]
        out.mkdir(parents=True,exist_ok=False)
        env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
        env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
        if needs_evaluated:
            # Object transforms can be fit without destructive modifier edits.
            # Use the evaluated surface, never the un-bevelled control cage.
            expression="""import bpy,numpy as np,json
deps=bpy.context.evaluated_depsgraph_get();arrays={};rows=[]
for i,obj in enumerate(sorted([o for o in bpy.context.scene.objects if o.type=='MESH'],key=lambda o:o.name)):
 evaluated=obj.evaluated_get(deps);mesh=evaluated.to_mesh();mesh.calc_loop_triangles();key='object_'+str(i)
 matrix=np.array(obj.matrix_world);vertices=np.array([v.co[:] for v in mesh.vertices])
 arrays[key+'_vertices']=vertices@matrix[:3,:3].T+matrix[:3,3]
 arrays[key+'_faces']=np.array([f.vertices[:] for f in mesh.loop_triangles],dtype=np.int64)
 rows.append({'name':obj.name,'key':key});evaluated.to_mesh_clear()
arrays['manifest']=np.array(json.dumps(rows))
np.savez_compressed(DESTINATION,**arrays)
""".replace('DESTINATION',repr(str(out/'fit_geometry.npz')))
            with (out/'geometry_export.log').open('w') as log:
                subprocess.run([str(BLENDER),'--background',str(source/'scene.blend'),'--threads','4','--python-exit-code','2','--python-expr',expression],env=env,stdout=log,stderr=log,check=True,timeout=120)
            with np.load(out/'fit_geometry.npz',allow_pickle=False) as data:
                parts={r['name']:{'vertices':data[r['key']+'_vertices'],'faces':data[r['key']+'_faces']} for r in json.loads(str(data['manifest']))}
        part_masks=None
        if a.segment_active_part:
            supplied_prompts=json.loads(a.part_prompts.read_text()) if a.part_prompts else {}
            if a.part_prompts:shutil.copy2(a.part_prompts,out/'supplied_part_prompts.json')
            from geometry.model_ray_visibility import ModelRayVisibility
            full=trimesh.util.concatenate([trimesh.Trimesh(x['vertices'],x['faces'],process=False) for x in parts.values()])
            rays=ModelRayVisibility(full.vertices,full.faces)
            part=trimesh.Trimesh(**parts[a.target],process=False);points,_=trimesh.sample.sample_surface(part,1000,seed=29)
            perception=ImagePerception(out,'rgb',a.ground_active_part or a.target);part_masks=[];segmentation=[]
            if a.ground_active_part:
                grounding_records=[{'camera':str(v['id']),'step':0,'rgb':str(source/'inputs'/v['image'])} for v in views]
                supplied_prompts={'views':perception.ground(grounding_records),
                    'provenance':'Model localization on acquired RGB only, independent of the current generated part projection',
                    'manual_pixel_prompts':False}
                (out/'model_part_prompts.json').write_text(json.dumps(supplied_prompts,indent=2))
            for v,im in zip(views,images):
                supplied=supplied_prompts.get('views',{}).get(str(v['id']))
                if supplied is not None and (not supplied.get('visible') or supplied.get('occluded_by_robot',False)):
                    part_masks.append(np.zeros(im.shape[:2],bool));segmentation.append({'view':v['id'],'status':'RGB localization says not visible'});continue
                eye=np.asarray(v['camera_position_object']);pc=(points-eye)@np.asarray(v['camera_rotation_ros_to_object']);k=np.asarray(v['intrinsics'])
                uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:]
                visible=rays.visible(eye,points,tolerance_m=.0002)&(pc[:,2]>.005)
                visible&=(uv[:,0]>=0)&(uv[:,0]<v['width'])&(uv[:,1]>=0)&(uv[:,1]<v['height'])
                if visible.sum()<12 and supplied is None:
                    part_masks.append(np.zeros(im.shape[:2],bool));segmentation.append({'view':v['id'],'status':'occluded current part'});continue
                if supplied is not None:
                    grounding=supplied
                    box=np.array(grounding['box_xyxy_1000'])*np.array([v['width'],v['height']]*2)/1000
                    point=np.array(grounding['positive_points_1000'][0])*np.array([v['width'],v['height']])/1000
                else:
                    lo=uv[visible].min(0)-8;hi=uv[visible].max(0)+8;point=np.median(uv[visible],axis=0)
                    box=np.clip(np.r_[lo,hi],[0,0,0,0],[v['width']-1,v['height']-1]*2)
                    grounding={'visible':True,'box_xyxy_1000':(box/np.array([v['width'],v['height']]*2)*1000).tolist(),
                        'positive_points_1000':[(point/[v['width'],v['height']]*1000).tolist()]}
                mask,score=perception.segment({'camera':str(v['id']),'step':0},im,None,grounding=grounding)
                if score<.8:mask[:]=False
                part_masks.append(mask);Image.fromarray(mask.astype(np.uint8)*255).save(out/f"part_mask_{v['id']}.png")
                segmentation.append({'view':v['id'],'SAM_score':float(score),'pixels':int(mask.sum()),'box_xyxy':box.tolist(),'point_xy':point.tolist()})
            (out/'part_segmentation.json').write_text(json.dumps({'source':('Acquired RGB model localization, independent of generated geometry' if a.ground_active_part else 'Current generated part seeds local SAM on acquired RGB; no language API, no CAD target labels'),
                'grounding_API_calls':perception.calls,'manual_target_selection':True,'GT_read':False,
                'explicit_RGB_prompts':bool(a.part_prompts),'prompt_provenance':supplied_prompts.get('provenance'),
                'prompt_sha256':hashlib.sha256(a.part_prompts.read_bytes()).hexdigest() if a.part_prompts else None,'views':segmentation},indent=2))
        if a.visible_part_mask:
            from geometry.visible_part_fit import fit_visible_part
            try:report=fit_visible_part(parts,views,part_masks,a.target,holdout_ids=a.holdout_views)
            except ValueError as error:
                if str(error)!='Insufficient observed part masks in training/held-out cameras':raise
                report={'status':'needs_additional_part_observations','RGB_candidate_accepted':False,
                    'reason':str(error),'view_ids':[v['id'] for v in views],
                    'mask_support_pixels':[int(m.sum()) for m in part_masks],
                    'visible_edge_samples_before':None,'GT_read':False,'asset_modified':False}
        else:
            report=fit_mesh_edges(parts,views,images,holdout_ids=a.holdout_views,active_parts=[a.target] if a.target else None,axial_rotation=a.axial_rotation,part_masks=part_masks)
            train=np.array([v['id'] not in a.holdout_views for v in views]);before=np.array(report['baseline_edge_error_px']);after=np.array(report['candidate_edge_error_px'])
            report['RGB_candidate_accepted']=bool(after[train].mean()<.95*before[train].mean() and
                (train.all() or (after[~train].mean()<=before[~train].mean() and np.max(after[~train]-before[~train])<.1)))
            supported=(np.array(report['visible_edge_samples_before'])>=12)&(np.array(report['visible_edge_samples_after'])>=12)
            if a.target:
                report['RGB_candidate_accepted']&=bool((supported&train).sum()>=2 and
                    (not a.holdout_views or (supported&~train).sum()>=1))
                # Retain the initially supported evidence; hiding the fitted part
                # cannot count as a geometric improvement.
                before_support=np.array(report['visible_edge_samples_before'])
                after_support=np.array(report['visible_edge_samples_after'])
                if 'observed_edge_coverage_after' in report:
                    # Shrinking an oversized head legitimately reduces generated
                    # edge sample counts. Preserve fixed RGB evidence coverage,
                    # not the size/visibility of the incorrect initial geometry.
                    initial=np.asarray(report['observed_edge_coverage_before'])
                    final=np.asarray(report['observed_edge_coverage_after'])
                    report['RGB_candidate_accepted']&=bool(np.all(final[before_support>=12]>=initial[before_support>=12]-.02)
                        and np.all(after_support[before_support>=12]>=12))
                    if part_masks is not None:
                        # A slight improvement from an almost unexplained outline
                        # is not a validated local part. Require a majority of the
                        # observed boundary within the same declared 2 px radius.
                        report['part_outline_minimum_coverage']=.5
                        report['part_outline_supported']=bool(np.all(final[supported]>=.5))
                        report['RGB_candidate_accepted']&=report['part_outline_supported']
                else:
                    report['RGB_candidate_accepted']&=bool(np.all(after_support[before_support>=12]>=.8*before_support[before_support>=12]))
            report['acceptance_rule']='At least 5% training edge-error improvement; held-out mean does not worsen and no held-out view worsens by >=0.1 px. This is a candidate gate, not metric quality acceptance.'
        report.update(source=str(source),source_mesh_sha256=hashlib.sha256((source/'mesh.ply').read_bytes()).hexdigest(),
            source_calibration_sha256=hashlib.sha256((source/'inputs/cameras.json').read_bytes()).hexdigest())
        report['API_calls']=perception.calls if a.segment_active_part else 0
        report['implementation_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),ROOT/'src/geometry/rgb_silhouette_fit.py',ROOT/'src/geometry/visible_part_fit.py')}
        (out/'fit.json').write_text(json.dumps(report,indent=2))
        if report.get('status')=='needs_additional_part_observations':
            (out/'observation_request.json').write_text(json.dumps({'target_part':a.target,
                'reason':'Fewer than two supported training views or no supported independent validation view',
                'visible_edge_samples':report['visible_edge_samples_before'],'view_ids':report['view_ids'],
                'required':'Acquire close, unobstructed, calibrated views of this part before fitting',
                'asset_modified':False,'API_calls':report['API_calls']},indent=2))
            print(json.dumps(report,indent=2));return
        # Keep the exact authored program; only the declared affine part edits
        # are appended. No output or GT is read while selecting the transforms.
        options=[source/'model.py',source/'accepted.py']+sorted(source.glob('program_*.py'),reverse=True)
        program=next((p for p in options if p.is_file()),None)
        retain=(source/'scene.blend').is_file()
        if program is None and not retain:raise ValueError('A Blender checkpoint or full program is required')
        code=('# Edit the accepted checkpoint; do not repeat its construction or prior edits.\n' if retain else program.read_text())+'\nfrom mathutils import Matrix, Vector\nbpy.context.view_layer.update()\n'
        for name,edit in report['parts'].items():
            pivot=np.array(edit['pivot_m']);scale=np.array(edit['scale_xyz']);matrix=np.eye(4)
            matrix[:3,:3]=np.asarray(edit.get('rotation_matrix',np.eye(3)))@np.diag(scale)
            matrix[:3,3]=pivot-matrix[:3,:3]@pivot+edit['translation_m']
            code+='bpy.data.objects['+repr(name)+'].matrix_world = Matrix('+repr(matrix.tolist())+') @ bpy.data.objects['+repr(name)+'].matrix_world\n'
        validate_scene_code(code);(out/'model.py').write_text(code)
        shutil.copytree(source/'inputs',out/'inputs')
        if retain:
            shutil.copy2(source/'scene.blend',out/'inputs/prior_scene.blend')
            cal['retained_scene']={'filename':'prior_scene.blend','sha256':hashlib.sha256((out/'inputs/prior_scene.blend').read_bytes()).hexdigest()}
            for key in ('measurement_mesh','fresh_measurement_candidate'):cal.pop(key,None)
            cal['edit_contract']={'stage':'geometry'}
        else:cal.pop('retained_scene',None)
        (out/'inputs/cameras.json').write_text(json.dumps(cal,indent=2))
        metadata={'episode_status':'running','method':report.get('method','RGB interior/contour crease fit of actual generated parts'),'GT_used_for_generation':False,'robot_reexecuted':False,'API_calls':report['API_calls'],'source':str(source),'quality_accepted':False,
            'RGB_candidate_accepted':report['RGB_candidate_accepted'],'scope':report.get('scope'),'full_asset_accepted':False}
        source_meta=json.loads((source/'metadata.json').read_text())
        from runtime.generation_provenance import inherited_generation_provenance
        metadata.update(inherited_generation_provenance(source_meta))
        if a.part_prompts:metadata.update(manual_RGB_prompts_used=True,publication_eligible=False)
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
        with (out/'render.log').open('w') as log:
            subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2','--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(out/'model.py'),str(out/'renders'),str(out/'scene.blend'),str(out/'inputs/cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=600)
        metadata['episode_status']='completed';metadata['frozen_mesh_sha256']=hashlib.sha256((out/'mesh.ply').read_bytes()).hexdigest()
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(report,indent=2));return
    if a.surface_evidence:
        from geometry.rgb_part_fit import match_surface_landmarks
        cal=json.loads((source/'inputs/cameras.json').read_text())
        views=[v for v in cal['views'] if v.get('phase') in ('pregrasp','pregrasp_auxiliary')]
        images=[np.array(Image.open(source/'inputs'/v['image']).convert('RGB')) for v in views]
        masks=[np.array(Image.open(source/'inputs'/v['mask']).convert('L'))>127 for v in views]
        result=match_surface_landmarks(views,images,masks,matcher=a.matcher)
        result['calibration_sha256']=hashlib.sha256((source/'inputs/cameras.json').read_bytes()).hexdigest()
        result['inputs_sha256']={v[k]:hashlib.sha256((source/'inputs'/v[k]).read_bytes()).hexdigest() for v in views for k in ('image','mask')}
        out.mkdir(parents=True,exist_ok=False);(out/'surface_evidence.json').write_text(json.dumps(result,indent=2));return
    if a.component_proxies:
        from geometry.rgb_part_fit import fit_component_transforms
        data=json.loads(a.component_proxies.read_text());calibration=json.loads((source/'inputs/cameras.json').read_text())
        views=[v for v in calibration['views'] if v.get('phase')=='pregrasp']
        masks=[np.asarray(Image.open(source/'inputs'/v['mask']).convert('L'))>127 for v in views]
        result=fit_component_transforms(views,masks,data['groups'],data['proxies'])
        out.mkdir(parents=True,exist_ok=False)
        result.update(source_proxies_sha256=hashlib.sha256(a.component_proxies.read_bytes()).hexdigest(),API_calls=0)
        (out/'component_fit.json').write_text(json.dumps(result,indent=2));return
    if not a.target:p.error('--target is required for API-selected local part fitting')
    declaration=json.loads((source/'snapshot.json').read_text());keys={tuple(k) for k in declaration['clean_reference_keys']}
    all_records=[json.loads(x) for x in (source/'observations.jsonl').read_text().splitlines() if x.strip()]
    selected=[];poses=[]
    from sensing.clean_reference_selection import poisson_clean_constraints
    valid_clean,invalid_clean=poisson_clean_constraints(all_records,keys)
    for r,_ in valid_clean:
        pose=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
        if any(np.linalg.norm(pose[:3,3]-old[:3,3])<.003 for old in poses):continue
        selected.append(copy.deepcopy(r));poses.append(pose)
    invalid_held=[]
    if a.include_held:
        protocol_path=source/'evaluation/rgb_mvs_all/protocol.json'
        protocol=json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
        from sensing.clean_reference_selection import registered_part_views
        extra,invalid_held=registered_part_views(protocol)
        for r in sorted(extra,key=lambda r:r['step'],reverse=True):
            pose=np.asarray(r['T_object_camera'])
            if any(np.linalg.norm(pose[:3,3]-old[:3,3])<.015 for old in poses):continue
            selected.append(copy.deepcopy(r['source_record']));poses.append(pose)
            if len(selected)>=7:break
    if len(selected)<2:raise ValueError('Part fitting needs distinct calibrated clean views')
    out.mkdir(parents=True,exist_ok=False);(out/'vision/masks').mkdir(parents=True)
    (out/'input_view_filter.json').write_text(json.dumps({'rejected_clean_views':invalid_clean,
        'rejected_held_views':invalid_held,'GT_read':False},indent=2))
    engine=ImagePerception(out,'rgb',a.target);crops={};virtual=[]
    for i,r in enumerate(selected):
        image=Image.open(r['rgb']).convert('RGB');mask=np.load(r['mask_npy']);y,x=np.where(mask);margin=max(24,int(.15*max(np.ptp(x),np.ptp(y))))
        box=(max(0,int(x.min())-margin),max(0,int(y.min())-margin),min(image.width,int(x.max())+margin+1),min(image.height,int(y.max())+margin+1))
        name=f'view_{i}';path=out/'vision'/f'{name}_RGB.png';cropped=image.crop(box)
        scale=768/max(cropped.size);cropped.resize((round(cropped.width*scale),round(cropped.height*scale)),Image.Resampling.LANCZOS).save(path)
        crops[name]=[box[0],box[1],box[2]-box[0],box[3]-box[1],image.width,image.height]
        virtual.append({'camera':name,'rgb':str(path)})
    result=engine.ground(virtual);restored=restore_full_image_grounding({'cameras':result},crops)['cameras']
    selected,masks=segment_parts(engine,selected,restored,out,crops)
    if len(selected)<2:raise ValueError('Visible unoccluded part needs at least two calibrated views')
    shutil.copy2(source/'vision/initial_geometry.json',out/'vision/initial_geometry.json')
    (out/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
    (out/'snapshot.json').write_text(json.dumps({'clean_reference_keys':[(r['step'],r['camera']) for r in selected],'scope':'Visible semantic part RGB masks only'}))
    part,_,evidence=reconstruct(out,voxel=.0005,reference_phases=('pregrasp','held') if a.include_held else ('pregrasp',));part.export(out/'part_visual_hull.ply')
    geometry=json.loads((out/'vision/initial_geometry.json').read_text());bounds=np.array(geometry['bounds_world_m']);bounds=bounds-bounds.mean(0)+np.array([[-.012]*3,[.012]*3])
    fitted=fit_ellipsoid(selected,masks,part,bounds);mesh=trimesh.creation.icosphere(subdivisions=4)
    mesh.vertices=(mesh.vertices*np.array(fitted['radii_m']))@np.array(fitted['rotation_part_to_object']).T+fitted['center_object_m'];mesh.export(out/'fitted_part.ply')
    fitted.update(target=a.target,source=str(source),api_calls=engine.calls,source_observations_sha256=hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest(),
        initial_geometry_sha256=hashlib.sha256((source/'vision/initial_geometry.json').read_bytes()).hexdigest(),
        part_masks=[r['mask_npy'] for r in selected],fit_method='Calibrated multi-view silhouette ray/ellipsoid optimization; no GT fit')
    (out/'part_fit.json').write_text(json.dumps(fitted,indent=2));(out/'status.json').write_text(json.dumps({'state':'completed','scope':'part_fit_diagnostic_only'}))
    print(json.dumps(fitted),flush=True)


def fit_measured_scene(source,out,observations,target=None):
    """Reusable no-API numeric edit of a frozen Blender checkpoint."""
    import os,subprocess
    from policy.viga_adapter import BLENDER
    from project_paths import WORKSPACE
    from sensing.measured_depth import object_surfaces,split_depth_views
    from geometry.measurement_geometry import fit_depth_surface
    from reconstruction import load_observations
    if json.loads((source/'metadata.json').read_text()).get('episode_status')!='completed':
        raise ValueError('Freeze the model checkpoint before fitting')
    records=load_observations(observations/'observations.jsonl')
    train,held=split_depth_views(records)
    tp,tn,_=object_surfaces(train,observations);hp,hn,_=object_surfaces(held,observations)
    out.mkdir(parents=True,exist_ok=False);shutil.copytree(source/'inputs',out/'inputs')
    # Bake evaluated modifiers into a COPY, preserving materials and UVs. The
    # old modifier cage is not the actual surface seen in the rendered images.
    expression="""import bpy,numpy as np,json
deps=bpy.context.evaluated_depsgraph_get();arrays={};rows=[]
for i,obj in enumerate(sorted([o for o in bpy.context.scene.objects if o.type=='MESH'],key=lambda o:o.name)):
 mesh=bpy.data.meshes.new_from_object(obj.evaluated_get(deps),preserve_all_data_layers=True,depsgraph=deps)
 obj.modifiers.clear();obj.data=mesh;mesh.calc_loop_triangles();key='object_'+str(i)
 matrix=np.array(obj.matrix_world);vertices=np.array([v.co[:] for v in mesh.vertices])
 arrays[key+'_vertices']=vertices@matrix[:3,:3].T+matrix[:3,3]
 arrays[key+'_faces']=np.array([t.vertices[:] for t in mesh.loop_triangles],dtype=np.int64)
 rows.append({'name':obj.name,'key':key,'matrix':matrix.tolist()})
arrays['manifest']=np.array(json.dumps(rows));np.savez_compressed(DESTINATION,**arrays)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=CHECKPOINT)
""".replace('DESTINATION',repr(str(out/'fit_geometry.npz'))).replace('CHECKPOINT',repr(str(out/'inputs/prior_scene.blend')))
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
    env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
    with (out/'geometry_export.log').open('w') as log:
        subprocess.run([str(BLENDER),'--background',str(source/'scene.blend'),'--threads','4','--python-exit-code','2','--python-expr',expression],env=env,stdout=log,stderr=log,check=True,timeout=120)
    vv=[];ff=[];offset=0;mapping=[]
    with np.load(out/'fit_geometry.npz',allow_pickle=False) as data:
        rows=json.loads(str(data['manifest']))
        for row in rows:
            raw=data[row['key']+'_vertices'];v,inverse=np.unique(raw,axis=0,return_inverse=True)
            faces=inverse[data[row['key']+'_faces']]
            vv.append(v);ff.append(faces+offset);mapping.append((offset,len(v),inverse));offset+=len(v)
    vertices=np.concatenate(vv);faces=np.concatenate(ff)
    if target is not None and target not in {r['name'] for r in rows}:
        raise ValueError('Unknown named part: '+target+'; available: '+', '.join(r['name'] for r in rows))
    editable=np.zeros(len(vertices),bool)
    for row,(offset,count,_) in zip(rows,mapping):
        if target is None or row['name']==target:editable[offset:offset+count]=True
    candidate,report=fit_depth_surface(vertices,faces,tp,tn,hp,hn,editable_vertices=editable)
    report.update(API_calls=0,source=str(source),observations=str(observations),
        target_object=target,part_identity_source='Existing frozen Blender object names, not automatic semantic segmentation',
        preserved_object_names=[r['name'] for r in rows if target is not None and r['name']!=target],
        source_scene_sha256=hashlib.sha256((source/'scene.blend').read_bytes()).hexdigest(),
        observations_sha256=hashlib.sha256((observations/'observations.jsonl').read_bytes()).hexdigest(),
        train_cameras=sorted({r['camera'] for r in train}),holdout_cameras=sorted({r['camera'] for r in held}),
        train_record_keys=[(r['step'],r['camera']) for r in train],holdout_record_keys=[(r['step'],r['camera']) for r in held],
        holdout_scope='Held out from this numerical correction only; initial API modeling may have seen these images.')
    (out/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
    arrays={}
    for row,(offset,count,inverse) in zip(rows,mapping):
        m=np.array(row['matrix']);world=candidate[offset:offset+count][inverse]
        arrays[row['key']]=(world-m[:3,3])@np.linalg.inv(m[:3,:3]).T
    np.savez_compressed(out/'inputs/depth_edit.npz',**arrays)
    digest=hashlib.sha256((out/'inputs/prior_scene.blend').read_bytes()).hexdigest()
    cal=json.loads((out/'inputs/cameras.json').read_text())
    cal['retained_scene']={'filename':'prior_scene.blend','sha256':digest,'source':'Frozen accepted scene with evaluated modifiers'}
    cal.pop('measurement_mesh',None);cal.pop('fresh_measurement_candidate',None)
    (out/'inputs/cameras.json').write_text(json.dumps(cal,indent=2)+'\n')
    code='import numpy as np\n'
    if report['candidate_accepted']:
        code+='with np.load('+repr(str(out/'inputs/depth_edit.npz'))+', allow_pickle=False) as plan:\n'
        for row in rows:
            if target is not None and row['name']!=target:continue
            local_bound=float(.0031*np.linalg.norm(np.linalg.inv(np.array(row['matrix'])[:3,:3]),ord=2))
            if local_bound>.02:raise ValueError('Apply extreme object scale before a measured local edit')
            code+='    safe_displace(bpy.data.objects['+repr(row['name'])+'], plan['+repr(row['key'])+'], max_displacement_m='+repr(local_bound)+')\n'
    else:code+='# Held-out depth rejected this proposal. Retain the checkpoint unchanged.\n'
    (out/'model.py').write_text(code)
    metadata={'episode_status':'running','method':report['method'],'GT_used_for_generation':False,
        'robot_reexecuted':False,'API_calls':0,'source':str(source),'quality_accepted':False,'candidate_accepted':report['candidate_accepted']}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    with (out/'render.log').open('w') as log:
        subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
            '--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(out/'model.py'),str(out/'renders'),
            str(out/'scene.blend'),str(out/'inputs/cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=600)
    # Check the actual export, including any conservative Blender retractions.
    exported=trimesh.load(out/'mesh.ply',force='mesh',process=False)
    baseline=trimesh.Trimesh(vertices,faces,process=False);actual={}
    for label,p,n in [('training',tp,tn),('heldout',hp,hn)]:
        if len(p)>6000:
            ids=np.linspace(0,len(p)-1,6000).astype(int);p=p[ids];n=n[ids]
        _,distance,tid=trimesh.proximity.closest_point(baseline,p)
        valid=(distance<.006)&(np.einsum('ij,ij->i',baseline.face_normals[tid],n)>.6)&np.any(editable[faces[tid]],axis=1)
        after=trimesh.proximity.closest_point(exported,p[valid])[1]
        actual[label]={'mean_mm':float(after.mean()*1000),'p95_mm':float(np.quantile(after,.95)*1000),'samples':int(valid.sum())}
    report['exported_surface_validation']=actual
    report['candidate_accepted']=bool(report['candidate_accepted'] and
        actual['training']['mean_mm']<.95*report['training_before']['mean_mm'] and
        actual['heldout']['mean_mm']<=report['heldout_before']['mean_mm']+.02 and
        actual['heldout']['p95_mm']<=report['heldout_before']['p95_mm']+.1)
    (out/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
    metadata['candidate_accepted']=report['candidate_accepted']
    metadata['episode_status']='completed';metadata['frozen_mesh_sha256']=hashlib.sha256((out/'mesh.ply').read_bytes()).hexdigest()
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return report


def cut_measured_scene(source,out,observations,voxel=.00075):
    """Evidence-bounded topology proposal; originals are never modified."""
    import os,subprocess
    from geometry.measurement_geometry import measured_free_space_cutter,depth_free_space
    from sensing.measured_depth import object_surfaces,split_depth_views
    from reconstruction import load_observations
    from policy.viga_adapter import BLENDER
    from policy.verification_evidence import mesh_edit_guard
    from project_paths import WORKSPACE
    if json.loads((source/'metadata.json').read_text()).get('episode_status')!='completed':raise ValueError('Freeze source first')
    records=load_observations(observations/'observations.jsonl')
    train,held=split_depth_views(records)
    mesh=trimesh.load(source/'mesh.ply',force='mesh',process=False)
    out.mkdir(parents=True,exist_ok=False)
    cutter,report=measured_free_space_cutter(mesh,train,voxel=voxel)
    report.update(candidate_accepted=False,quality_pass=False,source=str(source),observations=str(observations),
        source_scene_sha256=hashlib.sha256((source/'scene.blend').read_bytes()).hexdigest(),
        observations_sha256=hashlib.sha256((observations/'observations.jsonl').read_bytes()).hexdigest(),
        training_cameras=sorted({r['camera'] for r in train}),holdout_cameras=sorted({r['camera'] for r in held}),
        train_record_keys=[(r['step'],r['camera']) for r in train],holdout_record_keys=[(r['step'],r['camera']) for r in held])
    if cutter is None:
        report['reason']='no_two_camera_free_space';(out/'fit.json').write_text(json.dumps(report,indent=2));return report
    # Do not run a topology operation unless actual current surface samples
    # contradict two cameras. Free space outside the object is not a defect.
    samples,_=trimesh.sample.sample_surface(mesh,16000,seed=43)
    conflicts,_=depth_free_space(samples,train)
    report['current_surface_conflicts']=int(conflicts.sum())
    if conflicts.sum()<12:
        report['reason']='insufficient_current_surface_conflicts';(out/'fit.json').write_text(json.dumps(report,indent=2));return report
    shutil.copytree(source/'inputs',out/'inputs');shutil.copy2(source/'scene.blend',out/'inputs/prior_scene.blend')
    np.savez_compressed(out/'inputs/free_space.npz',vertices=cutter.vertices,faces=cutter.faces)
    cal=json.loads((out/'inputs/cameras.json').read_text());cal['solid_tools']=True
    cal['retained_scene']={'filename':'prior_scene.blend','sha256':report['source_scene_sha256']}
    for k in ('measurement_mesh','fresh_measurement_candidate','edit_contract'):cal.pop(k,None)
    (out/'inputs/cameras.json').write_text(json.dumps(cal,indent=2))
    code='import bpy,numpy as np\nwith np.load('+repr(str(out/'inputs/free_space.npz'))+',allow_pickle=False) as p:\n vertices=p["vertices"].tolist();faces=p["faces"].tolist()\n'+'''
objects=[o for o in bpy.context.scene.objects if o.type=='MESH']
for obj in objects:
 bpy.context.view_layer.objects.active=obj
 for mod in list(obj.modifiers):bpy.ops.object.modifier_apply(modifier=mod.name)
 data=bpy.data.meshes.new('FreeSpace');data.from_pydata(vertices,[],faces);data.update()
 cutter=bpy.data.objects.new('FreeSpace',data);bpy.context.collection.objects.link(cutter)
 try:
  original=obj.data.copy()
  solid_boolean_manifold(obj,cutter,remove_cutter=False)
  before=obj['last_volume_before_m3'];after=obj['last_volume_after_m3']
  if (before-after)/before>.10:
   failed=obj.data;obj.data=original;bpy.data.meshes.remove(failed)
  else:bpy.data.meshes.remove(original)
 except ValueError as error:
  print('No supported cut:',obj.name,str(error))
  if not original.users:bpy.data.meshes.remove(original)
 finally:bpy.data.objects.remove(cutter,do_unlink=True)
'''
    (out/'model.py').write_text(code)
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
    env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
    with (out/'render.log').open('w') as log:
        subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2','--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(out/'model.py'),str(out/'renders'),str(out/'scene.blend'),str(out/'inputs/cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=600)
    candidate=trimesh.load(out/'mesh.ply',force='mesh',process=False)
    # Boolean subtraction removes volume. Check that old contradicted surface
    # samples disappear while held-out measured surfaces remain supported.
    rows=[]
    for label,group in [('training',train),('heldout',held)]:
        p,_,_=object_surfaces(group,observations)
        if len(p)>6000:p=p[np.linspace(0,len(p)-1,6000).astype(int)]
        if not len(p):raise ValueError('Missing surface validation samples')
        before=trimesh.proximity.closest_point(mesh,p)[1];after=trimesh.proximity.closest_point(candidate,p)[1]
        rows.append({'group':label,'samples':len(p),'before_mm':float(before.mean()*1000),'after_mm':float(after.mean()*1000),
            'before_p95_mm':float(np.quantile(before,.95)*1000),'after_p95_mm':float(np.quantile(after,.95)*1000)})
    from policy.verification_evidence import geometry_signature
    changed=geometry_signature(out/'mesh.ply')!=geometry_signature(source/'mesh.ply')
    remaining=float(trimesh.proximity.closest_point(candidate,samples[conflicts])[1].mean()*1000)
    guard=mesh_edit_guard(out/'mesh.ply',source/'mesh.ply')
    report.update(surface_validation=rows,geometry_changed=changed,old_conflict_surface_removal_mean_mm=remaining,mesh_guard=guard,
        candidate_accepted=bool(changed and remaining>.3 and guard['accepted'] and all(r['after_mm']<=r['before_mm']+.02 and r['after_p95_mm']<=r['before_p95_mm']+.1 for r in rows)),
        topology_scope='Boolean changes triangle connectivity and can open holes. No unsupported-region or complete asset certificate; no original checkpoint overwritten.')
    (out/'fit.json').write_text(json.dumps(report,indent=2))
    (out/'metadata.json').write_text(json.dumps({'episode_status':'completed','API_calls':0,'GT_used_for_generation':False,'method':report['method'],'source':str(source),'quality_accepted':False,'candidate_accepted':report['candidate_accepted']},indent=2))
    return report


def export_measured_asset(source,out,records=None,completion=None):
    """Same measured geometry in Blender/OBJ/GLB, with observed RGB appearance.

    This is a deterministic reconstruction backend, not a new agent episode.
    No reference asset, target pose, language model or completion prior is read.
    """
    import subprocess,os
    from reconstruction import load_observations
    from sensing.measured_depth import measurement_pose_allowed
    from sensing.vision_geometry import camera
    from geometry.measurement_geometry import SEED_CODE
    from policy.viga_adapter import BLENDER
    from project_paths import WORKSPACE
    records=records if records is not None else [r for r in load_observations(source/'observations.jsonl')
             if r.get('depth_npy') and measurement_pose_allowed(r)
             and (r.get('phase')=='pregrasp' or r.get('registration_valid') is True)]
    if not records:raise ValueError('No registered RGB-D observations to texture')
    inputs=out/'inputs';inputs.mkdir(exist_ok=True)
    seed=inputs/'measurement_mesh.ply';shutil.copy2(out/'mesh.ply',seed)
    views=[];review_visibility=[]
    # A small deterministic audit subset bounds rendering time. All registered
    # observations remain available to the visibility-tested texture baker.
    preferred=np.linspace(0,len(records)-1,min(8,len(records))).astype(int).tolist()
    candidates=list(dict.fromkeys(preferred+np.linspace(0,len(records)-1,min(24,len(records))).astype(int).tolist()))
    for i in candidates:
        r=records[i];pose=transform(r['object_pos_xyz'],r['object_quat_wxyz']);cam,_=camera(r)
        local=np.linalg.inv(pose)@cam
        original_mask=np.load(r['mask_npy']).astype(bool);mask=original_mask
        if r.get('depth_npy') and r.get('robot_grippers'):
            from benchmark_frozen_reconstruction import masked_depth
            mask=masked_depth(r)>0
        fraction=float(mask.sum()/max(1,original_mask.sum()))
        accepted=bool(mask.sum()>=80 and fraction>=.15)
        review_visibility.append(dict(camera=r['camera'],step=r['step'],original_mask_pixels=int(original_mask.sum()),
            visible_target_pixels=int(mask.sum()),unoccluded_fraction=fraction,selected=accepted))
        if not accepted:continue
        image=Image.open(r['rgb']).convert('RGB');name=f'view_{len(views)}'
        image.save(inputs/(name+'.png'))
        Image.fromarray(mask.astype(np.uint8)*255).save(inputs/(name+'_mask.png'))
        views.append({'id':len(views),'image':name+'.png','mask':name+'_mask.png',
            'width':image.width,'height':image.height,'intrinsics':r['intrinsics'],
            'camera_position_object':local[:3,3].tolist(),'camera_rotation_ros_to_object':local[:3,:3].tolist(),
            'source_camera':r['camera'],'source_step':r['step'],'capture_index':r['step'],
            'phase':r.get('phase','held'),'visible_target_pixels':int(mask.sum()),
            'review_robot_occlusion_filtered':bool(r.get('depth_npy') and r.get('robot_grippers'))})
        if len(views)>=8:break
    if not views:raise ValueError('No unoccluded measured target pixels available for asset review')
    (out/'review_visibility.json').write_text(json.dumps(dict(records=review_visibility,
        scope='Review subset excludes known robot surfaces using synchronized robot CAD and depth. Original acquired images and fusion records are retained; this is not a complete-appearance acceptance.'),indent=2))
    cal={'views':views,'color_observations':records,'appearance_mode':'observed_rgb',
        'texture_quality':'coherent_clean','geometry_diagnostics':True,
        'measurement_mesh':{'filename':seed.name,'sha256':hashlib.sha256(seed.read_bytes()).hexdigest()},
        'protocol':'Measured RGB-D surface; observed appearance includes illumination, not intrinsic albedo. Unknown geometry is not filled.'}
    # Preserve photographed thin lines at initialization, not only after an
    # Agent happens to request another texture pass. Historical protocols can
    # explicitly select the old fixed tiles; ongoing frozen tasks are unchanged.
    sampling=os.getenv('RGBD_TEXTURE_SAMPLING','measured')
    if sampling not in ('measured','legacy_fixed'):raise ValueError('Unknown RGB-D texture sampling mode')
    if sampling=='measured':
        from geometry.texture_sampling import measured_texture_spacing
        density=measured_texture_spacing(records)
        cal['texture_atlas_texel_m']=density['atlas_texel_m']
        cal['texture_sampling_evidence']=density
    cal['texture_sampling_mode']=sampling
    if completion:
        if completion.get('candidate_accepted') is not True:raise ValueError('Unvalidated completion')
        cal['measurement_mesh']['preserve_indexed_topology']=True
        cal.update(protocol='Measured surface plus explicitly inferred Poisson closure; inferred geometry is not extra measured coverage.',
            texture_seam_leveling=True,inferred_material={'declared_inference':True,'normal_object':[0,0,-1],'min_normal_dot':0.,
                'reason':'Smooth colour continuation only in unobserved initial rear-facing completion; no recovered hidden marking claim.'})
    (inputs/'cameras.json').write_text(json.dumps(cal,indent=2))
    if completion:
        from geometry.rgb_appearance_balance import estimate_visibility_lighting,apply_visibility_lighting
        lighting=estimate_visibility_lighting(inputs/'cameras.json',out/'mesh.ply',out/'lighting',chromatic=True,smooth_shading=True)
        if lighting['accepted']:
            apply_visibility_lighting(cal,inputs/'cameras.json',out/'mesh.ply',out/'lighting/appearance_balance.json')
            (inputs/'cameras.json').write_text(json.dumps(cal,indent=2))
    (out/'model.py').write_text(SEED_CODE.replace('trusted RGB measurement','trusted RGB-D measurement'))
    metadata={'episode_status':'running','method':'measured_RGBD_surface_with_observed_RGB',
        'texture_sampling_mode':sampling,
        'reconstruction_backend':'Measured RGB-D (offline)',
        'source_episode':str(source),'API_calls':0,'GT_used_for_generation':False,
        'robot_reexecuted':False,'new_agent_episode':False,'quality_accepted':False,'complete_asset':False}
    if completion:metadata.update(method='measured_RGBD_with_inferred_surface_completion',completion=completion,
        comparison_label='Measured surface + inferred completion (0 API)')
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
    env['AGENT_OFFLINE_ONLY']='1';env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
    try:
        with (out/'render.log').open('w') as log:
            subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
                '--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(out/'model.py'),str(out/'renders'),
                str(out/'scene.blend'),str(inputs/'cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=900)
    except Exception:
        metadata['episode_status']='failed';(out/'metadata.json').write_text(json.dumps(metadata,indent=2));raise
    metadata['episode_status']='completed';metadata['frozen_mesh_sha256']=hashlib.sha256((out/'mesh.ply').read_bytes()).hexdigest()
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
