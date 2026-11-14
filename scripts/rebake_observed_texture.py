"""Controlled texture ablation: same accepted geometry, same acquired RGB, no API.

Generation reads only the saved agent program and sensor calibration. Independent
reference images are rendered afterwards, exclusively for offline evaluation.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from policy.viga_adapter import validate_scene_code,BLENDER
from runtime.result_paths import resolve_artifact,resolve_record_paths


def prepare_checkpoint(last,output):
    """Use completed Blender state; never replay an incremental edit twice."""
    last=resolve_artifact(last);output=Path(output)
    path=last/'inputs/cameras.json' if (last/'inputs/cameras.json').is_file() else last/'cameras.json'
    input_dir=path.parent;cal=json.loads(path.read_text());code=output/'accepted.py'
    cal['color_observations']=[resolve_record_paths(row,input_dir) for row in cal.get('color_observations',[])]
    if (last/'scene.blend').is_file():
        checkpoint=output/'prior_scene.blend';shutil.copy2(last/'scene.blend',checkpoint)
        cal['retained_scene']={'filename':checkpoint.name,'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
        cal.pop('measurement_mesh',None);cal['edit_contract']={'stage':'appearance','preserve_geometry':True}
        code.write_text('# Reuse the completed scene; no incremental geometry program replay.\n')
    else:
        if cal.get('retained_scene'):raise ValueError('Incremental edit has no completed Blender scene to rebake')
        validate_scene_code((last/'accepted.py').read_text());shutil.copy2(last/'accepted.py',code)
        if cal.get('measurement_mesh'):shutil.copy2(input_dir/'measurement_mesh.ply',output/'measurement_mesh.ply')
    for view in cal['views']:
        for key in ('image','mask','raw_context'):
            if view.get(key):
                name=Path(view[key])
                if name.is_absolute() or '..' in name.parts:raise ValueError('Expected a local calibrated-view filename')
                destination=output/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(input_dir/name,destination)
    return code,cal,path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--quality',choices=('gutters','calibrated_rgb','protected_clean','ray_visible_clean','adaptive_clean','surface_uv_clean','coherent_clean'),default='calibrated_rgb')
    parser.add_argument('--reference-run',type=Path)
    parser.add_argument('--output',type=Path,help='Optional separate diagnostic directory; must not exist')
    parser.add_argument('--no-evaluate',action='store_true',help='Render acquired-view comparisons only; never load reference assets or metrics')
    parser.add_argument('--appearance-balance',type=Path,help='Audited gain graph from exactly this source calibration/RGB, without GT colors')
    parser.add_argument('--raw-spatial-balance',type=Path,help='Accepted per-frame RGB field; requires exact raw frames, preserving depth and robot state')
    parser.add_argument('--rotation-lighting',type=Path,help='Validated measured-surface rotation lighting model; export relative diffuse reflectance')
    parser.add_argument('--visibility-lighting',type=Path,help='Held-camera-validated diffuse lighting with generated-mesh self-shadowing')
    parser.add_argument('--seam-leveling',action='store_true',help='Fit bounded vertex/source colour offsets on mutually visible shared edges; requires coherent_clean')
    parser.add_argument('--label-optimizer',choices=['alpha_expansion'],help='Optional global optimization of the same measured-source Potts energy; no new photos or correspondence changes')
    parser.add_argument('--atlas-texel-m',type=float,help='Optional metric triangle UV density, preserving mesh geometry; coherent_clean only')
    parser.add_argument('--source-anchor-plan',type=Path,help='Explicit acquired-RGB source patches with image/calibration hashes; no API')
    parser.add_argument('--transfer-appearance-from',type=Path,help='Frozen generated asset with a shared UV image; retain candidate geometry/UV, inherit only nearby orientation-compatible appearance')
    parser.add_argument('--transfer-distance-m',type=float,default=.0015)
    parser.add_argument('--transfer-normal-deg',type=float,default=60.)
    parser.add_argument('--crop-observations',action='store_true',help='Explicitly use supplied calibrated crops; required for a generated-mesh spatial gain report. Compare with the same crop setting without gains.')
    parser.add_argument('--ignore-robot-occlusion',action='store_true',help='Explicit diagnostic ablation only: disable captured known-gripper CAD visibility.')
    parser.add_argument('--infer-material-plan',type=Path,help='Explicit inferred-material JSON, bound to source geometry/calibration. Does not increase observed coverage.')
    a=parser.parse_args();source=resolve_artifact(a.source)
    if a.raw_spatial_balance and any((a.appearance_balance,a.rotation_lighting,a.visibility_lighting,a.crop_observations,a.transfer_appearance_from,a.infer_material_plan)):
        parser.error('Raw spatial correction must be evaluated separately from other photometric transforms')
    if a.transfer_appearance_from and any((a.appearance_balance,a.rotation_lighting,a.visibility_lighting,a.seam_leveling,a.crop_observations,a.ignore_robot_occlusion,a.infer_material_plan)):
        parser.error('Appearance transfer must be evaluated separately from rebaking/correction')
    if a.seam_leveling and a.quality!='coherent_clean':parser.error('--seam-leveling requires --quality coherent_clean')
    if a.label_optimizer and (a.quality!='coherent_clean' or a.transfer_appearance_from):parser.error('--label-optimizer requires coherent_clean rebaking')
    if a.atlas_texel_m is not None and (a.quality!='coherent_clean' or a.transfer_appearance_from):parser.error('--atlas-texel-m requires coherent_clean rebaking')
    if a.source_anchor_plan and (a.quality!='coherent_clean' or a.transfer_appearance_from):parser.error('--source-anchor-plan requires coherent_clean rebaking')
    source_meta=json.loads((source/'metadata.json').read_text())
    if source_meta.get('episode_status')!='completed':raise ValueError('Source generation must be completed')
    if not a.no_evaluate:
        missing=[name for name in ('metrics.json','lpips.json') if not (source/name).is_file()]
        if missing:
            raise ValueError('Legacy canonical evaluation requires source '+', '.join(missing)+
                '; use --no-evaluate for a recording replay and evaluate its saved metric frame separately')
    if (source/'status.json').exists() and json.loads((source/'status.json').read_text())['state']!='completed':raise ValueError('Source must be a finished experiment')
    history=json.loads((source/'online_history.json').read_text()) if (source/'online_history.json').exists() else None
    last=source/history[-1]['model_dir'] if history else source
    output=a.output.resolve() if a.output else source/'evaluation'/('texture_'+a.quality)
    output.mkdir(parents=True,exist_ok=False)
    source_hashes={}
    for relative in ('scripts/rebake_observed_texture.py','scripts/blender_viga_render.py',
                     'scripts/blender_observed_texture.py','scripts/blender_surface_atlas.py','scripts/optimize_texture_labels.py','src/geometry/texture_graphcut.py','src/geometry/model_ray_visibility.py','src/geometry/robot_visibility.py','src/geometry/rgb_appearance_balance.py','src/geometry/rgb_texture_selection.py','src/geometry/metric_texture_atlas.py','src/runtime/generation_provenance.py'):
        path=ROOT/relative;data=path.read_bytes();source_hashes[relative]=hashlib.sha256(data).hexdigest()
        target=output/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    (output/'source_sha256.json').write_text(json.dumps(source_hashes,indent=2))
    if history or (source/'inputs/cameras.json').exists() or ((source/'scene.blend').is_file() and (source/'cameras.json').is_file()):
        code,calibration,calibration_path=prepare_checkpoint(last,output)
    else:
        # Fixed completed local measurement mesh, not a source/reference asset.
        code=output/'accepted.py';code.write_text('import bpy\nbpy.ops.wm.ply_import(filepath='+repr(str(source/'mesh.ply'))+')\nfor obj in bpy.context.scene.objects:\n    if obj.type=="MESH":\n        for face in obj.data.polygons: face.use_smooth=True\n')
        calibration_path=source/'cameras.json'
        calibration=json.loads(calibration_path.read_text());calibration.pop('measurement_mesh',None)
    calibration['texture_label_optimizer']=a.label_optimizer
    if a.crop_observations:
        from geometry.rgb_appearance_balance import crop_observations
        calibration['color_observations']=crop_observations(calibration_path,output,a.appearance_balance,last/'mesh.ply')
        calibration['appearance_balance']={'crop_observations':True,'report':str(a.appearance_balance) if a.appearance_balance else None,'scope':'Explicit calibrated-crop comparison, conditional geometry and lighting.'}
    elif a.appearance_balance:
        from geometry.rgb_appearance_balance import apply_balance
        apply_balance(calibration,calibration_path,a.appearance_balance)
    if a.raw_spatial_balance:
        from geometry.rgb_appearance_balance import apply_raw_spatial_balance
        apply_raw_spatial_balance(calibration,calibration_path,last/'mesh.ply',a.raw_spatial_balance)
    if a.rotation_lighting:
        if a.appearance_balance or a.crop_observations:raise ValueError('Rotation lighting must be evaluated separately from image gain fields')
        from geometry.rgb_appearance_balance import apply_rotating_lighting
        apply_rotating_lighting(calibration,calibration_path,last/'mesh.ply',a.rotation_lighting)
    if a.visibility_lighting:
        if a.appearance_balance or a.crop_observations or a.rotation_lighting:raise ValueError('Evaluate shadow lighting separately from other corrections')
        from geometry.rgb_appearance_balance import apply_visibility_lighting
        apply_visibility_lighting(calibration,calibration_path,last/'mesh.ply',a.visibility_lighting)
    snapshot=Path(source_meta.get('source',source))/'snapshot.json'
    if snapshot.exists():
        clean={tuple(k) for k in json.loads(snapshot.read_text())['clean_reference_keys']}
        for r in calibration.get('color_observations',[]):r['clean_geometry_reference']=(r['step'],r['camera']) in clean
    calibration.update(appearance_mode='observed_rgb',texture_quality=a.quality)
    calibration['texture_seam_leveling']=a.seam_leveling
    calibration['texture_atlas_texel_m']=a.atlas_texel_m
    if a.source_anchor_plan:
        plan=json.loads(a.source_anchor_plan.read_text())
        if plan['mesh_sha256']!=hashlib.sha256((last/'mesh.ply').read_bytes()).hexdigest() or plan['calibration_sha256']!=hashlib.sha256(calibration_path.read_bytes()).hexdigest():raise ValueError('Source anchor plan does not match frozen inputs')
        for patch in plan['anchors']:
            record=calibration['color_observations'][patch['source_index']]
            if record.get('registration_valid') is False or patch['RGB_sha256']!=hashlib.sha256(Path(record['rgb']).read_bytes()).hexdigest():raise ValueError('Rejected registration or changed RGB cannot be a source anchor')
            if patch.get('reference_geometry'):
                ref=patch['reference_geometry'];record=calibration['color_observations'][ref['source_index']]
                if record.get('registration_valid') is False:raise ValueError('Rejected registration cannot anchor appearance correspondence')
                for key in ('depth_npy','mask_npy'):
                    if ref[key+'_sha256']!=hashlib.sha256(Path(record[key]).read_bytes()).hexdigest():raise ValueError('Measured correspondence source changed')
        calibration['texture_source_anchors']=plan
    else:calibration.pop('texture_source_anchors',None)
    # Record acquisition modality before transfer intentionally clears the RGB
    # rebaking inputs. Absence of new photos does not turn an RGB-D asset into RGB.
    sensor_mode=source_meta.get('sensor_mode','rgbd' if any(r.get('depth_npy') and r.get('camera')!='top' for r in calibration.get('color_observations',[])) else
        'top_rgbd' if any(r.get('depth_npy') for r in calibration.get('color_observations',[])) else 'rgb')
    if a.transfer_appearance_from:
        donor=a.transfer_appearance_from.resolve();donor_meta=json.loads((donor/'metadata.json').read_text())
        if donor_meta.get('episode_status')!='completed':raise ValueError('Freeze appearance donor before transfer')
        donor_scene=donor/'scene.blend'
        calibration['appearance_mode']='retained'
        calibration['appearance_transfer']={'scene':str(donor_scene),'sha256':hashlib.sha256(donor_scene.read_bytes()).hexdigest(),
            'max_distance_m':a.transfer_distance_m,'max_normal_angle_deg':a.transfer_normal_deg,
            'source_texture_sha256':hashlib.sha256((donor/'texture.png').read_bytes()).hexdigest()}
        calibration.pop('inferred_material',None)
        calibration['color_observations']=[]
    if a.ignore_robot_occlusion:
        for record in calibration.get('color_observations',[]):record.pop('robot_grippers',None)
    calibration['robot_occlusion_ablation_disabled']=a.ignore_robot_occlusion
    if a.infer_material_plan:
        plan=json.loads(a.infer_material_plan.read_text())
        if a.quality!='coherent_clean' or not a.crop_observations:raise ValueError('Material inference comparison requires coherent calibrated crops')
        if plan.get('mesh_sha256')!=hashlib.sha256((last/'mesh.ply').read_bytes()).hexdigest() or plan.get('calibration_sha256')!=hashlib.sha256(calibration_path.read_bytes()).hexdigest():raise ValueError('Material inference plan belongs to different inputs')
        calibration['inferred_material']=plan
    (output/'cameras.json').write_text(json.dumps(calibration,indent=2))
    manifest=json.loads((source/'source_manifest.json').read_text()) if (source/'source_manifest.json').exists() else {}
    meta={'framework':'Fixed geometry RGB texture ablation','model':manifest.get('model'),
        'comparison_label':'Fixed geometry + local texture correction (0 API)',
        'source':str(source),'episode_status':'running','api_calls':0,'geometry_code_sha256':hashlib.sha256(code.read_bytes()).hexdigest(),
        'texture_quality':a.quality,'gt_used_for_generation':False,
        'robot_occlusion_ablation_disabled':a.ignore_robot_occlusion,
        'inferred_material':calibration.get('inferred_material'),
        'appearance_balance':calibration.get('appearance_balance'),
        'rotation_lighting':calibration.get('rotation_lighting'),
        'visibility_lighting':calibration.get('visibility_lighting'),
        'sensor_mode':sensor_mode,'robot_reexecuted':False,'new_agent_episode':False,
        'quality_accepted':False,'full_asset_accepted':False}
    from runtime.generation_provenance import inherited_generation_provenance
    meta.update(inherited_generation_provenance(source_meta))
    if a.source_anchor_plan:meta.update(manual_RGB_source_anchors_used=True,publication_eligible=False)
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    if a.transfer_appearance_from:
        meta.update(framework='Local surface appearance transfer',comparison_label='Completed geometry + retained appearance (0 API)',
                    appearance_transfer=calibration['appearance_transfer'])
        (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    env={k:v for k,v in os.environ.items() if not any(word in k.upper() for word in ('KEY','TOKEN','SECRET','AUTH'))}
    env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    with (output/'render.log').open('w') as log:
        subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
            '--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(output/'accepted.py'),str(output/'renders/1'),
            str(output/'scene.blend'),str(output/'cameras.json')],env=env,stdout=log,stderr=log,check=True,timeout=600)
    baseline=trimesh.load(source/'mesh.ply',force='mesh',process=False)
    candidate=trimesh.load(output/'mesh.ply',force='mesh',process=False)
    displacement=max(cKDTree(baseline.vertices).query(candidate.vertices)[0].max(),cKDTree(candidate.vertices).query(baseline.vertices)[0].max())
    assert displacement<1e-7 and abs(candidate.area-baseline.area)<1e-8,'Texture ablation changed geometry'
    meta.update(episode_status='completed',geometry_unchanged=True,maximum_vertex_difference_m=float(displacement))
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    if a.no_evaluate:
        from PIL import Image,ImageDraw
        pairs=[]
        for view in calibration['views']:
            observed=Image.open(calibration_path.parent/view['image']).convert('RGB')
            rendered=Image.open(output/'renders/1'/('view_'+str(view['id'])+'.png')).convert('RGBA')
            white=Image.new('RGBA',rendered.size,'white');white.alpha_composite(rendered)
            pairs.append((observed,white.convert('RGB')))
        width=max(image.width for pair in pairs for image in pair);height=max(image.height for pair in pairs for image in pair)
        panel=Image.new('RGB',(width*len(pairs),2*(height+24)),'white');draw=ImageDraw.Draw(panel)
        for i,pair in enumerate(pairs):
            for j,image in enumerate(pair):panel.paste(image,(i*width,j*(height+24)+24));draw.text((i*width+4,j*(height+24)+4),('Observed RGB ' if j==0 else 'Retextured ')+str(i),fill='black')
        panel.save(output/'comparison.png')
        print(json.dumps({'output':str(output),'geometry_unchanged':True,'GT_evaluation':False,'api_calls':0}));return
    shutil.copy2(source/'metrics.json',output/'metrics.json')
    from evaluate_canonical import evaluate
    evaluate(output,(a.reference_run or source).resolve())
    subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_lpips.py'),'--runs',str(output)],check=True)
    before=json.loads((source/'lpips.json').read_text()).get('mean_lpips_alex')
    after=json.loads((output/'lpips.json').read_text())['mean_lpips_alex']
    report={'source':str(source),'geometry_unchanged':True,'api_calls':0,'quality':a.quality,
        'appearance_balance':calibration.get('appearance_balance'),
        'baseline_lpips':before,'rebaked_lpips':after,'scope':'Appearance ablation only; no tracking/geometry fix, no hidden GT texture transfer'}
    (output/'ablation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__':main()
