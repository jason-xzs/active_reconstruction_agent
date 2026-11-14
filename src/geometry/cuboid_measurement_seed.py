"""Expose an RGB-fitted cuboid PRIOR to the code agent, without fake stereo."""
import hashlib,json,time
from pathlib import Path
import numpy as np,trimesh
from sensing.vision_geometry import transform


def prepare_cuboid_seed(source,output,calibration,geometry):
    source=Path(source);output=Path(output);fit=geometry['cuboid_prior']
    if fit.get('GT_used') is not False or fit.get('sensor_depth_used') is not False or fit.get('accepted') is not True:raise ValueError('Untrusted cuboid evidence')
    assessment=fit.get('API_shape_assessment',{})
    if assessment.get('answer',{}).get('hypothesis')!='cuboid' or assessment.get('GT_read') is not False:raise ValueError('Cuboid must be selected from RGB by the configured API')
    records=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines() if s.strip()];by_key={(r['step'],r['camera']):r for r in records}
    for v in fit['input_views']:
        rec=by_key.get((v['step'],v['camera']))
        if rec is None or hashlib.sha256(Path(rec['rgb']).read_bytes()).hexdigest()!=v['rgb_sha256']:raise ValueError('Cuboid evidence is absent from acquired RGB')
    origin=np.asarray(geometry['bounds_world_m']).mean(0)
    mesh=trimesh.creation.box(extents=fit['extents_local_m']);mesh.vertices=mesh.vertices@np.asarray(fit['rotation_local_to_world']).T+np.asarray(fit['center_world_m'])-origin
    # Enough atlas samples for each broad planar face; no geometric inflation.
    for _ in range(3):mesh=mesh.subdivide()
    path=output/'inputs/measurement_mesh.ply';mesh.export(path);mesh.export(output/'measurement_candidate.ply')
    from sensing.clean_reference_selection import clean_reference_keys
    clean,_=clean_reference_keys(records,source/'vision');clean=set(clean)
    for view in calibration['views']:
        if view['phase']=='pregrasp' and (view['capture_index'],view['source_camera']) not in clean:view['phase']='pregrasp_occluded'
    from geometry.measurement_geometry import clean_reference_fit
    scores=clean_reference_fit(mesh,calibration,output/'inputs')
    calibration['color_observations']=[dict(r,clean_geometry_reference=(r['step'],r['camera']) in clean) for r in records]
    evidence={'method':'API_selected_RGB_calibrated_cuboid_prior','primitive_fit':fit,'acquisition_cutoff_step':max(r['step'] for r in records),
        'clean_reference_fit':scores,'GT_used_for_generation':False,'sensor_depth_used':False,'stereo_surface_points':0,
        'surface_backend_selection':{'selected':'RGB_cuboid_prior','requested_mode':'RGB_geometry','GT_used':False},
        'rgb_surface_support':{'supported_model_area_fraction':None,'interpretation':'No stereo support claim. Planar surface is an explicit cuboid hypothesis fitted to calibrated silhouettes.'},
        'limitations':'Visible silhouettes support dimensions. Hidden details and cavities remain unknown. Newly observed disagreement must be reported and edited by the code agent.'}
    calibration['measurement_mesh']={'filename':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'preloaded_object_name':'MeasuredObject','vertices':len(mesh.vertices),'faces':len(mesh.faces),
        'source':'Explicit API-selected cuboid prior fitted to calibrated RGB silhouettes; not measured dense geometry.','acquisition_cutoff_step':evidence['acquisition_cutoff_step'],'rgb_surface_support':evidence['rgb_surface_support'],'uncertainty':evidence['limitations']}
    if 'observed_initial_envelope' in calibration:calibration['observed_initial_envelope']['uncertainty']='Explicit API-selected cuboid prior fitted to RGB silhouettes; hidden geometry is not measured.'
    calibration['task_instruction']=calibration.get('task_instruction','')+' The wrapper preloads MeasuredObject, an explicit cuboid shape PRIOR selected by the API and fitted to clean calibrated RGB silhouettes because the object has too little texture for stereo. Its dimensions were numerically fitted, not guessed or read from a source asset. Keep the planar faces if visible RGB agrees; inspect newly exposed sides for rounded details, holes or noncuboid geometry and edit/report any contradictions. No dense stereo support is claimed. Do not use fit_visible_part unless that tool is actually available. Every execution restarts from this measured-dimension shape prior; apply any necessary code edit again. Do not claim hidden surfaces complete merely because the box is closed.'
    (output/'measurement_evidence.json').write_text(json.dumps(evidence,indent=2))
    return 'import bpy\nobj=bpy.data.objects["MeasuredObject"]\nfor face in obj.data.polygons: face.use_smooth=False\n',evidence
