"""Fixed-input, no-API observed-lighting calibration; never reads GT."""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
from geometry.rgb_appearance_balance import estimate,estimate_mesh_overlap

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--method',choices=['rgb-mvs','generated-mesh','materials','rgbd-lighting','rgbd-materials','rgbd-visibility'],default='rgb-mvs',help='rgbd-visibility adds measured-mesh self-shadowing; lighting candidates require held-camera validation')
p.add_argument('--spatial',action='store_true',help='Also fit bounded 4x4 illumination fields on generated-mesh overlaps, with separate surface-point holdout')
p.add_argument('--pair-balanced-spatial',action='store_true',help='Equalize each view pair using training sample counts; same holdout checks')
p.add_argument('--pair-guarded-spatial',action='store_true',help='Protect weak overlap bridges using training residuals; holdout remains unused during fitting')
p.add_argument('--holdout-views',type=int,nargs='+',help='Explicit disjoint material-fit validation camera IDs for frozen static fixtures')
p.add_argument('--chromaticity-only',action='store_true',help='Constant materials: fit RGB ratios independently of shadow brightness; preserve prior luminance and validate rendered hue')
p.add_argument('--capture-lighting',type=Path,help='Explicit image-bound static capture light calibration: fit material with HDR renders and censored saturated channels')
p.add_argument('--world-lighting',action='store_true',help='Keep controlled illumination direction in the initial world frame during held-object rotation; not light recovery')
p.add_argument('--achromatic-lighting',action='store_true',help='Explicit neutral-light prior for rotation calibration; preserve source chromaticity')
p.add_argument('--chromatic-lighting',action='store_true',help='Fit RGB directional illumination with a separate gauge per channel; rgbd-visibility only')
p.add_argument('--robot-shadows',action='store_true',help='Use synchronized known hand/finger CAD to model directional shadowing; rgbd-visibility only')
p.add_argument('--smooth-shading',action='store_true',help='Interpolate mesh vertex normals for diffuse lighting, retaining geometric visibility; rgbd-visibility only')
p.add_argument('--full-sphere-lighting',action='store_true',help='Allow lower-world-hemisphere environment directions as well as upper directions; same held-camera validation')
a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
if a.pair_balanced_spatial and not a.spatial:p.error('--pair-balanced-spatial requires --spatial')
if a.pair_guarded_spatial and not a.spatial:p.error('--pair-guarded-spatial requires --spatial')
if a.capture_lighting:
    if a.method!='materials' or a.chromaticity_only or a.world_lighting:p.error('--capture-lighting requires plain --method materials')
    from geometry.rgb_appearance_balance import fit_calibrated_materials
    r=fit_calibrated_materials(source,out,a.capture_lighting,a.holdout_views or (6,7))
    print(json.dumps({k:r[k] for k in ('candidate_accepted','training_before','training_after','heldout_before','heldout_after','accepted_materials')},indent=2));raise SystemExit(0)
if a.chromaticity_only and a.method!='materials':p.error('--chromaticity-only requires --method materials')
if a.chromatic_lighting and a.method!='rgbd-visibility':p.error('--chromatic-lighting requires rgbd-visibility')
if a.robot_shadows and a.method!='rgbd-visibility':p.error('--robot-shadows requires rgbd-visibility')
if a.smooth_shading and a.method!='rgbd-visibility':p.error('--smooth-shading requires rgbd-visibility')
if a.full_sphere_lighting and a.method!='rgbd-visibility':p.error('--full-sphere-lighting requires rgbd-visibility')
if a.method=='rgbd-visibility':
    from geometry.rgb_appearance_balance import estimate_visibility_lighting
    if json.loads((source/'metadata.json').read_text()).get('episode_status')!='completed':raise ValueError('Freeze source first')
    report=estimate_visibility_lighting(source/'inputs/cameras.json',source/'mesh.ply',out,chromatic=a.chromatic_lighting,robot_shadows=a.robot_shadows,smooth_shading=a.smooth_shading,full_sphere=a.full_sphere_lighting)
    print(json.dumps({k:report[k] for k in ('accepted','summary','scope')},indent=2));raise SystemExit(0)
if a.achromatic_lighting and a.method not in ('rgbd-materials','rgbd-lighting'):raise ValueError('Achromatic prior requires a rotation lighting method')
if a.method=='rgbd-materials':
    if a.spatial or a.world_lighting:raise ValueError('Rotation lighting uses its own observation model')
    from geometry.rgb_appearance_balance import fit_rotating_materials
    report=fit_rotating_materials(source,out,achromatic=a.achromatic_lighting)
    print(json.dumps({k:report[k] for k in ('candidate_accepted','geometry_unchanged','updates','rejected_updates')},indent=2));raise SystemExit(0)
if a.method=='rgbd-lighting':
    from geometry.rgb_appearance_balance import estimate_rotating_lighting
    if a.spatial or a.world_lighting:raise ValueError('Rotation lighting is a separate model')
    if json.loads((source/'metadata.json').read_text()).get('episode_status')!='completed':raise ValueError('Freeze source cycle first')
    out.mkdir(parents=True,exist_ok=False)
    report=estimate_rotating_lighting(source/'inputs/cameras.json',source/'mesh.ply',achromatic=a.achromatic_lighting)
    (out/'appearance_balance.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report.get(k) for k in ('accepted','reason','identified_rank','rotating_surface_points','summary')},indent=2))
    raise SystemExit(0)
if a.method=='materials':
    from geometry.rgb_appearance_balance import fit_constant_materials
    print(json.dumps(fit_constant_materials(source,out,world_lighting=a.world_lighting,holdout_ids=a.holdout_views,chromaticity_only=a.chromaticity_only),indent=2));raise SystemExit(0)
if a.world_lighting:raise ValueError('--world-lighting requires --method materials')
if a.spatial and a.method!='generated-mesh':raise ValueError('Spatial diagnostic currently requires generated-mesh mode')
if json.loads((source/'metadata.json').read_text()).get('episode_status')!='completed':raise ValueError('Freeze source cycle first')
calibration=source/'inputs/cameras.json';cal=json.loads(calibration.read_text())
out.mkdir(parents=True,exist_ok=False)
files=['scripts/calibrate_rgb_appearance.py','src/geometry/rgb_appearance_balance.py','src/geometry/rgb_mvs_constraints.py']
hashes={}
for relative in files:
    target=out/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    hashes[relative]=hashlib.sha256(target.read_bytes()).hexdigest()
(out/'source_sha256.json').write_text(json.dumps(hashes,indent=2))
report=(estimate_mesh_overlap(calibration,source/'mesh.ply',spatial=a.spatial,pair_balanced=a.pair_balanced_spatial,pair_guarded=a.pair_guarded_spatial) if a.method=='generated-mesh' else estimate(calibration,cal['_measurement_io']['mvs']))
(out/'appearance_balance.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'views':len(report['observations']),'edges':len(report['edges']),'unanchored':report['unanchored_view_indices'],
    'gain_range':[min(r['linear_rgb_gain'] for r in report['observations']),max(r['linear_rgb_gain'] for r in report['observations'])],
    'accepted_photometric_model':report['accepted_photometric_model'],
    'accepted_spatial_model':report.get('spatial_model',{}).get('accepted'),
    'log_error_before':report.get('median_pair_log_error_before'),'log_error_after':report.get('median_pair_log_error_after')}),flush=True)
