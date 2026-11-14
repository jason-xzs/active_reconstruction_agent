"""Replay one completed model cycle using frozen code and the same acquired RGB.

No robot motion, future frames, reference asset or geometric evaluation is used.
This is a development replay, not an autonomous full-episode result.
"""
from _bootstrap import ROOT
import argparse,asyncio,hashlib,json,os,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rounds',type=int,default=4);parser.add_argument('--frozen-child',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--seed-asset',type=Path,help='Restore an accepted scene.blend/mesh.ply whose geometry matches the calibrated input seed')
    parser.add_argument('--authored-appearance',action='store_true',help='Keep agent-authored materials instead of automatically reprojecting RGB; same observed image evidence')
    parser.add_argument('--recover-interrupted',action='store_true',help='Continue the latest verified retained checkpoint of an ended failed cycle; preserve its original failure')
    parser.add_argument('--rebuild-from-planes',action='store_true',help='Independent code/CSG hypothesis from the same RGB and measured plane constraints, without preloading the old mesh')
    parser.add_argument('--stereo-residual-feedback',action='store_true',help='Compare current generated first surfaces with the same acquired RGB stereo correspondences')
    parser.add_argument('--solid-tools',action='store_true',help='Expose checked metric prism/cylinder/Boolean helpers to generated scene code')
    parser.add_argument('--coordinate-guides',action='store_true',help='Diagnostic: show calibrated object axes beside unchanged clean RGB')
    parser.add_argument('--plane-guides',action='store_true',help='Diagnostic: show projected RGB-plane support beside unchanged clean RGB; projections do not certify visibility')
    parser.add_argument('--observation-inventory',action='store_true',help='Diagnostic: independently enumerate clean-RGB feature hypotheses before generation and audit every feature')
    parser.add_argument('--inventory-geometry',action='store_true',help='Diagnostic: check local generated-mesh planarity at RGB-localized relief features; requires an observation inventory')
    parser.add_argument('--mask-review',type=Path,help='Explicit completed foreground-mask review of this same RGB prefix')
    parser.add_argument('--mask-review-mvs',type=Path,help='Stereo directory rebound to that review without recomputing RGB/poses')
    a=parser.parse_args();source=a.source.resolve();output=a.output.resolve()
    recovery=None
    if a.recover_interrupted:
        from runtime.interrupted_model import recovery_checkpoint
        recovery=recovery_checkpoint(source)
        source_meta={'episode_status':'interrupted'}
    else:source_meta=json.loads((source/'metadata.json').read_text())
    if not 1<=a.rounds<=4:raise ValueError('Replay generation budget must be 1..4')
    if a.seed_asset and (a.recover_interrupted or a.rebuild_from_planes):raise ValueError('Asset continuation cannot also recover code or rebuild from planes')
    if bool(a.mask_review)!=bool(a.mask_review_mvs) or (a.mask_review and not a.rebuild_from_planes):
        raise ValueError('Mask revision requires both review paths and an independent plane/code rebuild')
    if not recovery and source_meta.get('episode_status')!='completed':raise ValueError('Source model cycle is not completed')
    if not a.frozen_child:
        output.mkdir(parents=True,exist_ok=False)
        from preflight_runner import snapshot_source
        command=[sys.executable,str(ROOT/'scripts/replay_model_cycle.py'),'--source',str(source),'--output',str(output),
            '--rounds',str(a.rounds),'--frozen-child']
        if a.rebuild_from_planes:command.append('--rebuild-from-planes')
        if a.recover_interrupted:command.append('--recover-interrupted')
        if a.stereo_residual_feedback:command.append('--stereo-residual-feedback')
        if a.solid_tools:command.append('--solid-tools')
        if a.coordinate_guides:command.append('--coordinate-guides')
        if a.plane_guides:command.append('--plane-guides')
        if a.observation_inventory:command.append('--observation-inventory')
        if a.inventory_geometry:command.append('--inventory-geometry')
        if a.mask_review:command+=['--mask-review',str(a.mask_review.resolve()),'--mask-review-mvs',str(a.mask_review_mvs.resolve())]
        code_root,command=snapshot_source(output,command)
        if a.seed_asset:command+=['--seed-asset',str(a.seed_asset.resolve())]
        if a.authored_appearance:command.append('--authored-appearance')
        return subprocess.run(command,cwd=code_root).returncode
    (output/'status.json').write_text(json.dumps({'state':'running','started_at':datetime.now(timezone.utc).isoformat(),'pid':os.getpid()}))
    try:
        if recovery:(output/'recovery.json').write_text(json.dumps(recovery,indent=2))
        shutil.copytree(source/'inputs',output/'inputs')
        if not a.rebuild_from_planes and (source/'geometry_verdicts.json').exists():
            shutil.copy2(source/'geometry_verdicts.json',output/'geometry_verdicts.json')
        calibration=json.loads((output/'inputs/cameras.json').read_text())
        if a.authored_appearance:
            calibration['appearance_mode']='authored'
            calibration['task_instruction']=calibration.get('task_instruction','')+' Author meaningful materials and locally correct erroneous old texture. RGB is visual evidence; this branch does not automatically project it over your authored materials. Use plausible material continuation for unseen patches, explicitly inferred. Preserve visible identity markings.'
        if a.mask_review:
            from sensing.reviewed_replay_inputs import apply_review
            revision=apply_review(calibration,output/'inputs',a.mask_review,a.mask_review_mvs)
            (output/'mask_revision.json').write_text(json.dumps(revision,indent=2))
        if a.solid_tools:calibration['solid_tools']=True
        if a.coordinate_guides:calibration['coordinate_guides']=True
        if a.plane_guides:calibration['plane_guides']=True
        if a.observation_inventory:calibration['observation_inventory']=True
        if a.inventory_geometry:
            if not calibration.get('observation_inventory'):raise ValueError('Local feature geometry checks require an observation inventory')
            calibration['inventory_geometry_diagnostics']=True
        if a.stereo_residual_feedback:
            io=calibration.get('_measurement_io',{})
            if not io.get('mvs'):raise ValueError('RGB residual replay requires recorded RGB measurement provenance')
            calibration['_rgb_surface_evidence']=io['mvs']
        if a.seed_asset:
            asset=a.seed_asset.resolve();seed='# Prior accepted scene is loaded; historical edit is context only.'
            expected=calibration.get('measurement_mesh',{}).get('sha256')
            if not expected or hashlib.sha256((asset/'mesh.ply').read_bytes()).hexdigest()!=expected:
                raise ValueError('Accepted asset must match the calibration measurement seed; no fitted pose alignment is allowed')
            from online_model_step import prepare_geometry_context
            seed,_=prepare_geometry_context(asset,output,calibration,'code',seed,asset/'mesh.ply')
            if not calibration.get('retained_scene'):raise ValueError('Accepted Blender scene is required')
        else:seed=(source/'scripts'/f"{recovery['selected_execution']}.py" if recovery else source/'accepted.py').read_text()
        continuation=bool(recovery) or source_meta.get('framework')=='Frozen VIGA model-cycle replay'
        if continuation and not a.rebuild_from_planes:
            # Continue exactly the prior static RGB prefix and accepted code.
            # Its earlier empty-scene bootstrap instruction no longer applies.
            calibration['task_instruction']=(
                'Continue the saved agent-authored code hypothesis using exactly the same acquired RGB and calibration. '
                'The prior code is a hypothesis, not truth. Audit localized clean-view silhouette disagreement and gray relief before accepting. '
                'Preserve actual cutouts supported by clean RGB while separating robot-occluded boundaries. '
                'No new observations or reference geometry are available. Keep hidden surfaces explicitly uncertain.')
        if a.rebuild_from_planes:
            from geometry.rgb_plane_evidence import inspect_planes
            io=calibration.pop('_measurement_io')
            evidence=inspect_planes(io['mvs'],calibration['views'])
            if not evidence['planes']:raise ValueError('No RGB plane hypotheses for this diagnostic')
            (output/'rgb_plane_hypotheses.json').write_text(json.dumps(evidence,indent=2))
            calibration['rgb_plane_hypotheses']=evidence
            calibration.pop('measurement_mesh',None);calibration.pop('_pending_part_fits',None)
            # The copied mesh is retained as input provenance but is not loaded
            # or shown as a geometry seed in this independent method branch.
            calibration['task_instruction']=(
                'Independent observed-plane/code reconstruction diagnostic. Start from an empty Blender scene; there is NO preloaded MeasuredObject. '
                'Build a clean, editable metric solid from the supplied calibrated RGB and RGB-correspondence plane hypotheses. '
                'If the images show manufactured planar regions, use a consistent procedural solid and exact boolean subtraction for visible openings/pockets, '
                'rather than deforming or overlaying the old noisy mesh. Preserve observed asymmetric outlines. '
                'Use the full plane equation and projected support region to identify each plane; a plane center coordinate along another axis is NOT a measured offset for that other surface. '
                'Support rectangles are statistical point extents, not object boundaries. Fit visible edges to the calibrated images; do not invent hidden thickness or declare unseen surfaces observed. '
                'A dark feature with ambiguous through-depth may be a recess; report that uncertainty. '
                'This branch uses explicit primitive/planarity priors, not dense measured geometry. Neither source assets nor evaluation geometry are available.')
            seed=None
        (output/'inputs/cameras.json').write_text(json.dumps(calibration,indent=2))
        from runtime.credentials import astra_key
        from policy.agent_gateway import AgentConfig
        from policy.viga_adapter import run_viga
        from viga_reconstruct import make_comparison
        cfg=AgentConfig.from_env('reconstruction')
        context={'mode':'frozen_model_cycle_replay','robot_motion_executed':False,
            'current_holding_tilt_deg':0,'current_holding_yaw_deg':0,'holding_yaw_supported':False,
            'acquisition_available':False,
            'instruction':'Build and correct the current asset using the supplied acquired images. No new physical images are available in this replay. Use semantic/shape/material priors for coherent completion and explicitly identify inferred parts; do not require every surface to be observed. Correct visible errors before proposing extra views. New RGB is justified only by consequential ambiguity that prevents a useful asset, not by a small unobserved contact patch.'}
        if recovery and not a.rebuild_from_planes:context['last_completed_source_feedback']=recovery['last_completed_feedback']
        feasibility=source/'reachable_views.json'
        if continuation and not recovery and not feasibility.exists():
            # Older static replay versions recorded the parent cycle but did
            # not copy its measured reachability table. Read that explicit
            # parent only; never infer a pose from evaluation artifacts.
            parent=Path(source_meta['source'])
            if json.loads((parent/'metadata.json').read_text()).get('episode_status')!='completed':
                raise ValueError('Replay parent cycle is incomplete')
            feasibility=parent/'reachable_views.json'
        if feasibility.exists():
            reachable=json.loads(feasibility.read_text())
            shutil.copy2(feasibility,output/'reachable_views.json')
            context['measured_robot_reachable_views']=reachable
            context['current_holding_tilt_deg']=reachable['holding_tilt_deg']
            context['current_holding_yaw_deg']=reachable.get('holding_yaw_deg',0)
        elif not a.seed_asset and any(v.get('phase')=='held' for v in calibration['views']):
            raise ValueError('Held-image replay requires saved current holding orientation')
        result=await_model(output,calibration,cfg,astra_key(),a.rounds,seed,context)
        make_comparison(output,calibration,result['latest_images'])
        shutil.copy2(output/'scripts'/f"{result['accepted_execution']}.py",output/'accepted.py')
        feedback=result['verifications'][-1];(output/'feedback.json').write_text(json.dumps(feedback,indent=2))
        (output/'metadata.json').write_text(json.dumps({'framework':'Frozen VIGA model-cycle replay','episode_status':'completed',
            'source':str(source),'model':cfg.model,'reasoning_effort':cfg.reasoning_effort,'api_calls':result['api_calls'],
            'seed_asset':str(a.seed_asset.resolve()) if a.seed_asset else None,
            'appearance_mode':calibration.get('appearance_mode'),
            'accepted_execution':result['accepted_execution'],
            'generator_round_budget':a.rounds,'cycle_stop_reason':result.get('cycle_stop_reason'),
            'geometry_strategy':'RGB_plane_constrained_code_hypothesis' if a.rebuild_from_planes else 'continue_RGB_code_hypothesis' if continuation else 'edit_previous_measured_seed',
            'continued_static_replay':continuation and not a.rebuild_from_planes,
            'initial_geometry':'empty_scene' if a.rebuild_from_planes else 'retained_verified_code' if continuation else 'measured_seed',
            'recovered_interrupted_cycle':bool(recovery),
            'recovery_source_execution':recovery['selected_execution'] if recovery and not a.rebuild_from_planes else None,
            'stereo_residual_feedback':bool(calibration.get('_rgb_surface_evidence')),
            'solid_tools':bool(calibration.get('solid_tools')),
            'coordinate_guides':bool(calibration.get('coordinate_guides')),
            'plane_guides':bool(calibration.get('plane_guides')),
            'observation_inventory':bool(calibration.get('observation_inventory')),
            'observation_inventory_role':'verification_only' if calibration.get('observation_inventory') else None,
            'inventory_geometry_diagnostics':bool(calibration.get('inventory_geometry_diagnostics')),
            'mask_review':calibration.get('mask_revision',{}).get('review'),
            'requested_options':{'stereo_residual_feedback':a.stereo_residual_feedback,'solid_tools':a.solid_tools,
                'coordinate_guides':a.coordinate_guides,
                'plane_guides':a.plane_guides,
                'observation_inventory':a.observation_inventory,
                'inventory_geometry_diagnostics':a.inventory_geometry,
                'mask_review':str(a.mask_review.resolve()) if a.mask_review else None},
            'visible_geometry_acceptable':feedback.get('visible_geometry_acceptable'),'complete':feedback.get('complete'),
            'independent_gray_review_enabled':calibration.get('independent_gray_review_enabled',False),
            'robot_motion_executed':False,'GT_read':False,'sensor_mode':'rgb' if all(not r.get('depth_npy') for r in calibration.get('color_observations',[])) else 'top_rgbd',
            'source_calibration_sha256':hashlib.sha256((source/'inputs/cameras.json').read_bytes()).hexdigest(),
            'scope':('Same acquired RGB and calibration; rebuild from an empty scene with RGB plane hypotheses, without inheriting source mesh or verifier feedback. '
                     'Original episode state is preserved; no robot rerun or GT for generation.' if a.rebuild_from_planes else
                     'Same interrupted cycle RGB and calibration; resume last verified retained code with new frozen modeling/verification code. '
                     'Original failure preserved; no robot rerun or GT for generation.' if recovery else
                     'Same completed cycle images and calibration; new frozen modeling/verification code. No reference evaluation or full robot rerun.')},indent=2))
        state={'state':'completed','finished_at':datetime.now(timezone.utc).isoformat(),'exit_code':0}
    except Exception as error:
        (output/'failure.json').write_text(json.dumps({'error_type':type(error).__name__}))
        state={'state':'failed','finished_at':datetime.now(timezone.utc).isoformat(),'exit_code':2}
        print('Replay failed: '+type(error).__name__,flush=True)
        raise
    finally:
        if 'state' in locals():(output/'status.json').write_text(json.dumps(state,indent=2))
    return 0


def await_model(output,calibration,cfg,key,rounds,seed,context):
    from policy.viga_adapter import run_viga
    return asyncio.run(run_viga(output,calibration,key=key,
        endpoint=os.getenv('GPT6_ASTRA_BASE_URL','https://ai2robcowork.site/openai/v1'),
        model=cfg.model,reasoning_effort=cfg.reasoning_effort,rounds=rounds,seed_code=seed,online_context=context))


if __name__=='__main__':raise SystemExit(main())
