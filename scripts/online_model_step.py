"""Bounded VIGA edit/render/verify rounds from observations available NOW."""
from _bootstrap import ROOT
import argparse,asyncio,hashlib,json,os,shutil
from pathlib import Path
from runtime.credentials import astra_key
from policy.agent_gateway import AgentConfig
from sensing.viga_observations import prepare_views
from policy.viga_adapter import run_viga,configure_appearance
from viga_reconstruct import make_comparison


def measured_update(source,output,round_id):
    """Deterministic RGB-D backend; the robot action agent still plans views.

    A deliberately explicit comparison to semantic code generation. It never
    claims semantic parts, complete coverage or independent quality acceptance.
    """
    import numpy as np
    from reconstruction import load_observations
    from geometry.measurement_geometry import fuse_measured_depth
    from fit_rgb_part import export_measured_asset
    records=load_observations(source/'observations.jsonl')
    if not records or any(r.get('sensor_mode')!='rgbd' for r in records):raise ValueError('Numeric backend requires declared RGB-D observations')
    mesh,points,colors,evidence=fuse_measured_depth(records,voxel=.00075)
    mesh.export(output/'mesh.ply');np.savez_compressed(output/'measurement_points.npz',xyz=points,rgb=colors)
    evidence.update(API_calls=0,source=str(source),acquisition_cutoff_step=max(r['step'] for r in records))
    (output/'measurement_evidence.json').write_text(json.dumps(evidence,indent=2))
    export_measured_asset(source,output)
    cal=json.loads((output/'inputs/cameras.json').read_text())
    cal['renderer_label']='Measured RGB-D'
    make_comparison(output,cal,[str(output/'renders'/f"view_{v['id']}.png") for v in cal['views']])
    shutil.copy2(output/'model.py',output/'accepted.py')
    feedback={'complete':False,'visible_geometry_acceptable':None,'requires_new_observation':True,
        'completion_assessment':{'next_action':'acquire','reason':'Measured surface updated; unobserved surfaces and semantic parts remain uncertified.'},
        'backend':'measured_RGBD_no_model_API','measurement':evidence,
        'next_view':{'target_region':'any','reason':'Inspect an unobserved object-relative direction with overlapping registered surfaces. Turn the holder to expose initial table-facing surfaces; preserve registration with small overlapping motions. Contact areas may require another grasp.'},
        'geometry_representation':'Dense measured mesh, not a validated part-structured program',
        'appearance':'Observed RGB includes lighting; do not interpret shadows as intrinsic dark material.'}
    support=evidence.get('observed_normal_support',{})
    from motion.view_evidence import rear_view_summary
    feedback['acquisition_directions']=rear_view_summary(records)
    if feedback['acquisition_directions']['direct_initial_negative_z_views']<2 or support.get('initial_negative_z_samples',0)<20:
        feedback['next_view'].update(target_region='initial_minus_z',
            reason='Fewer than two distinct registered directions directly face initial -Z, or measured samples provide almost no support there. A grazing photo does not retire this acquisition goal. Seek a continuously observed holding turn; the existing observer pose may already expose the missing side after the object turns. Check actual new surfaces and gripper occlusion afterward. This is an exploration heuristic, not GT coverage or a quality pass.')
    (output/'feedback.json').write_text(json.dumps(feedback,indent=2))
    metadata=json.loads((output/'metadata.json').read_text());metadata.update(mode='online',round=round_id,
        framework='Measured_RGBD_backend_with_agent_actions',geometry_backend='rgbd-mesh',modeling_api_calls=0,
        reconstruction_backend='Measured RGB-D (causal online update)',
        visible_geometry_acceptable=None,quality_status='requires_independent_review')
    (output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    return 0


def initialize_measured_appearance(source,output,calibration):
    """Seed appearance once from causal photos; subsequent edits own materials."""
    from fit_rgb_part import export_measured_asset
    initialized=output/'initial_observed_asset';initialized.mkdir(exist_ok=False)
    shutil.copy2(output/'inputs/measurement_mesh.ply',initialized/'mesh.ply')
    export_measured_asset(source,initialized)
    scene=initialized/'scene.blend';destination=output/'inputs/prior_scene.blend'
    shutil.copy2(scene,destination)
    calibration['retained_scene']=dict(filename=destination.name,
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        source='One-time measured RGB-D surface with acquired-photo texture; no prior generated asset or GT')
    calibration['previous_code_is_context']=True
    calibration['initial_appearance']=dict(mode='observed_rgb_once',GT_read=False,API_calls=0,
        overwrite_after_edit=False,source_observations_sha256=hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest(),
        texture_report=str(initialized/'texture_report.json'),
        scope='Recorded radiance, including lighting. No recovered intrinsic albedo, hidden texture or complete coverage claim.')
    calibration['task_instruction']+=' The initial measured surface already carries a packed texture from the acquired photos. Preserve supported markings and fur; edit this texture/material locally. It is initial state only: no automatic RGB projection will overwrite later authored edits. Unobserved regions remain unresolved.'


def prepare_geometry_context(source,output,calibration,backend,previous_code,previous_mesh=None):
    """Refresh measured evidence without erasing the retained program context."""
    if backend not in ('code','rgb-mvs','rgb-code','rgbd-mesh'):raise ValueError('Unknown reconstruction geometry backend')
    # The accepted .blend is the asset state; the script alone may depend on
    # previous mesh edits and PLY cannot carry UVs/materials/object hierarchy.
    retained=False
    if previous_code is not None and previous_mesh is not None:
        scene=Path(previous_mesh).parent/'scene.blend'
        # Older compaction profiles kept only the latest root .blend. Reuse
        # it only when both history and the exported geometry identify it.
        history_file=Path(source)/'online_history.json'
        if not scene.is_file() and history_file.is_file():
            history=json.loads(history_file.read_text());root_mesh=Path(source)/'mesh.ply'
            if (history and (Path(source)/history[-1]['model_dir']).resolve()==Path(previous_mesh).parent.resolve()
                    and root_mesh.is_file() and Path(previous_mesh).is_file()
                    and hashlib.sha256(root_mesh.read_bytes()).digest()==hashlib.sha256(Path(previous_mesh).read_bytes()).digest()):
                scene=Path(source)/'scene.blend'
        if scene.is_file():
            destination=output/'inputs/prior_scene.blend';shutil.copy2(scene,destination)
            calibration['retained_scene']={'filename':destination.name,
                'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
                'source':'Previous accepted Blender asset, including geometry, UVs, materials and object transforms'}
            calibration['previous_code_is_context']=True;retained=True
            if (Path(previous_mesh).parent/'appearance_anchors').is_dir():
                calibration['_appearance_anchor_source']=str(Path(previous_mesh).parent/'appearance_anchors')
            calibration['task_instruction']=calibration.get('task_instruction','')+' Each execution loads the previous ACCEPTED Blender asset, with its object names, transforms, UVs and materials. Previous code is historical context; do not execute it again. Write an edit program relative to the latest accepted checkpoint. Inspect current renders and existing objects before changing them.'
        else:calibration['retained_scene_status']='legacy_checkpoint_unavailable; Blender material state cannot be restored'
    if backend=='code':
        observations=Path(source)/'observations.jsonl'
        records=[json.loads(line) for line in observations.read_text().splitlines() if line.strip()] if observations.is_file() else []
        previous_feedback=Path(previous_mesh).parent/'feedback.json' if previous_mesh is not None else None
        feedback=json.loads(previous_feedback.read_text()) if previous_feedback is not None and previous_feedback.is_file() else {}
        geometry_edit_allowed=feedback.get('next_edit_contract',{}).get('stage')!='appearance'
        if retained and not geometry_edit_allowed:
            calibration['numeric_surface_edit']={'status':'skipped_for_appearance','reason':'Current appearance edit contract freezes accepted geometry.'}
        if retained and geometry_edit_allowed and records and all(r.get('sensor_mode')=='rgbd' for r in records) and os.getenv('RGBD_LOCAL_SURFACE_EDIT','1')=='1':
            # Refine the retained scene before semantic code editing. Keep the
            # original accepted checkpoint for rollback. No GT or paid call.
            from fit_rgb_part import fit_measured_scene
            import subprocess
            candidate=output.parent/(output.name+'_depth_edit')
            try:
                report=fit_measured_scene(Path(previous_mesh).parent,candidate,Path(source))
                calibration['numeric_surface_edit']={**report,'directory':str(candidate)}
                if report['candidate_accepted']:
                    destination=output/'inputs/prior_scene.blend';shutil.copy2(candidate/'scene.blend',destination)
                    calibration['retained_scene']['sha256']=hashlib.sha256(destination.read_bytes()).hexdigest()
                    calibration['retained_scene']['source']='Measured XYZ correction; numerical holdout passed, full asset review still required'
                    calibration['task_instruction']+=' The current checkpoint already contains the reported bounded camera-depth XYZ correction. Do not apply it twice. Inspect geometry and materials; missing topology/unobserved regions remain unresolved.'
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
                calibration['numeric_surface_edit']={'status':'declined','reason':str(error)[:400],'quality_pass':False}
        return previous_code,None
    from geometry.measurement_geometry import prepare_measurement_seed,prepare_depth_seed
    measured,measurement=(prepare_depth_seed(source,output,calibration) if backend=='rgbd-mesh' else
        prepare_measurement_seed(source,output,calibration,code_only=backend=='rgb-code'))
    mesh_backend=backend in ('rgb-mvs','rgbd-mesh')
    calibration['previous_code_is_context']=retained or (mesh_backend and previous_code is not None)
    if mesh_backend and previous_code is not None:
        if previous_mesh is None or not Path(previous_mesh).is_file():
            raise ValueError('Measured-mesh continuation requires the retained accepted mesh')
        seed=output/'inputs/measurement_mesh.ply'
        shutil.copy2(seed,output/'inputs/measurement_candidate.ply')
        shutil.copy2(previous_mesh,seed)
        calibration['fresh_measurement_candidate']={**calibration['measurement_mesh'],'filename':'measurement_candidate.ply'}
        calibration['measurement_mesh']={key:value for key,value in calibration['measurement_mesh'].items()
            if key not in ('vertices','faces','rgb_surface_support','measurement_update_retained_previous')}
        calibration['measurement_mesh'].update(sha256=hashlib.sha256(seed.read_bytes()).hexdigest(),
            source='Previous accepted mesh; new measurement candidate retained separately. Current RGB support is recomputed after rendering.')
        instruction=calibration.get('task_instruction','')
        instruction=instruction.replace('Every execution restarts from this measured-dimension shape prior; apply any necessary code edit again.','')
        instruction=instruction.replace('Every execution starts from the CURRENT measurement seed. Previous code is an edit recipe, not an additional mesh to import.','')
        calibration['task_instruction']=instruction+' The preloaded object now contains the PREVIOUS ACCEPTED edits. Prior code is context only: do not repeat its offsets or booleans. Each new execution starts from the latest accepted scene when available, otherwise this retained mesh and must contain only the proposed changes relative to it.'
    if retained:
        calibration['task_instruction']+=' The retained Blender scene takes precedence over a measurement mesh. New measurements are evidence, not a replacement for the accepted textured asset.'
    if calibration.get('fresh_measurement_candidate'):
        calibration['task_instruction']+=' Call load_measurement_candidate() only when needed to import the new observed mesh as ObservedSurfaceCandidate. Use its supported vertices for a local replacement or deformation, then remove any unused candidate object before finishing; imported geometry is included in the output. Preserve previously verified regions and materials. Every edit is rendered and checked.'
        if backend=='rgbd-mesh':
            calibration['task_instruction']+=' For ONE mesh, propose_fresh_measured_completion can stage an explicitly requested, checked completion from that freshly fused measured surface while retaining nearby previous appearance. In contrast, propose_measured_completion starts from the OLD accepted mesh; more photographs alone do not add surfaces to that old geometry. Compare the numerical reports and current photos before adopting either. These tools are not available for a multi-part assembly.'
    calibration['texture_quality']=os.getenv('RGB_MVS_TEXTURE','adaptive_clean')
    initial_appearance=os.getenv('RGBD_INITIAL_APPEARANCE','none')
    if initial_appearance not in ('none','observed_rgb'):raise ValueError('Unknown RGB-D initial appearance mode')
    if backend=='rgbd-mesh' and previous_code is None and initial_appearance=='observed_rgb' and calibration.get('appearance_mode')=='authored':
        initialize_measured_appearance(source,output,calibration)
    return (measured if mesh_backend and previous_code is None else previous_code),measurement


def main():
    # Long code generations can exceed the gateway's non-stream idle timeout.
    # Consume only the terminal SSE response; partial code is never executed.
    os.environ.setdefault('VIGA_RESPONSE_STREAM','1')
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--round',type=int,required=True);p.add_argument('--object',required=True);p.add_argument('--seed-code',type=Path)
    p.add_argument('--frozen-episode',action='store_true',help='Continue from saved images of an ended episode; no new robot acquisition is available')
    p.add_argument('--part-audit',action='store_true',help='Independent acquired-image feature inventory; every feature must be checked by the verifier')
    p.add_argument('--measured-partition',action='store_true',help='Experimental editable-part grouping on a measured RGB-D seed; no source CAD identities or counts')
    p.add_argument('--component-hypotheses',action='store_true',help='Allow explicitly inferred editable regions at visually ambiguous manufacturing interfaces; physical part verification remains separate')
    a=p.parse_args();a.source=a.source.resolve();a.output=a.output.resolve()
    if a.component_hypotheses and not a.measured_partition:p.error('--component-hypotheses requires --measured-partition')
    if a.seed_code:a.seed_code=a.seed_code.resolve()
    a.output.mkdir(parents=True,exist_ok=True)
    code_files=['scripts/online_model_step.py','scripts/reconstruct_rgb_mvs.py','scripts/freeze_rgb_observations.py','scripts/stabilize_rgb_reference_poses.py',
        'scripts/blender_viga_render.py','scripts/blender_observed_texture.py','src/geometry/measurement_geometry.py','src/geometry/projective_depth.py','src/sensing/measured_depth.py','src/geometry/rgb_cuboid_fit.py','src/geometry/rgb_shape_hypothesis.py','src/geometry/cuboid_measurement_seed.py',
        'src/geometry/rgb_visual_hull.py','src/geometry/rgb_mvs_constraints.py','src/geometry/rgb_view_selection.py','src/geometry/rgb_poisson_geometry.py','src/geometry/rgb_surface_selection.py','src/sensing/clean_reference_selection.py','src/sensing/mask_corrections.py','src/motion/reachable_views.py',
        'src/motion/view_evidence.py','src/motion/view_ranking.py','src/runtime/request_budget.py','src/policy/verification_evidence.py','src/policy/grouping_feedback.py','src/policy/visual_context.py','src/policy/independent_geometry_review.py','src/policy/part_repair_tool.py','src/geometry/rgb_part_fit.py','scripts/fit_rgb_part.py','src/policy/viga_adapter.py','src/sensing/viga_observations.py','src/policy/online_generation.py','src/geometry/model_ray_visibility.py','src/geometry/robot_visibility.py','src/policy/geometry_feedback.py','src/geometry/rgb_mesh_boundary.py','src/geometry/rgb_plane_evidence.py',
        'src/geometry/rgb_surface_residual.py','src/geometry/silhouette_evidence.py','src/runtime/response_stream.py','src/geometry/coordinate_guides.py','src/geometry/local_surface.py','src/geometry/rgb_texture_selection.py','scripts/blender_solid_tools.py','scripts/blender_surface_atlas.py']
    code_files.extend(['src/policy/observation_inventory.py','src/policy/depth_completion_tool.py',
                       'src/geometry/feature_membership.py','src/geometry/rgb_appearance_balance.py',
                       'src/policy/observed_texture_plan.py','src/geometry/texture_sampling.py',
                       'src/geometry/metric_texture_atlas.py','src/geometry/local_boundary_caps.py',
                       'src/geometry/appearance_regression.py','src/policy/edit_diagnostics.py','src/policy/measured_plane_tool.py',
                       'src/policy/measured_planar_tool.py','src/geometry/measured_planar_edit.py',
                       'src/policy/measured_cylinder_tool.py','src/geometry/measured_cylinder.py',
                       'src/policy/acquired_image_tool.py','src/geometry/texture_graphcut.py','scripts/optimize_texture_labels.py'])
    code_files.extend(['src/geometry/local_edit_evidence.py','src/policy/local_edit_tool.py','src/geometry/completion_diagnostics.py',
                       'src/policy/appearance_pair_tool.py','scripts/blender_render_acquired_view.py',
                       'src/policy/online_edit_views.py','src/motion/edit_conditioned_views.py','src/motion/edit_decision.py'])
    code_files.extend(['src/geometry/native_photo_patch.py','scripts/blender_native_photo_patch.py',
                       'src/geometry/retained_texture_atlas.py'])
    code_snapshot=a.output/'source_snapshot';code_snapshot.mkdir(exist_ok=True)
    hashes={}
    for relative in code_files:
        path=ROOT/relative;data=path.read_bytes();hashes[relative]=hashlib.sha256(data).hexdigest()
        target=code_snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    (a.output/'source_sha256.json').write_text(json.dumps(hashes,indent=2))
    try:
        if os.getenv('RGBD_NUMERIC_ONLY','0')=='1':
            if os.getenv('RECONSTRUCTION_GEOMETRY')!='rgbd-mesh':raise ValueError('RGBD_NUMERIC_ONLY requires rgbd-mesh backend')
            return measured_update(a.source,a.output,a.round)
        calibration=prepare_views(a.source,a.output,count=8,allow_static_workspace=a.frozen_episode)
        calibration['novel_geometry_audit']=os.getenv('RGBD_FULL_SHAPE_REVIEW','0')=='1'
        calibration['experimental_local_C2']=os.getenv('EXPERIMENTAL_LOCAL_C2','0')=='1'
        if a.part_audit:calibration['observation_inventory']=True
        if a.seed_code and (a.seed_code.parent/'observation_inventory.json').exists():
            calibration['_observation_inventory_source']=str(a.seed_code.parent/'observation_inventory.json')
        configure_appearance(calibration)
        backend=os.getenv('RECONSTRUCTION_GEOMETRY','code')
        if backend not in ('code','rgb-mvs','rgb-code','rgbd-mesh'):raise ValueError('Unknown reconstruction geometry backend')
        if a.measured_partition and backend!='rgbd-mesh':raise ValueError('Measured partition requires rgbd-mesh backend')
        if backend=='rgb-code' and os.getenv('RGB_CODE_COORDINATE_GUIDES','0')=='1':
            calibration['coordinate_guides']=True
        seed_code=a.seed_code.read_text() if a.seed_code else None
        seed_code,measurement=prepare_geometry_context(a.source,a.output,calibration,backend,seed_code,
            a.seed_code.parent/'mesh.ply' if a.seed_code else None)
        if calibration['experimental_local_C2']:
            calibration['task_instruction'] += (
                ' EXPERIMENTAL LOCAL C2: when a current photographed interior shape mismatch could be explained by a '
                'bounded smooth displacement, first declare that operation with plan_local_depth_edit using measured '
                'object-frame samples from the acquired images. Use its evidence/fit decision before changing that region. '
                'If it returns acquire, retain the hypothesis and explain its ambiguity to the next-view planner; '
                'the physical planner can score feasible views on the current mesh without future pixels. '
                'Do not force this operator onto texture errors, missing topology or ambiguous physical part boundaries. '
                'A retain_then_verify result supports no consequential displacement, not a full-asset pass. '
                'An acquire/revise_operation result cannot be executed as an edit. Other unresolved checks remain active.')
        if a.measured_partition:
            calibration['task_instruction'] += (
                ' PRIMARY TASK: preserve the measured outer surface and create independently editable component hypotheses. '
                'Use acquired images and the measured mesh to identify actual component boundaries, seams and contacts. '
                'A visible face, hole, rib or planar feature is not automatically a separate physical component. '
                'Partition existing supported geometry into named objects where boundaries are supported; do not replace the '
                'measured assembly with loosely positioned boxes, rails or legs. Keep ambiguous groups together and report '
                'uncertainty rather than inventing a component count. Keep all supported geometry, use stable object names, '
                'and keep inferred hidden surfaces separate from measured surfaces. Correct geometry matters even if '
                'the component partition remains unresolved. The source CAD, source part count and evaluation are unavailable.')
            calibration['measured_partition_requested']=True
            if a.component_hypotheses:
                calibration['task_instruction']=calibration['task_instruction'].replace(
                    'Keep ambiguous groups together and report uncertainty rather than inventing a component count.',
                    'Create separately editable observed-feature regions when geometric transitions support a stable local boundary, even if the manufacturing interface is hidden. Mark these explicitly as editable-region hypotheses, never verified physical parts. Preserve the assembly parent and report uncertain boundary placement; do not invent a target component count.')
                calibration['component_hypotheses_requested']=True
        (a.output/'inputs/cameras.json').write_text(json.dumps(calibration,indent=2))
        context={'mode':'online','round':a.round,'object':a.object,
                 'instruction':'Build/update an object-specific Blender program from all retained acquired images. Keep earlier visible parts even when the gripper currently occludes them. Use semantic/geometric priors to propose plausible hidden shape when useful, explicitly identifying inferred regions and ambiguity; do not report inferred detail as measured accuracy. Request extra images for consequential ambiguity. Previous code is context: inspect the CURRENT seed before reapplying edits already baked into it. A real robot will execute your next_view request after verification.'}
        if a.frozen_episode:
            context['mode']='frozen_model_cycle_replay'
            context['instruction']=context['instruction'].replace('A real robot will execute your next_view request after verification.','This robot episode has ended. Edit only from the supplied frozen observations. New views may be proposed but cannot be acquired during this recovery; report unresolved evidence explicitly.')
        action_file=a.source/'actions.json'
        actions=json.loads(action_file.read_text()) if action_file.exists() else []
        achieved=[r for r in actions if r.get('tool')=='reorientation_finished']
        context['current_holding_tilt_deg']=achieved[-1]['tilt_deg'] if achieved else 0
        context['current_holding_yaw_deg']=achieved[-1].get('holding_yaw_deg',0) if achieved else 0
        capabilities=a.source/'capabilities.json'
        context['holding_yaw_supported']=json.loads(capabilities.read_text()).get('holding_yaw_supported',False) if capabilities.exists() else False
        context['holding_control']='Left hand may turn a contact-held object; request next_view.holding_tilt_deg. Right arm retreats first; no object pose writes.'
        if capabilities.exists():
            declared=json.loads(capabilities.read_text())
            if declared.get('sensor_protocol'):
                context['sensor_protocol']=declared['sensor_protocol']
                context['holding_control']=declared['holding_control']
        from motion.reachable_views import reachable_views
        feasibility=reachable_views(a.source)
        if feasibility:
            context['measured_robot_reachable_views']=feasibility
            (a.output/'reachable_views.json').write_text(json.dumps(feasibility,indent=2))
        if a.seed_code and (a.seed_code.parent/'feedback.json').exists():
            context['previous_model_feedback']=json.loads((a.seed_code.parent/'feedback.json').read_text())
        if a.seed_code and (a.seed_code.parent/'geometry_verdicts.json').exists():
            shutil.copy2(a.seed_code.parent/'geometry_verdicts.json',a.output/'geometry_verdicts.json')
        config=AgentConfig.from_env('reconstruction')
        generator_rounds=int(os.getenv('ONLINE_MODEL_GENERATOR_ROUNDS','2'))
        if not 1<=generator_rounds<=4:raise ValueError('Online geometry update budget must be 1..4')
        result=asyncio.run(run_viga(a.output,calibration,key=astra_key(),endpoint=os.getenv('GPT6_ASTRA_BASE_URL','https://ai2robcowork.site/openai/v1'),
             model=config.model,reasoning_effort=config.reasoning_effort,
             rounds=generator_rounds,seed_code=seed_code,online_context=context))
        make_comparison(a.output,calibration,result['latest_images'])
        accepted=result['accepted_execution'];shutil.copy2(a.output/'scripts'/f'{accepted}.py',a.output/'accepted.py')
        feedback=result['verifications'][-1]
        if feedback.get('complete') and feedback.get('visible_geometry_acceptable') is not True:
            feedback=dict(feedback,complete=False,completion_rejection='Visible geometry must be accepted before completeness can be claimed.')
        (a.output/'feedback.json').write_text(json.dumps(feedback,ensure_ascii=False,indent=2))
        if result.get('accepted_pending_part_fits') and feedback.get('visible_geometry_acceptable') is True:
            from policy.part_repair_tool import publish_parts
            publish_parts(a.source,result['accepted_pending_part_fits'],calibration['_measurement_io']['cutoff'])
        part_events=[json.loads(line) for path in (a.output/'part_repairs').glob('request_*/perception_api.jsonl')
            for line in path.read_text().splitlines() if line.strip()]
        (a.output/'metadata.json').write_text(json.dumps({'framework':'VIGA','model':config.model,'reasoning_effort':config.reasoning_effort,'mode':context['mode'],
            'new_robot_episode':False,'verifier_extra_inspections':int(os.getenv('VIGA_VERIFIER_EXTRA_INSPECTIONS','2')),
            'response_stream':os.getenv('VIGA_RESPONSE_STREAM')=='1','part_audit':a.part_audit,
            'round':a.round,'geometry_backend':backend,'measurement':measurement,'agent_calls':result['api_calls']+len(part_events),
            'appearance_mode':calibration['appearance_mode'],'appearance_contract':calibration['appearance_contract'],
            'coordinate_guides':bool(calibration.get('coordinate_guides')),
            'modeling_api_calls':result['api_calls'],'part_grounding_api_calls':len(part_events),
            'generation_attempts':result['generation_attempts'],
            'cycle_stop_reason':result.get('cycle_stop_reason'),
            'measured_partition_requested':a.measured_partition,
            'grouping_review':feedback.get('grouping_review'),
            'accepted_execution':accepted,'view_count':len(calibration['views']),
            'generator_round_budget':generator_rounds,'visible_geometry_acceptable':feedback.get('visible_geometry_acceptable'),
            'quality_status':'visible_mismatch' if feedback.get('visible_geometry_acceptable') is False else 'requires_independent_review',
            'episode_status':'completed','gt_mesh_read':False},indent=2))
        return 0
    except Exception as e:
        import traceback
        # Source locations are actionable without logging API bodies, keys or
        # stack locals. A bare exception class hid the fusion failure site.
        locations=[{'file':str(Path(frame.filename).relative_to(ROOT)),
            'line':frame.lineno,'function':frame.name}
            for frame in traceback.extract_tb(e.__traceback__)
            if Path(frame.filename).is_relative_to(ROOT)]
        failure={'error_type':type(e).__name__,'source_locations':locations}
        from runtime.request_budget import BudgetExceeded
        if isinstance(e,BudgetExceeded):
            reason=str(e).removeprefix('Paid request blocked: ')
            if reason in ('offline_reconstruction_mode','attempts_limit','reported_tokens_limit','unknown_responses_limit',
                          'forecast_token_limit','request_image_limit','request_text_limit'):
                failure['budget_reason']=reason
        (a.output/'failure.json').write_text(json.dumps(failure,indent=2))
        print(f'[model-step] failed: {type(e).__name__}',flush=True);return 2

if __name__=='__main__':raise SystemExit(main())
