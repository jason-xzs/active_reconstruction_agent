"""Codex CLI inspection/edit row on frozen, observation-estimated RGB-D inputs."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,shutil
from pathlib import Path
from harness.codex_agent import CodexHarnessAgent
from harness.uncalibrated_workspace import UncalibratedWorkspace,PYTHON,BLENDER


def single_pass(agent,workspace,out,task):
    """One code decision from the same initial evidence; no execution feedback."""
    import base64
    from harness.account_vision import account_json
    from harness.workflows import context
    packet=workspace.handle('inspect_asset',{},agent)
    images=[]
    for i,encoded in enumerate(packet.pop('_images')):
        path=out/f'initial_review_{i:02d}.png';path.write_bytes(base64.b64decode(encoded));images.append(path)
    schema=dict(type='object',properties=dict(edit=dict(type='boolean'),code=dict(type='string'),
        reason=dict(type='string'),remaining_defects=dict(type='array',items=dict(type='string'))),
        required=['edit','code','reason','remaining_defects'],additionalProperties=False)
    prompt=('You are the single-pass measured-surface editing baseline. '+task+'. '
        'You get one decision and no execution feedback or retries. Inspect the source/render evidence and the current mesh object descriptions. '
        'If supported, return top-level Blender Python using bpy/numpy/mathutils to edit the loaded scene. '
        'Do not load, export or recreate the scene; the host executes and exports your code. '
        'Existing color is stored in vertex colors. Use only the named existing objects and available mesh coordinates. '
        'Do not invent measurements or hidden parts. You may retain the initial mesh by setting edit=false and code="". '
        'Report defects honestly. There are no extra source images or reference geometry supplied.\n'
        +json.dumps(dict(initial_asset=packet,operating_workflows=context('reconstruction'),
            prior_execution_examples=agent.memory.prior_examples())))
    answer=account_json(out/'single_pass','decision',prompt,images,schema,agent.config)
    if answer['edit']:
        workspace.handle('edit_asset',dict(code=answer['code'],reason=answer['reason'],stage='geometry'),agent)
    (out/'single_pass_result.json').write_text(json.dumps(dict(**answer,
        model_decisions=1,execution_feedback_to_model=False,initial_review_images=len(images),
        full_asset_accepted=None),indent=2))
    # These are pre-execution predictions; do not label them post-edit review.
    return answer


def main():
    p=argparse.ArgumentParser();p.add_argument('--asset',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-episode',type=Path,help='Explicit offline continuation after verified physical robot acquisition; not a fixed-fixture trial')
    p.add_argument('--focus',choices=('geometry','components','component_completion','part_construction','contamination','candidate_selection'),default='geometry')
    p.add_argument('--review-view',type=int,action='append',default=[],help='Explicit targeted debugging hints; retained in metadata, not an autonomous benchmark')
    p.add_argument('--memory-mode',choices=('off','frozen'),default='off',help='Fixed benchmarks default to no learned examples; shipped engineering fixes always remain enabled')
    p.add_argument('--mode',choices=('iterative','single-pass'),default='iterative')
    p.add_argument('--part-plan',type=Path,help='Recorded generator plan made from these source photos before seeing mesh groups; development construction test only')
    p.add_argument('--prior-asset',type=Path,action='append',default=[],help='Retained prior export for an explicitly labelled offline recovery; same observed input manifest required')
    p.add_argument('--experience-library',type=Path,default=ROOT/'outputs/_control/experience_library')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    from harness.authentication import authentication_mode
    if authentication_mode()=='api-key':os.environ.setdefault('GPT6_ASTRA_BASE_URL','https://ai2robcowork.site/openai/v1')
    os.environ['HARNESS_EXPERIENCE_LIBRARY']='' if a.memory_mode=='off' else str(a.experience_library.resolve())
    from sensing.uncalibrated_input import load_pose_free
    inputs=load_pose_free(a.inputs);report=json.loads((a.asset/'report.json').read_text())
    episode=None
    if a.source_episode:
        episode=a.source_episode.resolve()
        if not json.loads((episode/'robot_exit.json').read_text())['process_wait_completed']:raise ValueError('Robot episode is still active')
        if not json.loads((episode/'evaluation/grasp_diagnostic.json').read_text())['grasp_lift_observed']:raise ValueError('Cannot claim held acquisition from an unverified physical grasp')
        if (episode/'unknown_workspace/inputs.json').read_bytes()!=a.inputs.read_bytes():raise ValueError('Continuation changed acquired evidence')
    if report['camera_extrinsics_supplied'] or not report['input_preprocessing_verified']:
        raise ValueError('Expected observation-estimated pose provenance')
    if hashlib.sha256(a.inputs.read_bytes()).hexdigest()!=report['input_manifest_sha256']:
        raise ValueError('Sensor inputs differ from the starting surface inputs')
    workspace=UncalibratedWorkspace(out,None,max_versions=4,fixed_input=True)
    workspace.records=inputs['records'];(workspace.root/'inputs.json').write_bytes(a.inputs.read_bytes())
    seed=workspace.root/'starting_asset';shutil.copytree(a.asset,seed)
    (seed/'source_inputs.json').write_bytes(a.inputs.read_bytes())
    command=[BLENDER,'--background','--factory-startup','--threads','4','--python',str(ROOT/'scripts/blender_unknown_asset.py'),'--','--directory',str(seed)]
    grouped=(seed/'partition.json').exists() and (seed/'scene.blend').exists()
    if grouped:command+=['--previous',str(seed)]
    workspace.run(command,seed/'blender.log')
    if grouped:
        package=workspace.root/'starting_group_inputs'
        workspace.run([PYTHON,str(ROOT/'scripts/prepare_estimated_pose_package.py'),'--asset',str(seed),
            '--output',str(package),'--native-inputs',str(workspace.root/'inputs.json')],seed/'prepare_component_review.log')
        workspace.run([PYTHON,str(ROOT/'scripts/package_semantic_part_review.py'),'--partition',str(seed),
            '--inputs',str(package),'--output',str(seed/'component_review')],seed/'component_review.log')
    workspace.run([PYTHON,str(ROOT/'scripts/inspect_unknown_asset.py'),'--asset',str(seed)],seed/'inspect.log')
    workspace.latest=seed
    for i,prior in enumerate(a.prior_asset):
        old=json.loads((prior/'report.json').read_text())
        if old['input_manifest_sha256']!=report['input_manifest_sha256']:
            snapshot=prior/'source_inputs.json'
            if not snapshot.exists() or hashlib.sha256(snapshot.read_bytes()).hexdigest()!=old['input_manifest_sha256']:
                raise ValueError('Offline recovery prior requires its exact input manifest')
            identity=lambda rows:[{k:v for k,v in r.items() if k not in ('mask_npy','mask_source')} for r in rows]
            if identity(json.loads(snapshot.read_text())['records'])!=identity(workspace.records):
                raise ValueError('Offline recovery prior uses different acquired photos')
        if not all((prior/f).exists() for f in ('candidate.ply','mesh.obj','scene.blend','inspection.json','components.json')):raise ValueError('Prior asset must be a completed inspected export')
        shutil.copytree(prior,workspace.root/f'prior_{i:02d}')
    agent=CodexHarnessAgent(out,dict(robot='none_in_offline_reconstruction',no_camera_calibration=True,
        robot_acquisition=episode is not None,source_episode=str(episode) if episode else None,
        scope='Frozen acquired RGB-D reconstruction; no additional motion, grasp imagery/memory or extra photos'))
    agent.uncalibrated_workspace=workspace;agent.latest_asset=seed
    status='failed';failure=None
    task='Inspect and repair the frozen observed surface'
    if a.prior_asset:task+='; a prior completed version from the same observations is available for comparing and reversing ineffective edits. Prefer the version better supported by source photos; no evaluation scores are supplied.'
    if a.focus=='candidate_selection':
        task='Compare the completed candidates with compare_asset_versions, using the original photographs and the paired evidence. Choose the better supported version, or state that the evidence is inconclusive. Restore it with matching masks if needed, inspect, and finish with explicit remaining defects. This is a candidate selection diagnostic only: do not rebuild, segment, group, or edit. No GT, held-out images, scores, or expected winner are provided.'
    if a.focus=='contamination':
        task='Remove visibly identifiable robot or background contamination from acquired masks and rebuild, preserving the target object. First inspect_asset, including whole-mesh and central extents, then inspect_capture_mask and inspect_capture_depth on contributing source views. Background may leak through object holes or remain as distant fragments outside the photograph render. Use source RGB and measured camera-Z samples to justify any filter_capture_depth interval; keep real rear object surfaces. When depth overlaps, a visibly planar background can be removed with exclude_background_plane using your own 3..8 spread-out background pixels outside the current mask and a measured plane-distance tolerance. Inspect object contacts afterward. Otherwise exclude_capture_region can subtract a clearly identified non-object polygon in full-image coordinates. Inspect changed masks, rebuild and compare against the starting candidate. Report unresolved geometry and correspondence defects separately. Do not paint over contamination, blindly trim the largest component, or delete genuine object surfaces merely to hide the problem.'
        if a.review_view:task+=' Targeted debugging hints from prior image inspection: review source view IDs '+str(a.review_view)+'. These hints are not an autonomous policy result.'
    if a.focus in ('components','component_completion'):
        task='Inspect actual exported groups with inspect_components for every reviewable name. Compare whole visible component coverage, leakage and meaningful identities with the source images. Correct supported grouping defects if productive, then finish with an explicit unresolved list. No CAD or expected part count is supplied.'
    if a.focus=='component_completion':
        task+=' This trial specifically permits geometry repair with edit_asset, not just relabeling existing faces. If a visible component has a missing shaft/body or obvious leaked wall geometry, use the existing mesh coordinates, source RGB evidence and supported shape to repair it. Preserve the stable part_XX_ object names and unrelated geometry; mark newly inferred geometry evidence_status=inferred_completion. You can use bpy mesh vertices, numpy and mathutils for geometric fitting. Inferred completion is a hypothesis, not a new measurement. Inspect the regenerated component evidence after each edit and retain it only if the visible defect is reduced. Avoid inventing unsupported fine structure. Do not repeat a label-only pass when the needed surface is absent.'
    if a.focus=='part_construction':
        task='This is a recorded development test of constructing semantic part programs from photographs and a measured geometric reference. First inspect complementary source photos and decide the visible editing units yourself. A single moving assembly can contain several meaningful editing units with distinct shape or material: do not automatically combine every attached surface into one unit. Use build_parts to write a Blender program that creates coherent named units, fitting their scale, placement and supported surface shape to measurement_objects. The reference may be inspected or copied inside your program; it is removed before export. Preserve observed geometry coverage across ALL reference objects. Avoid arbitrary spatial clusters, hidden manufacturing claims and unsupported fine details. Distinguish inferred completion from measured surfaces. Inspect the actual exported units and compare source consistency against the initial candidate. Retain the candidate only after reviewing both geometry preservation and meaningful part separation; a higher triangle assignment count alone is insufficient. No expected part names, part count, independent annotations, GT geometry or scores are supplied. Report an unsuccessful construction honestly.'
    if a.part_plan:
        if a.focus!='part_construction':raise ValueError('A source-only generator plan is restricted to the declared construction trial')
        plan=json.loads(a.part_plan.read_text())
        identity=[dict(id=r['id'],rgb_sha256=hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest()) for r in workspace.records]
        if plan['source_RGB_identity']!=identity or plan['mesh_shown_to_planner'] is not False or plan['independent_annotations_supplied'] is not False:raise ValueError('Generator plan does not match source-only photo evidence')
        task+=' Your earlier source-photo-only structure plan follows. It is a generator hypothesis, not ground truth or an independent scoring annotation. The old mesh group names are not a semantic plan. Construct and inspect the distinct editing units in your plan; do not silently copy a compound reference group as several still-coupled planned units. You may revise a hypothesis with concrete contradictory source evidence and must state the revision. Measure supported boundaries and dimensions against the reference; preserve geometry without using reference group labels as the definition of a part.\n'+json.dumps(plan['plan'])
    try:
        if a.mode=='single-pass':
            agent.purpose='reconstruction';agent.memory.publish(dict(task_stage='fixed_reconstruction'),'reconstruction')
            single_pass(agent,workspace,out,task);status='completed'
        else:
            agent.act(dict(phase='rgb_control',camera_purpose='reconstruction',task_stage='fixed_reconstruction',
                task=task,depth_inspection_available=False,
                capture_count=len(workspace.records),asset_status=workspace.status()),[])
            status='completed' if agent.finished else 'failed'
    except Exception as exc:failure=dict(type=type(exc).__name__,detail=str(exc)[:600])
    finally:
        for src,dst in [('candidate.ply','mesh.ply'),('mesh.obj','mesh.obj'),('scene.blend','scene.blend')]:
            if (workspace.latest/src).exists():shutil.copy2(workspace.latest/src,out/dst)
        meta=dict(episode_status=status,failure=failure,framework='Codex fixed-input inspection/edit',
            model=agent.config.model,reasoning_effort=agent.config.reasoning_effort,
            camera_extrinsics_supplied=False,GT_online=False,robot_acquisition=False,
            source_mesh_sha256=hashlib.sha256((a.asset/'candidate.ply').read_bytes()).hexdigest(),
            source_manifest_sha256=report['input_manifest_sha256'],asset_versions=workspace.versions,
            focus=a.focus,targeted_debugging_views=a.review_view,memory_mode=a.memory_mode,mode=a.mode,
            source_only_part_plan=str(a.part_plan.resolve()) if a.part_plan else None,
            prior_assets=[str(p.resolve()) for p in a.prior_asset],
            harness_workflow_release=agent.workflow_release,
            full_asset_accepted=None,acceptance_status='not_assessed',reviews=workspace.reviews)
        if episode:
            meta.update(framework='Codex offline continuation after robot acquisition',source_episode=str(episode),
                robot_acquisition=True,source_physical_grasp_verified=True,additional_robot_motion=False,
                single_uninterrupted_robot_episode=False)
        (out/'metadata.json').write_text(json.dumps(meta,indent=2));agent.close();print(json.dumps(meta))


if __name__=='__main__':main()
