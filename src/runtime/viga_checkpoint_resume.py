"""Recover a saved decision rejected only for extra JSON fields; no regeneration."""
import hashlib,json
from pathlib import Path
from policy.account_tool_transport import function_arguments


def load_checkpoint(output, source, total_rounds,transport_failure=False):
    output=Path(output);source=Path(source)
    meta=json.loads((output/'metadata.json').read_text())
    failure=json.loads((output/'failure.json').read_text())
    if transport_failure:
        from runtime.transport_failure import connection_failure
        if meta.get('episode_status')!='failed' or not connection_failure(output):raise ValueError('Expected recorded connection failure')
    elif meta.get('episode_status')!='failed' or failure.get('error_type')!='ValidationError':raise ValueError('Expected recorded tool-argument validation failure')
    if hashlib.sha256((source/'inputs/cameras.json').read_bytes()).hexdigest()!=meta['source_observations_sha256']:raise ValueError('Source observations changed')
    for name,digest in meta['input_files_sha256'].items():
        if name=='inputs/cameras.json':continue
        current=hashlib.sha256((output/name).read_bytes()).hexdigest()
        if current!=digest:
            # This is an in-cycle accepted asset, not an acquired input. It is
            # deliberately replaced before each incremental execution.
            calibration=json.loads((output/'inputs/cameras.json').read_text())
            retained=calibration.get('retained_scene',{})
            matches=(name=='inputs/working_scene.blend' and retained.get('filename')=='working_scene.blend'
                and retained.get('sha256')==current and any(hashlib.sha256(p.read_bytes()).hexdigest()==current
                    for p in (output/'renders').glob('*/scene.blend')))
            if not matches:raise ValueError('Frozen input changed: '+name)
    calibration=json.loads((output/'inputs/cameras.json').read_text())
    original=json.loads((source/'inputs/cameras.json').read_text())
    if calibration['views']!=original['views'][:meta['view_count']]:raise ValueError('Input views changed')
    memory=json.loads((output/'generator_memory.json').read_text())
    calls=[c for row in memory for c in row.get('tool_calls',[])]
    responses={r.get('tool_call_id') for r in memory if r['role']=='tool'}
    if any(c['id'] not in responses for c in calls):raise ValueError('Prior generator memory has an unfinished tool call')
    remaining=total_rounds-len(calls)
    if remaining<1:raise ValueError('No original generator rounds remain')
    latest=max((output/'account_calls').iterdir(),key=lambda p:int(p.name.split('_',1)[0]))
    pending_verification=transport_failure and latest.name.endswith('_verifier')
    decision=None;removed=[]
    if pending_verification:
        generator=max((p for p in (output/'account_calls').iterdir() if p.name.endswith('_generator')),
            key=lambda p:int(p.name.split('_',1)[0]))
        if int(latest.name.split('_')[0])!=int(generator.name.split('_')[0])+1:
            raise ValueError('Only a failure before the first verifier response is supported')
        decision=json.loads((generator/'decision.json').read_text())
        request=json.loads((generator/'upstream_request.json').read_text())
        arguments,removed=function_arguments(decision,{t['function']['name']:t['function'] for t in request['tools']})
        if decision['name']!='execute_and_evaluate':raise ValueError('Expected a previously executed construction')
    elif not latest.name.endswith('_generator'):raise ValueError('Unsupported continuation boundary')
    if transport_failure and not pending_verification:
        # CLI creates an empty output-last-message file before a response.
        # Its existence alone does not mean a decision was ever received.
        path=latest/'decision.json'
        if path.exists() and path.read_text().strip():
            decision=json.loads(path.read_text());request=json.loads((latest/'upstream_request.json').read_text())
            tools={t['function']['name']:t['function'] for t in request['tools']}
            arguments,removed=function_arguments(decision,tools)
    elif not transport_failure:
        decision=json.loads((latest/'decision.json').read_text());request=json.loads((latest/'upstream_request.json').read_text())
        tools={t['function']['name']:t['function'] for t in request['tools']}
        arguments,removed=function_arguments(decision,tools)
        if not removed:raise ValueError('The saved validation error is not explained by extra argument fields')
    history=json.loads((output/'checkpoints.json').read_text());accepted=[x for x in history if x['accepted']]
    if not accepted:raise ValueError('No accepted rendered checkpoint')
    selected=accepted[-1];folder=output/'renders'/str(selected['execution'])
    for name in ['scene.blend','mesh.ply','editable_geometry.npz']:
        if hashlib.sha256((output/name).read_bytes()).hexdigest()!=hashlib.sha256((folder/name).read_bytes()).hexdigest():raise ValueError('Current asset differs from accepted checkpoint: '+name)
    images=sorted(str(p) for p in folder.glob('view_*.png'))
    if len(images)!=len(calibration['views']):raise ValueError('Incomplete checkpoint renders')
    verifications=json.loads((output/'verifications.json').read_text())
    if len(verifications)!=len(history)-(1 if pending_verification else 0):raise ValueError('Unexpected number of unverified checkpoints')
    if pending_verification:
        if history[-1]!=selected:raise ValueError('Pending verifier must refer to the latest accepted checkpoint')
        executed=output/'scripts'/f"{selected['execution']}.py"
        if executed.read_text()!=arguments['code']:raise ValueError('Saved decision differs from executed construction')
    from policy.verification_evidence import geometry_signature
    session=dict(latest_images=images,verifications=verifications,ended=False,
        successful_executions=len(history),accepted_score=max([x['clean_reference_iou'] for x in accepted if x['clean_reference_iou'] is not None],default=None),
        accepted_execution=selected['execution'],accepted_pending_part_fits=selected.get('staged_part_fits',[]),
        checkpoint_history=history,accepted_RGB_support=selected.get('candidate_RGB_support'),
        accepted_geometry_signature=geometry_signature(output/'mesh.ply'),
        accepted_asset_sha256={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in ('mesh.ply','mesh.mtl','texture.png') if (output/name).exists()})
    if pending_verification:
        session['pending_rendered_execution']=dict(execution=selected['execution'],
            code_sha256=hashlib.sha256(arguments['code'].encode()).hexdigest())
    audit=dict(original_metadata=meta,original_round_limit=total_rounds,completed_generator_rounds=len(calls),
        remaining_generator_rounds=remaining,saved_decision_replayed_without_model_call=decision is not None,
        connection_continuation=transport_failure,completed_executions_not_repeated=True,
        ignored_undeclared_argument_keys=removed,executable_code_changed=False,GT_online=False,
        checkpoint_execution=selected['execution'],checkpoint_mesh_sha256=hashlib.sha256((output/'mesh.ply').read_bytes()).hexdigest())
    audit.update(pending_verification_resumed=pending_verification,already_rendered_construction_reexecuted=False)
    (output/'checkpoint_resume.json').write_text(json.dumps(audit,indent=2))
    return calibration,memory,session,decision,remaining


def pending_rendered_answer(session,arguments):
    """Return an interrupted execution's images once, without applying its edit twice."""
    pending=session.get('pending_rendered_execution')
    if pending is None:return None
    if hashlib.sha256(arguments['code'].encode()).hexdigest()!=pending['code_sha256']:
        raise ValueError('Cannot substitute a new program for a recorded pending execution')
    images=session['latest_images']
    if not images or not all(Path(p).is_file() for p in images):raise ValueError('Missing frozen execution images')
    session.pop('pending_rendered_execution')
    return dict(image=list(images),text=['Previously executed and retained construction; resume its interrupted verification.']*len(images),
        require_verifier=True,saved_execution_replayed=True,new_blender_execution=False)
