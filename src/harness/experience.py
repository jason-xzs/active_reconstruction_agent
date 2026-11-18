"""Evidence-bound retrieval of prior operation lessons; never a motion fallback."""
import hashlib,json
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def retrieve(library,configuration,limit=3):
    if not library:return []
    result=[]
    for path in sorted(Path(library).glob('*.json'),reverse=True):
        try:r=json.loads(path.read_text())
        except (OSError,ValueError):continue
        if not isinstance(r,dict) or not isinstance(r.get('strategy'),list):continue
        purpose=None
        if (r.get('status')=='verified_execution_example' and r.get('strategy_scope')=='manipulation_actions_only'
            and r.get('robot')==configuration.get('robot') and r.get('camera_contract')==['top','wrist_left']):purpose='manipulation'
        if (r.get('status')=='verified_workflow_example' and r.get('strategy_scope')=='reconstruction_operations_only'
            and r.get('camera_contract')==['top','wrist_right'] and r.get('object_specific_coordinates') is False):purpose='reconstruction'
        if purpose is None or not configuration.get('no_camera_calibration'):continue
        if any(not Path(p).is_file() or sha(p)!=digest for p,digest in r.get('evidence',{}).items()):continue
        if not r.get('evidence'):continue
        result.append(dict(id=path.stem,purpose=purpose,strategy=r['strategy'][-4:],
            status=r['status'],source_sha256=sha(path),
            instruction='Reinspect current evidence and adapt every operation. This is an execution example, not a guarantee of quality, fixed target pose or transferable object geometry.'))
    # A full manipulation bucket must not crowd reconstruction examples out.
    result=[row for purpose in ('manipulation','reconstruction') for row in [r for r in result if r['purpose']==purpose][:limit]]
    return result


def publish_grasp_example(episode,library):
    episode=Path(episode).resolve();library=Path(library);proof=episode/'evaluation/grasp_diagnostic.json'
    meta=json.loads((episode/'metadata.json').read_text())
    if not proof.exists() or not json.loads(proof.read_text()).get('grasp_lift_observed') or not meta.get('agent_held_judgment'):
        return None
    if meta.get('camera_calibration_supplied') is not False:raise ValueError('Legacy calibrated experience cannot enter this library')
    actions=episode/'actions.json';rows=json.loads(actions.read_text())
    # Preserve agent-authored explanations, not measured/true target coordinates.
    grasp_rows=[r for r in rows if r.get('purpose')=='manipulation']
    if not grasp_rows:return None
    strategy=[str(r['action'].get('reason',''))[:350] for r in grasp_rows
              if r['action']['tool'] in ('move_arm','set_gripper','finish_grasp')][-7:]
    config=episode/'harness/memory/robot_configuration.json'
    r=dict(robot=json.loads(config.read_text())['robot'],camera_contract=['top','wrist_left'],
        publication_version=2,strategy_scope='manipulation_actions_only',
        status='verified_execution_example',strategy=strategy,
        evidence={str(p):sha(p) for p in (actions,proof,episode/'metadata.json',config)},
        validation='Post-episode physical-lift check. Policy receives only success provenance and agent explanations; no GT positions.',
        transfer_benefit_verified=False,weights_finetuned=False)
    library.mkdir(parents=True,exist_ok=True);target=library/(episode.name+'_'+sha(actions)[:12]+'_v2.json')
    if not target.exists():target.write_text(json.dumps(r,indent=2))
    return str(target)


def publish_reconstruction_example(episode,library,*,replay=None):
    """Publish a tool-workflow example, never inferred quality or object geometry.

    Optional explicit replay links a failed original model run to a successful
    host replay of exactly its edited inputs. It does not relabel that run.
    """
    episode=Path(episode).resolve();events=episode/'harness/memory/events.jsonl'
    if not events.exists():return None
    rows=[json.loads(line) for line in events.read_text().splitlines()]
    completed=[r['tool'] for r in rows if r.get('kind')=='tool_result' and r.get('status')=='completed'
        and r.get('purpose')=='reconstruction']
    if not {'inspect_capture_mask','exclude_capture_region'}.issubset(completed):return None
    inputs=episode/'unknown_workspace/inputs.json'
    if not inputs.exists():return None
    evidence=[events,inputs]
    if replay:
        replay=Path(replay).resolve();proof=json.loads(replay.read_text())
        if proof.get('default_tool_executed') is not True or proof.get('GT_used') is not False:return None
        if Path(proof['source_edits']).read_bytes()!=inputs.read_bytes():return None
        asset=Path(proof['asset']);evidence.append(replay)
    else:
        if not {'reconstruct','inspect_asset'}.issubset(completed):return None
        summary=episode/'harness/summary.json'
        if not summary.exists():return None
        value=json.loads(summary.read_text()).get('latest_asset')
        if not value:return None
        asset=Path(value);evidence.append(summary)
    report=asset/'report.json';inspection=asset/'inspection.json'
    if not report.exists() or not inspection.exists():return None
    data=json.loads(report.read_text())
    if data.get('camera_extrinsics_supplied') is not False or data.get('input_manifest_sha256')!=sha(inputs):return None
    if not (asset/'candidate.ply').exists():return None
    evidence += [report,inspection,asset/'candidate.ply']
    r=dict(publication_version=1,status='verified_workflow_example',
        strategy_scope='reconstruction_operations_only',camera_contract=['top','wrist_right'],
        object_specific_coordinates=False,quality_improvement_verified=False,weights_finetuned=False,
        strategy=[
            'A prior run recognized a robot fragment but SAM point corrections retained pixels; inspect the actual raw/masked local crop.',
            'When current RGB clearly identifies residual robot pixels, trace the contributing source masks and subtract only that observed region with exclude_capture_region.',
            'After changing masks, rebuild with the current input manifest; an old mesh or a saved right-wrist image does not establish current fused evidence.',
            'Inspect the rebuilt asset against source photos and retain unresolved geometry/color defects. This example verifies tool execution, not general quality.'
        ],evidence={str(p):sha(p) for p in evidence},
        validation='Successful default reconstruction from the exact edited inputs and saved inspection; generic procedure only. Original failures are retained.',
        explicit_host_replay=replay is not None)
    library=Path(library);library.mkdir(parents=True,exist_ok=True)
    target=library/('reconstruction_mask_workflow_'+sha(inputs)[:12]+'.json')
    if not target.exists():target.write_text(json.dumps(r,indent=2))
    return str(target)
