"""Versioned engineering fixes, checked and delivered to every fresh CLI turn."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def load_workflows(path=None):
    path=Path(path) if path else ROOT/'configs/harness_workflows.json'
    data=json.loads(path.read_text())
    ids=[r['id'] for r in data['rules']]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate harness workflow IDs')
    return data,hashlib.sha256(path.read_bytes()).hexdigest()


def preflight(path=None):
    """Fail before a paid request if a shipped fix is missing from an interface."""
    from harness.tool_schema import tools_for_packet
    from harness.uncalibrated_workspace import UncalibratedWorkspace
    from sensing.uncalibrated_input import verified_mask_source
    data,digest=load_workflows(path)
    for purpose in ('manipulation','reconstruction'):
        packet=dict(purpose=purpose,observation=dict(phase='rgb_control',task_stage='held_inspection'))
        names={t.name for t in tools_for_packet(packet)}
        for rule in data['rules']:
            if rule['purpose']!=purpose:continue
            missing=set(rule['requires_tools'])-names
            if missing:raise ValueError('Harness workflow '+rule['id']+' has unavailable tools: '+str(sorted(missing)))
            if purpose=='reconstruction' and set(rule['requires_tools'])-UncalibratedWorkspace.tool_names:
                raise ValueError('Reconstruction schema and executor disagree')
    if not verified_mask_source('agent_RGB_polygon_exclusion'):
        raise ValueError('Exact polygon tool is not recognized by reconstruction preprocessing')
    if not verified_mask_source('agent_RGB_camera_Z_interval'):
        raise ValueError('Saved-depth mask tool is not recognized by reconstruction preprocessing')
    if not verified_mask_source('agent_RGB_depth_plane'):
        raise ValueError('Background plane mask tool is not recognized by reconstruction preprocessing')
    if verified_mask_source('simulator_semantic_id'):
        raise ValueError('Privileged segmentation must not satisfy pose-free preprocessing')
    if any(r['id']=='compare_joint_registration_candidate' for r in data['rules']):
        for name in ('scripts/refine_unknown_pose_graph.py','src/harness/registration_candidate.py'):
            if not (ROOT/name).is_file():raise ValueError('Missing joint-registration executor: '+name)
    return dict(version=data['version'],sha256=digest,rule_ids=[r['id'] for r in data['rules']],
                schema_executor_and_input_contract_checked=True,model_requests=0)


def context(purpose,task_stage=None,path=None,construction_mode=None):
    data,digest=load_workflows(path)
    rules=[r for r in data['rules'] if r['purpose']==purpose]
    if construction_mode=='program':
        # Do not silently instruct this comparison to obtain or split a TSDF.
        rules=[r for r in rules if r['id'] in ('prioritize_geometry_and_editable_structure',
            'inspect_actual_mask_then_exact_exclusion','inspect_camera_depth_before_background_filter')]
    return dict(version=data['version'],sha256=digest,
        construction_mode=construction_mode or 'measured_reference',
        scope='Default operating procedures, shared across objects/models. They do not establish independent asset quality.',
        rules=[dict(id=r['id'],instruction=r['instruction']) for r in rules])
