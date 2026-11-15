"""Bounded high-level reassessment after unsuccessful evidence-supported edits."""
import json
from pathlib import Path


def replan_evidence(agent, run, feedback, state, *, remaining_views):
    if remaining_views<1 or state.get('remaining_model_rounds')==0:
        return dict(action='stop',reason='No remaining physical view/model round budget',model_called=False)
    run=Path(run);history=json.loads((run/'online_history.json').read_text())
    last=run/history[-1]['model_dir']
    cal=json.loads((last/'inputs/cameras.json').read_text())
    meta=json.loads((last/'metadata.json').read_text())
    render=last/'renders'/str(meta['accepted_execution'])
    images=[];labels=[]
    for view in cal['views']:
        paths=[('acquired RGB',last/'inputs'/view['image']),
               ('current accepted appearance',render/f"view_{view['id']}.png"),
               ('current accepted gray geometry',render/'geometry'/f"view_{view['id']}.png")]
        for role,path in paths:
            if path.exists():images.append(path);labels.append(dict(role=role,view_id=view['id']))
    if not images:raise ValueError('Evidence reassessment needs actual observed/current images')
    checks=json.loads((last/'checkpoints.json').read_text())
    numerical=[{k:r.get(k) for k in ('execution','accepted','clean_reference_iou','mesh_edit_guard')}
               for r in checks[-4:]]
    from policy.edit_diagnostics import operation_diagnostics
    operations=operation_diagnostics(last)
    candidates=[dict(candidate_id='stop_unresolved',action='stop',
                    description='Stop with the retained incomplete asset. Use when evidence is sufficient but the editor cannot express the repair; more photos would not help.'),
                dict(candidate_id='acquire_for_diagnosis',action='acquire',
                    description='Ask the physical planner for a feasible overlapping diagnostic view. Justify which named ambiguity or inconsistency it could resolve and why the existing views were insufficient. No asset acceptance or automatic motion.')]
    observation=dict(phase='reassess_after_unsuccessful_edits',**state,remaining_views=remaining_views,
        supplied_image_order=labels,last_complete_review=feedback,numerical_edit_checks=numerical,
        numerical_operation_diagnostics=operations,
        goal='The local editor exhausted its allowed same-evidence attempts without a satisfactory repair. '
             'Independently reconsider whether the failure reflects insufficient or inconsistent observations, '
             'or an editing/tool limitation. Choose acquire when a specific reachable registered RGB-D view could '
             'resolve a named ambiguity or supply missing metric surface support; otherwise choose stop. '
             'Knowing from RGB that a shell ought to be continuous does NOT establish measured depth for that shell. '
             'A new view can improve fusion even when the object identity and broad shape are already clear. '
             'Use recorded_depth_support in localized proposal regions to distinguish missing measurements from '
             'mere holes in an otherwise densely measured surface. The proposal itself may bridge a real gap: '
             'do not treat every unsupported sample as a real missing surface or force acquisition. '
             'Explain the region, proposed distinguishing observation or depth coverage, and how the editor could use it. '
             'Distinguish excessive unsupported closure in numerical_operation_diagnostics from a local topology/operator error. '
             'A low error on already-observed depth does not support the large missing surface; a tool import or triangulation error alone does not justify more photos. '
             'An earlier reviewer saying enough evidence is a revisable opinion, not proof. Never erase its '
             'negative checks, claim new evidence already exists, raise a quality threshold, or promote the asset. '
             'The next physical planner still selects and validates an actual reachable view. This is a '
             'bounded decision, not a numerical C2 gain estimate.')
    choice=agent.choose_action(observation,candidates,images)
    return dict(action=choice['action'],reason=choice.get('selection_reason',''),
                candidate_id=choice['candidate_id'],model_called=True,model=agent.config.model,
                scope='High-level model decision only; physical acquisition and consumption require later audit.')
