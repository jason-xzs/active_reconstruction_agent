"""Bound edits to current evidence and return to acquisition once it is accepted."""
from __future__ import annotations

import json
from policy.geometry_feedback import evidence_status, modeling_finished


async def review_initial_checkpoint(verifier, generator, session, baseline, output):
    """Review the rerendered seed before allowing domain selection or edits.

    A render is not a verification. Without this step a new measured seed has
    only an inspection contract, and selecting appearance cannot succeed.
    Keep this current-evidence review outside the generator's edit allowance.
    """
    if not baseline.get('image') or not session.get('accepted_execution'):
        raise ValueError('Initial review requires an accepted rendered checkpoint')
    before=len(session['verifications'])
    await verifier.run({'argument':{'code':'# Retain current accepted scene.',
        'thought':'Review the currently rendered seed before planning any edit.',
        'code_diff':'No asset modification; current-evidence baseline review.'},
        'execution':baseline,'init_plan':None})
    if len(session['verifications'])<=before:
        raise RuntimeError('Initial checkpoint review returned no current verification')
    feedback=session['verifications'][-1]
    report=dict(accepted_execution=session['accepted_execution'],
        new_verifications=len(session['verifications'])-before,
        geometry_signature=session.get('accepted_geometry_signature'),
        visible_geometry_acceptable=feedback.get('visible_geometry_acceptable'),
        visible_appearance_acceptable=feedback.get('visible_appearance_acceptable'),
        observation_review_required=feedback.get('observation_review_required'),
        generator_edit_attempts_used=0,
        scope='Current acquired-evidence review only; no geometry edit, new photograph, or automatic acceptance.')
    (output/'initial_checkpoint_review.json').write_text(json.dumps(report,indent=2))
    generator.memory.append({'role':'user','content':
        'The rerendered initial checkpoint has now been reviewed against the CURRENT acquired views. '
        'Use this review to choose a supported edit domain; all negative judgments remain active. '
        'A missing review is an inspection requirement, not missing photography. Review: '+json.dumps(feedback)})


def next_evidence_action(feedback,same_evidence_edits=0,edit_budget=1):
    """A bounded editor failure must not silently become another robot view."""
    # Newer verifiers may provide an explicit C2 action contract.  Use it when
    # present; legacy feedback without candidates keeps the historical bounded
    # dispatch below for replay compatibility.
    if feedback and (feedback.get('c2_edit_candidates') is not None
                     or feedback.get('c2_acquire_candidates') is not None
                     or feedback.get('defect_inventory') is not None):
        from policy.c2_decision import choose_c2_action
        decision=choose_c2_action(feedback,
            edit_candidates=feedback.get('c2_edit_candidates',()),
            acquire_candidates=feedback.get('c2_acquire_candidates',()),
            edit_budget_remaining=max(0,edit_budget-same_evidence_edits))
        feedback['_c2_decision']=decision
        return decision['action']
    if modeling_finished(feedback):return 'finish'
    if not feedback:return 'acquire'
    if feedback.get('observation_review_required') or feedback.get('candidate_review_required'):return 'stop'
    decision=feedback.get('completion_assessment',{})
    if feedback.get('requires_new_observation') or decision.get('next_action')=='acquire':return 'acquire'
    if decision.get('next_action')=='edit':return 'edit' if same_evidence_edits<edit_budget else 'stop'
    return 'acquire'


def accepted_visible_feedback(feedback: dict) -> bool:
    if feedback.get('observation_review_required') or feedback.get('candidate_review_required'):return False
    decision=feedback.get('completion_assessment')
    if decision:
        # Accepting shape does not finish an outstanding texture edit.
        if decision.get('next_action')=='edit':return False
        if decision.get('next_action')=='finish':return modeling_finished(feedback)
    checks = [c for c in feedback.get('visible_part_checks', []) if evidence_status(c)=='visible']
    return (feedback.get('visible_geometry_acceptable') is True and bool(checks)
            and all(check.get('matches_visible_evidence') is True for check in checks)
            and (feedback.get('complete') is True or isinstance(feedback.get('next_view'), dict)))


async def run_online_generation(generator, session, transport, output, rounds: int, acquisition_available=True) -> None:
    """Keep upstream memory/tools, but evaluate acquisition after each model call.

    A part-tool call does not count as a verified model update. A previous
    verification cannot accept a subsequently staged, unrendered part repair.
    The legacy one-call setting retains its three-attempt syntax-repair budget.
    Read-only inspection/proposal calls have a separate bounded allowance;
    spending that allowance cannot consume every execution opportunity.
    """
    original_rounds = generator.config['max_rounds']
    generator.config['max_rounds'] = 1
    session['generation_attempts'] = []
    session['cycle_stop_reason'] = 'generator_budget_exhausted'
    unchanged_verified_updates=0;incomplete_reviews=0
    update_budget=3 if rounds==1 else rounds
    inspection_budget=max(4,2*rounds)
    update_attempts=0;inspection_attempts=0
    try:
        for attempt in range(update_budget+inspection_budget):
            if update_attempts>=update_budget:break
            executions_before = session['successful_executions']
            tools_before=len(session.get('generator_tool_events',[]))
            rejected_before=len(session.get('edit_contract_rejections',[]))
            verifications_before = len(session['verifications'])
            from policy.geometry_feedback import edit_contract
            current_feedback=session['verifications'][-1] if session['verifications'] else None
            if current_feedback and session.get('selected_edit_domain'):
                current_feedback={**current_feedback,'next_edit_domain':session['selected_edit_domain']['domain']}
            phase='grouping' if session.get('grouping_requested') else edit_contract(current_feedback)['stage']
            asset_key='accepted_partition_signature' if phase=='grouping' else 'accepted_asset_sha256' if phase=='appearance' else 'accepted_geometry_signature'
            prior_asset=session.get(asset_key,session.get('accepted_asset_sha256'))
            await generator.run()
            called=session.get('generator_tool_events',[])[tools_before:]
            # Unknown/no-tool responses and code errors still consume update
            # attempts. Only explicitly observed preparatory tools get credit.
            inspection_tools={'inspect_generated_surface','inspect_rgb_planes','measure_rgb_landmarks',
                              'plan_rgb_patch','plan_surface_part','fit_visible_part','propose_measured_completion','propose_fresh_measured_completion',
                              'inspect_acquired_image','inspect_appearance_pair','inspect_measured_planes','inspect_measured_cylinder','plan_measured_planar_edit','plan_local_depth_edit','propose_observed_texture','select_edit_domain'}
            inspection_only=bool(called) and all(t['name'] in inspection_tools for t in called)
            if inspection_only:inspection_attempts+=1
            else:update_attempts+=1
            if inspection_only and inspection_attempts>=inspection_budget:
                config=getattr(generator.tool_client,'tool_configs',{})
                if 'object_tools' in config:
                    config['object_tools']=[t for t in config['object_tools'] if t['function']['name'] not in inspection_tools]
                generator.memory.append({'role':'user','content':
                    'The bounded inspection/proposal allowance for this cycle is exhausted. '
                    'Use the evidence and staged proposals already returned to execute and evaluate an edit, '
                    'or execute the unchanged accepted scene for a current review and an evidence-based stop/acquisition decision. '
                    'No quality check or unresolved failure is waived.'})
            newly_verified = len(session['verifications']) > verifications_before
            current_asset=session.get(asset_key,session.get('accepted_asset_sha256'))
            unchanged=bool(newly_verified and prior_asset and current_asset==prior_asset)
            unchanged_verified_updates=unchanged_verified_updates+1 if unchanged else 0
            session['generation_attempts'].append({
                'attempt': attempt + 1,
                'new_rendered_executions': session['successful_executions'] - executions_before,
                'new_verifications': len(session['verifications']) - verifications_before,
                'verified': newly_verified,
                'model_calls_total': transport.calls,
                'accepted_asset_unchanged':unchanged,
                'edit_stage':phase,
                'edit_contract_rejected':len(session.get('edit_contract_rejections',[]))>rejected_before,
                'tool_names':[t['name'] for t in called],
                'inspection_only':inspection_only,
                'inspection_attempts_used':inspection_attempts,
                'update_attempts_used':update_attempts,
            })
            (output / 'generation_attempts.json').write_text(json.dumps(session['generation_attempts'], indent=2))
            if (len(session['generation_attempts'])>=2 and
                    all(a['edit_contract_rejected'] for a in session['generation_attempts'][-2:])):
                session['cycle_stop_reason']='repeated_edit_contract_rejection'
                break
            if newly_verified and session.get('grouping_requested'):
                feedback=session['verifications'][-1]
                if feedback.get('grouping_review',{}).get('model_assessed_partition_ready'):
                    session['cycle_stop_reason']='grouping_review_complete_not_asset_acceptance'
                    break
                if unchanged_verified_updates>=2:
                    session['cycle_stop_reason']='unchanged_partition_unresolved'
                    break
                # Geometry cannot change in this task. Its retained negative
                # review must not suppress an actual membership repair.
                continue
            if newly_verified and session.get('conflicting_RGB_evidence'):
                session['verifications'][-1].update(complete=False,requires_new_observation=True,
                    evidence_conflict='Stereo surface support and predicted clean silhouettes disagree; inspect registration/masks and acquire overlapping RGB before more edits.')
                session['cycle_stop_reason']=('conflicting_RGB_evidence_acquire_view' if acquisition_available else 'conflicting_RGB_evidence_stop')
                break
            if newly_verified and any(session['verifications'][-1].get(key) for key in ('observation_review_required','candidate_review_required')):
                # Omitted review of an EXISTING photo is not missing evidence
                # or mesh stagnation. Give one bounded correction opportunity,
                # then stop the faulty review instead of moving/calling again.
                incomplete_reviews+=1;unchanged_verified_updates=0
                if incomplete_reviews>=2 or rounds==1 or update_attempts>=update_budget:
                    session['cycle_stop_reason']='incomplete_observation_review_stop'
                    break
                continue
            if newly_verified:incomplete_reviews=0
            if newly_verified and accepted_visible_feedback(session['verifications'][-1]):
                session['cycle_stop_reason'] = ('asset_ready_with_inference' if modeling_finished(session['verifications'][-1]) and not session['verifications'][-1].get('complete') else 'verified_complete' if session['verifications'][-1].get('complete')
                                               else 'visible_geometry_accepted_acquire_view')
                break
            if newly_verified:
                decision=session['verifications'][-1].get('completion_assessment',{})
                if decision.get('next_action')=='acquire' and decision.get('critical_ambiguity') is True:
                    session['cycle_stop_reason']=('critical_ambiguity_acquire_view' if acquisition_available else 'critical_ambiguity_no_acquisition')
                    break
            if newly_verified and unchanged_verified_updates>=2:
                # Two rendered/verified no-ops or rejected edits are evidence
                # to collect another view, never evidence of model quality.
                session['cycle_stop_reason']=('unchanged_asset_acquire_view' if acquisition_available
                                              else 'unchanged_geometry_stop')
                break
            if rounds == 1 and newly_verified:
                session['cycle_stop_reason'] = 'single_round_verified'
                break
    finally:
        generator.config['max_rounds'] = original_rounds
