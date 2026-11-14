"""Separate visible contradictions from explicitly unobserved geometry."""


def evidence_status(check):
    return check.get('evidence_status', 'visible' if check.get('view_ids') else 'unseen')


def grouping_contract():
    """A grouping-only experiment cannot turn a review into shape repair."""
    return dict(stage='grouping', require_geometry_change=False, preserve_geometry=True,
        targets=[], geometry_accepted=False,
        instruction='Regroup and name existing measured triangles using the acquired images. '
            'Preserve their world-space union, including all unknown surfaces. Do not add, '
            'delete, deform or complete geometry. A face or rib is not automatically a part. '
            'Report unresolved component boundaries and shape defects without repairing shape in this experiment.',
        scope='Hard surface-preservation constraint for component grouping; not proof of physical part identities.')


def edit_contract(feedback=None):
    """Choose the next edit from evidence; do not conflate shape with color."""
    feedback=feedback or {}
    checks=feedback.get('visible_part_checks',[])
    targets=[{'part':c.get('part'),'view_ids':c.get('view_ids',[]),
              'observed_shape':c.get('observed_shape'),'current_shape':c.get('generated_gray_shape')}
             for c in checks if evidence_status(c)=='visible' and c.get('matches_visible_evidence') is False]
    targets += [{'part':c.get('region'),'view_ids':[], 'current_shape':c.get('issue'),
        'observed_shape':'Candidate-only structural defect; infer completion only when justified, otherwise request evidence.',
        'candidate_only':True} for c in feedback.get('candidate_geometry_checks',[]) if c.get('requires_repair') is True]
    visible=[c for c in checks if evidence_status(c)=='visible']
    shape_accepted=(feedback.get('visible_geometry_acceptable') is True and bool(visible)
                    and all(c.get('matches_visible_evidence') is True and c.get('view_ids') for c in visible) and not targets
                    and not feedback.get('verification_conflict') and not feedback.get('evidence_conflict'))
    stage='appearance' if shape_accepted else 'geometry' if targets or feedback.get('visible_geometry_acceptable') is False else 'inspection'
    if feedback.get('observation_review_required') and not targets:stage='inspection'
    if feedback.get('candidate_review_required') and not targets:stage='inspection'
    pending_geometry=list(targets)
    appearance_targets=[{'part':c.get('part'),'view_ids':c.get('view_ids',[]),
        'observed_appearance':c.get('observed_appearance'),'current_appearance':c.get('generated_appearance')}
        for c in feedback.get('appearance_checks',[]) if evidence_status(c)=='visible' and c.get('matches_visible_evidence') is False and c.get('view_ids')]
    # An unrelated shape failure must not indefinitely starve a concrete
    # material repair. This changes execution order, never the quality verdict.
    separate_material=(feedback.get('next_edit_domain')=='appearance' and bool(appearance_targets)
        and not any(feedback.get(k) for k in ('observation_review_required','verification_conflict','evidence_conflict')))
    if separate_material:stage='appearance'
    if stage=='appearance':
        targets=appearance_targets
    return {'stage':stage,'require_geometry_change':stage=='geometry',
            'preserve_geometry':stage=='appearance','targets':targets,
            'geometry_accepted':shape_accepted,'pending_geometry_targets':pending_geometry,
            'instruction':('Change the actual local surface for the listed visible mismatches. A material-only change or unchanged mesh is rejected before another verifier call. Preserve supported surroundings.' if stage=='geometry' else
                'Edit appearance only; evaluated geometry and transforms are frozen for THIS edit. The geometry_accepted flag and pending_geometry_targets retain the independent shape verdict. Fixing material cannot clear those failures or authorize completion; resume shape repair once the material defect is addressed.' if stage=='appearance' else
                'No current geometry verdict yet. Inspect or construct the asset and obtain a paired-view audit before specializing the next edit.'),
            'scope':'Edit scope and no-op guard, not proof of target-shape accuracy.'}


def carried_edit_contract(feedback, observation_signature):
    """An old pass cannot freeze geometry under new images or new view IDs."""
    binding=(feedback or {}).get('evidence_binding',{})
    if binding.get('observation_signature')==observation_signature:
        return edit_contract(feedback)
    contract=edit_contract()
    if feedback:
        contract['prior_feedback_scope']='Historical hypothesis only: observations changed or the old feedback has no verifiable evidence binding. Old view IDs are not current view IDs.'
        contract['prior_parts_to_reinspect']=list(dict.fromkeys(c['part'] for c in
            feedback.get('visible_part_checks',[])+feedback.get('appearance_checks',[]) if c.get('part')))
        contract['instruction']='Reassess the retained asset against the CURRENT RGB and current gray renders. New views may contradict the old geometry or appearance. Inspect or edit those visible discrepancies, then obtain a fresh audit; do not inherit the previous geometry freeze or assume old view IDs still refer to the same photographs.'
    return contract


def modeling_finished(feedback):
    """Usable inferred completion is separate from measured completeness."""
    if not feedback or feedback.get('visible_geometry_acceptable') is not True:return False
    if feedback.get('candidate_geometry_acceptable') is False or feedback.get('candidate_review_required'):return False
    checks=feedback.get('visible_part_checks',[])
    visible=[c for c in checks if evidence_status(c)=='visible']
    if not visible or any(c.get('matches_visible_evidence') is not True or not c.get('view_ids') for c in visible):return False
    if feedback.get('verification_conflict') or feedback.get('evidence_conflict'):return False
    if feedback.get('observation_review_required'):return False
    appearance=feedback.get('appearance_checks',[])
    if 'appearance_checks' in feedback:
        visible_appearance=[c for c in appearance if evidence_status(c)=='visible']
        if not visible_appearance or any(c.get('matches_visible_evidence') is not True or not c.get('view_ids') for c in visible_appearance):return False
    unknown=[c.get('part') for c in checks+appearance if evidence_status(c) in ('unseen','occluded')]
    if feedback.get('complete') is True and not unknown:return True
    decision=feedback.get('completion_assessment',{})
    inferred=decision.get('inferred_regions',[])
    return (decision.get('next_action')=='finish' and decision.get('useful_asset_ready') is True
        and decision.get('critical_ambiguity') is False and bool(inferred)
        and all(isinstance(p,str) and p.strip() for p in inferred)
        and all(p in inferred for p in unknown))


def enforce_candidate_geometry_feedback(feedback):
    """Declared hidden inference does not itself close a visible mesh hole."""
    answer=dict(feedback);checks=answer.get('candidate_geometry_checks',[])
    tags={'pos_x','neg_x','pos_y','neg_y','pos_z','neg_z'}
    valid=bool(checks) and all(isinstance(c.get('region'),str) and c['region'].strip()
        and isinstance(c.get('issue'),str) and c['issue'].strip()
        and c.get('view_tags') and set(c['view_tags'])<=tags
        and type(c.get('requires_repair')) is bool for c in checks)
    covered={tag for c in checks for tag in c.get('view_tags',[]) if tag in tags}
    valid=valid and covered==tags
    ready=valid and answer.get('candidate_geometry_acceptable') is True and not any(c['requires_repair'] for c in checks)
    answer.update(candidate_geometry_acceptable=ready,candidate_review_required=not valid,
        candidate_unaudited_view_tags=sorted(tags-covered))
    if not ready:
        answer['complete']=False
        decision=answer.get('completion_assessment',{})
        if decision.get('next_action')=='finish':
            answer['completion_assessment']={**decision,'next_action':'edit','useful_asset_ready':False,
                'reason':'Candidate-only overview still contains unresolved structural defects or lacks review. Declaring inferred regions cannot certify their implementation.'}
    return answer


def calibrated_view_index(views, view_id):
    """Camera IDs survive held-out splitting and need not equal list offsets."""
    matches=[i for i,v in enumerate(views) if type(view_id) is int and v['id']==view_id]
    if len(matches)>1:raise ValueError('Duplicate calibrated view ID')
    return matches[0] if matches else None


def enforce_geometry_feedback(feedback, view_count, require_visible_audit, require_view_coverage=False,view_ids=None):
    available=set(range(view_count)) if view_ids is None else set(view_ids)
    if len(available)!=view_count or any(type(i) is not int or i<0 for i in available):
        raise ValueError('Invalid calibrated view IDs')
    feedback=dict(feedback);checks=feedback.get('visible_part_checks',[])
    visible=[c for c in checks if evidence_status(c)=='visible']
    unknown=[c for c in checks if evidence_status(c) in ('unseen','occluded')]
    malformed=any(evidence_status(c) not in ('visible','unseen','occluded') for c in checks)
    malformed|=any(not c.get('view_ids') or any(type(i) is not int or i not in available for i in c['view_ids']) for c in visible)
    reason=None
    if malformed:reason='Visible-part audit contains invalid or absent supporting view IDs.'
    elif require_visible_audit and not visible:reason='No actually visible part was audited.'
    elif any(c.get('matches_visible_evidence') is not True for c in visible):reason='At least one visible part was reported geometrically mismatched.'
    if reason:feedback.update(visible_geometry_acceptable=False,complete=False,quality_gate=reason)
    if unknown:
        feedback['complete']=False
        feedback['unresolved_parts']=[c.get('part','unnamed') for c in unknown]
    if 'appearance_checks' in feedback:
        appearance=feedback['appearance_checks'];seen=[c for c in appearance if evidence_status(c)=='visible']
        invalid=any(evidence_status(c) not in ('visible','unseen','occluded') for c in appearance)
        invalid|=any(not c.get('view_ids') or any(type(i) is not int or i not in available for i in c['view_ids']) for c in seen)
        accepted=bool(seen) and not invalid and all(c.get('matches_visible_evidence') is True for c in seen)
        feedback['visible_appearance_acceptable']=accepted
        if not accepted:
            feedback['complete']=False
            feedback['appearance_gate']='Visible appearance is mismatched or its supporting view audit is missing/invalid.'
            decision=feedback.get('completion_assessment',{})
            if decision.get('next_action')=='finish':
                feedback['completion_assessment']={**decision,'next_action':'edit','useful_asset_ready':False,
                    'reason':'Repair the named visible appearance mismatches before finishing.'}
        if any(evidence_status(c) in ('unseen','occluded') for c in appearance):feedback['complete']=False
    if require_view_coverage:
        def unaudited(rows):
            cited={i for row in rows for i in row.get('view_ids',[]) if type(i) is int and i in available}
            return sorted(available-cited)
        missing_shape=unaudited(checks);missing_color=unaudited(feedback.get('appearance_checks',[]))
        feedback['observation_review']={'unaudited_geometry_view_ids':missing_shape,
            'unaudited_appearance_view_ids':missing_color,
            'geometry_verdict_before_coverage':feedback.get('visible_geometry_acceptable'),
            'scope':'Every supplied calibrated photograph needs an explicit part judgment, including occlusion/uncertainty. Citation coverage is not proof of correct visual reasoning.'}
        feedback['observation_review_required']=bool(missing_shape or missing_color)
        if missing_shape:
            feedback.update(visible_geometry_acceptable=False,complete=False,
                quality_gate='Provided views lack geometry review: '+str(missing_shape)+'. Inspect these photos; do not treat omitted rear/side evidence as a pass.')
        if missing_color:feedback.update(visible_appearance_acceptable=False,complete=False)
        if missing_shape or missing_color:
            decision=feedback.get('completion_assessment',{})
            if decision.get('next_action')=='finish':
                feedback['completion_assessment']={**decision,'next_action':'edit','useful_asset_ready':False,
                    'reason':'Review the omitted acquired views before accepting shape/appearance; no new image is needed merely to review an existing one.'}
    return feedback
