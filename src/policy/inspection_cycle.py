"""When to request asset review, and how a bounded inspection may end.

Scheduling is independent of the decision maker. The model supplies an evidence
action; reaching a view quota cannot substitute for that review finishing.
"""


def review_due(policy, completed_views, maximum_views, initial_sweep_views):
    if policy == 'milestones':
        return completed_views in (0, 1, maximum_views)
    if policy == 'after_sweep':
        if not 1 <= initial_sweep_views <= maximum_views:
            raise ValueError('Initial sweep must fit within the total view budget')
        return completed_views >= initial_sweep_views
    raise ValueError('Unknown reconstruction review policy')


def inspection_failure(completed_views, maximum_views, *, reconstruction_enabled, evidence_action):
    if evidence_action == 'finish' and reconstruction_enabled:
        return None
    if completed_views < maximum_views:
        return f'inspection_plan_incomplete_{completed_views}_of_{maximum_views}'
    if reconstruction_enabled:
        return 'reconstruction_unresolved_at_view_budget'
    return None


def review_candidate(modeled_records, records, completed_views, remaining_rounds,
                     *, initial_sweep_views=0, acquisition_blocked=False):
    """Offer a non-motion action only for new, retained sensor evidence.

    Motion keyframes are real measurements even when a later waypoint fails.
    Never offer a repeated same-evidence review here; bounded edits belong to
    OnlineReconstructor.update_for_action.
    """
    from policy.online_reconstruction import pending_measurements
    if completed_views < 1 or remaining_rounds < 1:
        return None
    first_review=not modeled_records
    if first_review and completed_views<initial_sweep_views and not acquisition_blocked:
        return None
    pending = pending_measurements(modeled_records, records, [])
    if not pending:
        return None
    return dict(candidate_id='review_asset', action='review_asset',
                new_registered_observations=len(pending),
                initial_sweep_views=initial_sweep_views,
                early_first_review_due_to_blocked_acquisition=bool(first_review and completed_views<initial_sweep_views),
                description='Pause robot motion and reconstruct/review the acquired evidence now. '
                'The review may request an edit, another observation, or finish. '
                'This action does not count as a captured view or a quality pass.')
