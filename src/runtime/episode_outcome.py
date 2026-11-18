"""Separate tool termination from the required acquisition contract and quality."""


def control_outcome(*, full, stop, claimed_held, asset_available, missing_cameras):
    tools_finished = bool(full and stop == 'codex_workflow_finished' and claimed_held and asset_available)
    completed = tools_finished and not missing_cameras
    grasp_finished = bool(not full and claimed_held and stop == 'codex_grasp_handoff')
    status = ('completed' if completed else 'protocol_incomplete' if tools_finished else
              'agent_reported_grasp_complete' if grasp_finished else 'failed')
    reason = 'missing_required_camera_measurements' if tools_finished and missing_cameras else stop
    return dict(episode_status=status, workflow_completed=completed,
                tool_workflow_completed=tools_finished, exit_code=0 if completed or grasp_finished else 2,
                failure_reason=reason)
