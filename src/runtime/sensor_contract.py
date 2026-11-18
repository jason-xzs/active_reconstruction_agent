"""Entry-point guard: a legacy executor must never run under an unknown-pose label."""


def validate_sensor_contract(policy, mode, task, view_policy='agent', acquisition_space='free'):
    if mode == 'legacy-geometry':
        return
    if mode not in ('uncalibrated', 'rgb-proprio'):
        raise ValueError('Unknown sensor contract')
    if policy not in ('codex-harness','code-as-policies'):
        raise ValueError('This policy has no unknown-extrinsic executor yet. '
                         'Use codex-harness; legacy-geometry is historical reproduction only.')
    if task not in ('grasp','full'):raise ValueError('Unknown episode task')
    if acquisition_space not in ('free','rotation-grid'):raise ValueError('Unknown acquisition action space')
    if acquisition_space=='rotation-grid' and (mode!='uncalibrated' or task!='full'):
        raise ValueError('Rotation-grid comparison requires a full RGB-D task')
    if view_policy!='agent' and not (acquisition_space=='rotation-grid' and view_policy in ('uniform','rotation_diversity')):
        raise ValueError('This acquisition baseline is not implemented in the unknown-extrinsic executor. '
                         'Use view-policy=agent; do not label agent actions as uniform or angular_nbv.')
    if mode=='rgb-proprio' and task=='full':
        raise ValueError('RGB-only control ablation has no depth reconstruction stream; use uncalibrated for the full RGB-D task')
