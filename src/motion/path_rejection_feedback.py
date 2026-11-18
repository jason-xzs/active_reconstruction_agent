"""Explain the existing RGB-control path guards without changing their limits."""
LIMITS={'inter_arm_clearance_m':.025,'self_clearance_m':0.,'table_clearance_m':-.015}


def explain(check,alpha,moving_arm):
    failed=[dict(constraint=key,measured_m=float(check[key]),minimum_m=limit) for key,limit in LIMITS.items() if check[key]<limit]
    return dict(path_fraction=float(alpha),moving_arm=moving_arm,violations=failed,
        closest_inter_arm_pair=dict(left=check.get('closest_pair',[None,None])[0],right=check.get('closest_pair',[None,None])[1]),
        closest_self_pair=check.get('self_closest_pair'),
        scope='Robot collision-envelope prediction, not target geometry or camera calibration. No motion was executed for this rejected path.',
        instruction='Use the violated constraint, not an undifferentiated IK failure. For inter-arm interference consider a different route/orientation or repositioning the idle arm using current robot state and images. All new motions still require the same checks.')
