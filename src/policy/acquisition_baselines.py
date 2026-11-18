"""Nonlearned selection within the shared measured/kinematic candidate pool."""
import math
from harness.programs import control_action
from policy.code_policy import ExplorationUnavailable


def select_view(observation, method):
    if method not in ('uniform', 'angular_nbv'):
        raise ValueError('Unknown acquisition baseline')
    planning=observation.get('model_guided_reachable_views') or {}
    candidates=planning.get('feasible_requests',[])+planning.get('reorientation',{}).get('options',[])
    # Previously submitted poses include failed motions. Reissuing the same
    # endpoint cannot repair a failed route; keep that failure in the episode.
    previous=observation.get('previous_views',[])
    def values(row):
        return tuple(float(row.get(k,observation.get(k,0))) for k in
            ('holding_tilt_deg','holding_yaw_deg','azimuth_deg','elevation_deg','distance_m'))
    def repeated(row):
        return any(all(abs(x-y)<eps for x,y,eps in zip(values(row),values(old),(3,3,5,5,.02))) for old in previous)
    candidates=[r for r in candidates if not repeated(r)]
    index=observation['view_id'];count=observation['view_budget']
    # Fibonacci directions are declared before results, in the initialized
    # measured object frame. This is projected-uniform, not a free-camera oracle.
    z=1-2*(index+.5)/count;angle=index*math.pi*(3-math.sqrt(5))
    target=(math.sqrt(1-z*z)*math.cos(angle),math.sqrt(1-z*z)*math.sin(angle),z)
    def score(row):
        evidence=row.get('view_evidence',{})
        if method=='angular_nbv':return float(evidence.get('nearest_acquired_direction_deg') or 0)
        return sum(x*y for x,y in zip(target,evidence.get('camera_direction_object',(0,0,0))))
    rejected=[]
    for row in sorted(candidates,key=score,reverse=True):
        tilt=float(row.get('holding_tilt_deg',observation.get('holding_tilt_deg',0)))
        yaw=float(row.get('holding_yaw_deg',observation.get('holding_yaw_deg',0)))
        args=[row['azimuth_deg'],row['elevation_deg'],row['distance_m']]
        reason=method+' measured candidate selection'
        turn=max(abs(tilt-observation.get('holding_tilt_deg',0)),abs(yaw-observation.get('holding_yaw_deg',0)))>=3
        code=(f'reorient_and_observe({tilt!r}, {args[0]!r}, {args[1]!r}, {args[2]!r}, {reason!r}, yaw_deg={yaw!r})'
              if turn else f'observe_object({args[0]!r}, {args[1]!r}, {args[2]!r}, {reason!r})')
        try:action=control_action(code,observation)
        except ValueError as exc:rejected.append(str(exc));continue
        return {**action,'policy_source':method+'_shared_candidate_pool',
                'selection_score':score(row),'uniform_target_direction':list(target) if method=='uniform' else None,
                'selection_rejections':rejected,'GT_used':False}
    raise ExplorationUnavailable('No untried valid candidate in shared bounded search')
