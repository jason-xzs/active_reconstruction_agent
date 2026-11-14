"""Preflight bounded Cartesian camera routes around a measured focus."""
import numpy as np
from motion.dual_arm_safety import held_route_rejection


class ObserverRouteUnavailable(ValueError):
    def __init__(self, rejected):
        super().__init__('No feasible direct or bounded observer route')
        self.rejected = rejected


def observer_routes(eye,goal,focus,*,expanded=False):
    eye,goal,focus=map(lambda x:np.asarray(x,float),(eye,goal,focus))
    if not np.isfinite(np.concatenate([eye,goal,focus])).all():raise ValueError('Invalid observer coordinates')
    if min(np.linalg.norm(eye-focus),np.linalg.norm(goal-focus))<.05:raise ValueError('Invalid observer distance')
    routes=[('direct',[goal])]
    for extra in (.03,.06):
        outward=lambda p:p+extra*(p-focus)/np.linalg.norm(p-focus)
        routes.append((f'radial_{extra:.2f}',[outward(eye),outward(goal),goal]))
    if not expanded:return routes
    # Straight chords can pass through a holder/arm even when both optical
    # endpoints are feasible. Bounded raised bridges and spherical arcs offer
    # different path homotopies; every sampled joint still needs the SAME gate.
    for height in (.06,.12):
        lift=np.array([0.,0.,height])
        routes.append((f'raised_{height:.2f}',[eye+lift,goal+lift,goal]))
    start,end=eye-focus,goal-focus
    r0,r1=np.linalg.norm(start),np.linalg.norm(end);u,v=start/r0,end/r1
    angle=float(np.arccos(np.clip(u@v,-1,1)))
    if 1e-5<angle<np.pi-1e-5:
        fractions=np.linspace(0,1,max(2,int(np.ceil(angle/np.radians(10))))+1)
        for extra in (0.,.04):
            points=[]
            if extra:points.append(focus+(r0+extra)*u)
            for t in fractions[1:]:
                direction=(np.sin((1-t)*angle)*u+np.sin(t*angle)*v)/np.sin(angle)
                points.append(focus+((1-t)*r0+t*r1+extra)*direction)
            points.append(goal)
            routes.append((f'arc_{extra:.2f}',points))
    return routes


def plan_observer_detour(ik,safety,roots,left,right,eye,goal,focus,*,expanded=False):
    eye,goal,focus=map(lambda x:np.asarray(x,float),(eye,goal,focus))
    left=np.asarray(left);right=np.asarray(right)
    routes=observer_routes(eye,goal,focus,expanded=expanded)
    rejected=[]
    for name,waypoints in routes:
        position=eye.copy();previous=right.copy();samples=0;minimum=float('inf')
        try:
            for waypoint in waypoints:
                origin=position.copy();count=max(1,int(np.ceil(np.linalg.norm(waypoint-origin)/.015)))
                for fraction in np.linspace(0,1,count+1)[1:]:
                    position=origin+fraction*(waypoint-origin)
                    following=ik.solve(previous,position,focus,*roots[1])['joints']
                    n=max(2,int(np.max(abs(following-previous))/.025)+1)
                    for alpha in np.linspace(0,1,n):
                        check=safety.check(left,previous+alpha*(following-previous));samples+=1
                        minimum=min(minimum,check['inter_arm_clearance_m'])
                        if held_route_rejection(check):raise ValueError(held_route_rejection(check))
                    previous=following
        except ValueError as error:
            rejected.append(dict(route=name,reason=str(error)));continue
        return dict(route=name,waypoints=[p.tolist() for p in waypoints],rejected=rejected,
            path_samples=samples,minimum_inter_arm_clearance_m=minimum,GT_read=False,
            scope='Sampled robot kinematics only; actual motion still checks visibility, clearance, joint tracking and sensor registration.')
    raise ObserverRouteUnavailable(rejected)
