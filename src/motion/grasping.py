"""Bounded grasp attempts and lift verification, independent of Isaac Sim.

The caller supplies image-derived lift/hold checks and measured gripper state.
The policy chooses each new attempt using images and the failed-attempt history.
"""
from dataclasses import dataclass, field

GRASP_PHASES = [("approach", 280), ("inspect_grasp", 1800), ("descend", 220), ("close", 100), ("lift", 260)]
RECOVERY_PHASES = [("recover_open", 60), ("retreat", 220), ("observe", 120)]


def insert_preclosure_recovery(phases, index, close_steps, state, recoveries,
                              *, enabled=True, grasp_commanded=False):
    """Retry observation once with open fingers before the same close stage.

    This changes only the schedule. It never certifies a pose or chooses a
    camera/grasp; the Agent and fresh registration still supply those.
    """
    if (not enabled or grasp_commanded or recoveries >= 1
            or (state.get('tracking_valid') is True
                and state.get('registration_valid') is True)):
        return False
    if phases[index][0] != 'close' or close_steps <= 0:
        raise ValueError('Preclosure recovery requires an active close stage')
    phases[index:index + 1] = [('recover_preclosure', 1200), ('close', close_steps)]
    return True


def fingers_open_in_phase(phase, grasp_commanded):
    return phase in ('home', 'bootstrap', 'park_observer', 'inspect_grasp',
                     'recover_preclosure', 'approach', 'descend',
                     'recover_open', 'retreat', 'observe') or (
                         phase == 'close' and not grasp_commanded)


@dataclass
class GraspAttempts:
    max_attempts: int = 3
    stable_steps_required: int = 12
    history: list[dict] = field(default_factory=list)
    selected: dict | None = None
    stable_steps: int = 0

    def candidates(self) -> list[dict]:
        failed = {row["candidate_id"] for row in self.history}
        poses = [("center", 0.075, 0.0, 0.0), ("high", 0.095, 0.0, 0.0),
                 ("low", 0.055, 0.0, 0.0), ("left", 0.065, -0.008, 0.0),
                 ("right", 0.065, 0.008, 0.0), ("front", 0.065, 0.0, -0.008),
                 ("back", 0.065, 0.0, 0.008)]
        # First attempt preserves the original candidates. Lateral alternatives
        # become available after failure; a failed candidate cannot be repeated.
        if not self.history:
            poses = poses[:3]
        return [{"candidate_id": "grasp_" + name, "tool": "grasp_object", "arm": "left",
                 "grasp_offset_z": z, "grasp_offset_xy": [x, y]}
                for name, z, x, y in poses if "grasp_" + name not in failed]

    def begin(self, candidate: dict) -> None:
        if self.selected is not None or len(self.history) >= self.max_attempts:
            raise RuntimeError("No new grasp attempt is allowed")
        if candidate.get("policy_source") in ("code_as_policies_astra", "code_as_policies_reused_program", "codex_harness_control_program"):
            import math
            z = candidate["grasp_offset_z"]; xy = candidate["grasp_offset_xy"]
            if len(xy) != 2 or not .045 <= z <= .105 or not all(math.isfinite(v) and abs(v) <= .025 for v in xy):
                raise ValueError("Generated grasp outside workspace")
        elif candidate.get("policy_source") == "direct_agent_cartesian":
            import math
            z = candidate["grasp_offset_z"]; xy = candidate["grasp_offset_xy"]
            if len(xy) != 2 or not .02 <= z <= .25 or not all(math.isfinite(v) and abs(v) <= .12 for v in xy):
                raise ValueError("Direct grasp action outside bounded workspace")
        elif candidate["candidate_id"] not in {c["candidate_id"] for c in self.candidates()}:
            raise ValueError("Invalid or previously failed grasp candidate")
        self.selected = candidate.copy()
        self.stable_steps = 0

    def observe_hold(self, lifted_and_near_hand: bool) -> bool:
        self.stable_steps = self.stable_steps + 1 if lifted_and_near_hand else 0
        return self.stable_steps >= self.stable_steps_required

    def finish(self, step: int, lift_m: float) -> str:
        if self.selected is None:
            raise RuntimeError("Cannot verify a grasp that was not attempted")
        success = self.stable_steps >= self.stable_steps_required
        self.history.append({"attempt": len(self.history) + 1, **self.selected,
                             "step": step, "success": success, "lift_m": lift_m,
                             "stable_steps": self.stable_steps,
                             "verifier": "visual_pose_lift_and_measured_gripper"})
        self.selected = None
        return "proceed" if success else ("retry" if len(self.history) < self.max_attempts else "failed")


def advance_after_lift(phases: list[tuple[str, int]], index: int, outcome: str) -> bool:
    """Return whether the episode may continue; insert recovery before capture."""
    if outcome == "failed":
        return False
    if outcome == "retry":
        phases[index + 1:index + 1] = RECOVERY_PHASES + GRASP_PHASES
    elif outcome != "proceed":
        raise ValueError(outcome)
    return True


@dataclass
class MotionProgress:
    """Bound simulator work when a commanded stage makes no measured progress."""
    stall_steps: int = 96
    stage: object = None
    best_error: float = float('inf')
    last_progress: int = 0

    def stalled(self,stage,step,error,moving=True):
        if stage!=self.stage:
            self.stage=stage;self.best_error=float('inf');self.last_progress=step
        if not moving:
            self.last_progress=step;return False
        if error<self.best_error-.002:
            self.best_error=error;self.last_progress=step
        return error>.018 and step-self.last_progress>=self.stall_steps


def bounded_regrasp_offset(width_m,requested_m=.008,opening_m=.08,margin_m=.003):
    """Measured grasp width is a conservative aperture constraint, not shape GT."""
    import math
    if not all(math.isfinite(v) for v in (width_m,requested_m,opening_m,margin_m)):
        raise ValueError('Nonfinite grasp geometry')
    if not 0<width_m<opening_m or not .004<=abs(requested_m)<=.012:
        raise ValueError('Invalid grasp width or offset')
    available=(opening_m-width_m)/2-margin_m
    if available<.004:raise ValueError('Insufficient gripper aperture for a shifted grasp')
    return math.copysign(min(abs(requested_m),available),requested_m)


def plan_place_regrasp(safety,left,right,placement_left,placement_right=None,offset_m=.008,grasp_width_m=None):
    """Bounded simulation test: return to the recorded support corridor, release,
    withdraw, translate the grasp, and lift. RGB must authorize state changes.
    The placement joint pose is an explicit historical motor prior, not GT.
    """
    import numpy as np
    if grasp_width_m is None:raise ValueError('Regrasp needs measured held gripper width')
    requested_offset=offset_m;offset_m=bounded_regrasp_offset(grasp_width_m,offset_m)
    ik=safety.ik;roots=safety.roots
    placement=ik.link_transforms(placement_left,*roots[0])['panda_hand']
    if placement[2,3]<.867:raise ValueError('Placement hand below grasp workspace')
    rotation=placement[:3,:3];position=placement[:3,3]
    jaw=rotation[:,1].copy();jaw[2]=0
    if np.linalg.norm(jaw)<.9:raise ValueError('Placement grasp closing axis must be near horizontal')
    shift=jaw/np.linalg.norm(jaw)*offset_m
    withdrawn=ik.solve_hand(placement_left,position+[0,0,.08],rotation,*roots[0])
    shifted=ik.solve_hand(withdrawn,position+shift+[0,0,.08],rotation,*roots[0])
    closing=ik.solve_hand(shifted,position+shift,rotation,*roots[0])
    lifted=ik.solve_hand(closing,position+shift+[0,0,.14],rotation,*roots[0])
    sequence=[];previous=np.asarray(left).copy();previous_right=np.asarray(right).copy()
    right=np.asarray(placement_right if placement_right is not None else right)
    requests=[('place_on_support',placement_left,0.,48,{'require_table_support':True}),
        ('release',placement_left,.04,96,{'detach_after':True}),
        ('withdraw_open_hand',withdrawn,.04,48,{}),('shift_grasp',shifted,.04,48,{}),
        ('approach_new_grasp',closing,.04,48,{}),('close_new_grasp',closing,0.,96,{'attach_after':True}),
        ('lift_new_grasp',lifted,0.,144,{'verify_lift':True})]
    for label,goal,opening,dwell,flags in requests:
        corridor=check_place_path(safety,previous,previous_right,goal,right)
        if not corridor['safe']:raise ValueError('Place/regrasp contact corridor failed: '+label)
        sequence.append({'stage':label,'left':np.asarray(goal).copy(),'right':np.asarray(right).copy(),
            'requested_grasp_offset_m':requested_offset,'applied_grasp_offset_m':offset_m,
            'measured_grasp_width_m':grasp_width_m,
            'opening_per_finger_m':opening,'dwell_steps':dwell,**flags,
            'safety':corridor,
            'contact_policy':'Bounded left-finger envelope exception at known table; no exception for nonfinger robot links.'})
        previous=np.asarray(goal).copy();previous_right=right.copy()
    return sequence


def check_place_path(safety,left,right,goal_left,goal_right):
    """Same bounded table-contact policy for placement and its checked return."""
    import numpy as np
    left,right,goal_left,goal_right=map(np.asarray,(left,right,goal_left,goal_right))
    count=max(2,int(np.ceil(max(np.max(np.abs(goal_left-left)),np.max(np.abs(goal_right-right)))/.02))+1)
    checks=[]
    for alpha in np.linspace(0,1,count):
        q=left+(goal_left-left)*alpha;qr=right+(goal_right-right)*alpha
        check=check_place_state(safety,q,qr)
        checks.append(check)
        if not check['safe']:return check
    return min(checks,key=lambda c:c['inter_arm_clearance_m'])


def check_place_state(safety,left,right):
    """Use the same contact corridor for planned and measured robot states.

    Table support of the object is validated separately from registered RGB.
    A stale attached-object sphere must not stand in for a released object.
    """
    import numpy as np
    check=safety.check(left,right)
    centers,radii,labels=safety.envelopes(left,0)
    solid=np.array([x not in ('panda_link0','fingers') for x in labels])
    nonfinger=float(np.min(centers[solid,2]-radii[solid]-.75))
    rc,rr,rl=safety.envelopes(right,1);right_solid=np.array(rl)!='panda_link0'
    right_table=float(np.min(rc[right_solid,2]-rr[right_solid]-.75))
    hand=safety.ik.link_transforms(left,*safety.roots[0])['panda_hand']
    return dict(check,safe=bool(check['inter_arm_clearance_m']>=safety.margin
        and check['self_clearance_m']>=.015 and check['table_clearance_m']>=-.012
        and nonfinger>=.008 and right_table>=.008 and hand[2,3]>=.867),
        left_nonfinger_table_clearance_m=nonfinger,right_table_clearance_m=right_table,
        contact_policy='Only left finger envelopes may overlap table by <=12 mm; simulation primitive.')
