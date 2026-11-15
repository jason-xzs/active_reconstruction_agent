"""Observation acceptance from measured camera stability, not exact goal replay."""
from collections import deque
import numpy as np


class RegistrationMotionGate:
    """Stop on registration loss, resample, then return once to a verified pose.

    The caller must collision-check the return path and keep the gripper closed.
    Reaching that pose is not recovery: two fresh RGB registrations are required.
    """
    def __init__(self):
        self.mode='idle';self.last_step=-1;self.last_good=None;self.frozen=None
        self.good=0;self.bad=0;self.started=None;self.reason=None;self.return_stable=0

    def begin(self,step,registered,joints):
        self.__init__();self.last_step=step
        self.mode='moving' if registered else 'failed'
        self.reason=None if registered else 'initial_registration_missing'
        if registered:self.last_good=np.asarray(joints).copy()

    def observe(self,step,registered,joints):
        if step<=self.last_step:return self.mode
        self.last_step=step
        if self.mode=='moving' and not registered:
            self.mode='paused';self.frozen=np.asarray(joints).copy();self.started=step;self.good=self.bad=0
        elif self.mode in ('paused','verify'):
            self.good=self.good+1 if registered else 0
            self.bad=self.bad+1 if not registered else 0
            if self.good>=2:self.mode='moving' if self.mode=='paused' else 'recovered'
            elif self.bad>=2:
                self.mode='returning' if self.mode=='paused' and self.last_good is not None else 'failed'
                self.reason='registration_lost_after_return' if self.mode=='failed' else 'reobserve_failed'
        return self.mode

    def checkpoint(self,joints):
        if self.mode!='moving':raise ValueError('Cannot checkpoint an unregistered motion')
        self.last_good=np.asarray(joints).copy()

    def returned(self,step):
        if self.mode!='returning':raise ValueError('No return requested')
        self.mode='verify';self.good=self.bad=self.return_stable=0;self.last_step=step

    def return_settled(self,joints,required=24):
        """Count return settling independently of the interrupted capture goal.

        Called once per physics step. Arrival only authorizes fresh registration
        checks; it does not itself declare recovery.
        """
        settled=(self.mode=='returning' and self.last_good is not None
                 and np.max(np.abs(np.asarray(joints)-self.last_good))<.018)
        self.return_stable=self.return_stable+1 if settled else 0
        return self.return_stable>=required

    def goal(self,normal):
        if self.mode=='paused':return self.frozen
        if self.mode in ('returning','verify','recovered'):return self.last_good
        return np.asarray(normal)

    def expired(self,step):
        return self.mode not in ('idle','moving','recovered') and self.started is not None and step-self.started>480


class TrackingCadence:
    """Bound image motion between RGB tracking packets using calibration/FK.

    This schedules observations, not a tracking-success or visibility
    certificate. The rigid hand prior predicts motion; RGB must still verify it.
    """
    def __init__(self,min_steps=8,max_steps=48,motion_pixels=16.,radius_m=.04):
        if not 1<=min_steps<=max_steps or not np.isfinite([motion_pixels,radius_m]).all() or min(motion_pixels,radius_m)<=0:
            raise ValueError('Invalid tracking cadence limits')
        self.min_steps=min_steps;self.max_steps=max_steps;self.motion_pixels=motion_pixels
        self.points=np.vstack((np.zeros((1,3)),np.eye(3)*radius_m,-np.eye(3)*radius_m))
        self.last_step=None;self.object_pose=None;self.hand_pose=None;self.pixels=None;self.visible=None

    def project(self,pose,eye,rotation,intrinsics,image_shape):
        world=self.points@pose[:3,:3].T+pose[:3,3]
        pc=(world-np.asarray(eye))@np.asarray(rotation)
        fx,fy,cx,cy=intrinsics;h,w=image_shape
        uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*[fx,fy]+[cx,cy]
        valid=(pc[:,2]>.01)&np.isfinite(uv).all(1)&(uv[:,0]>=1)&(uv[:,0]<w-1)&(uv[:,1]>=1)&(uv[:,1]<h-1)
        return uv,valid

    def captured(self,step,object_pose,hand_pose,eye,rotation,intrinsics,image_shape):
        self.last_step=int(step)
        self.object_pose=np.asarray(object_pose).copy() if object_pose is not None else None
        self.hand_pose=np.asarray(hand_pose).copy() if hand_pose is not None else None
        self.pixels=None;self.visible=None
        if self.object_pose is not None:
            self.pixels,self.visible=self.project(self.object_pose,eye,rotation,intrinsics,image_shape)

    def decision(self,step,hand_pose,eye,rotation,intrinsics,image_shape):
        elapsed=self.max_steps if self.last_step is None else int(step)-self.last_step
        shift=0.;common=0;reacquired=False;visibility_reduced=False
        if self.object_pose is not None:
            pose=self.object_pose
            if self.hand_pose is not None and hand_pose is not None:
                pose=np.asarray(hand_pose)@np.linalg.inv(self.hand_pose)@pose
            uv,visible=self.project(pose,eye,rotation,intrinsics,image_shape)
            shared=visible&self.visible;common=int(shared.sum())
            if common>=3:shift=float(np.quantile(np.linalg.norm(uv[shared]-self.pixels[shared],axis=1),.9))
            reacquired=bool(visible.sum()>=3 and self.visible.sum()<3)
            visibility_reduced=bool(self.visible.sum()>=3 and visible.sum()<self.visible.sum())
        due=elapsed>=self.max_steps or (elapsed>=self.min_steps and (shift>=self.motion_pixels or reacquired or visibility_reduced))
        return {'due':bool(due),'elapsed_steps':elapsed,'predicted_pixel_motion_p90':shift,
            'common_projection_samples':common,'predicted_target_reentered_frame':reacquired,
            'predicted_projection_support_reduced':visibility_reduced,
            'reason':'not_due' if not due else 'maximum_interval' if elapsed>=self.max_steps else 'image_motion' if shift>=self.motion_pixels else 'reentered_frame' if reacquired else 'projection_support_reduced',
            'scope':'Calibrated projected support points with a rigid hand-motion hypothesis, no GT. Does not certify feature tracks or absence of occlusion.'}


class CaptureReadiness:
    def __init__(self, samples=4):
        self.history=deque(maxlen=samples)
        self.view_id=None

    def update(self,view_id,eye,rotation,*,motion_finished,position_error,pointing_error,requested_eye=None,focus=None):
        if view_id!=self.view_id or not motion_finished:
            self.history.clear();self.view_id=view_id
        self.history.append((np.asarray(eye).copy(),np.asarray(rotation).copy()))
        settled=False;translation=float('inf');angle=float('inf')
        if len(self.history)==self.history.maxlen:
            translation=max(float(np.linalg.norm(p-eye)) for p,_ in self.history)
            angle=max(float(np.degrees(np.arccos(np.clip((np.trace(r.T@rotation)-1)/2,-1,1)))) for _,r in self.history)
            settled=translation<.001 and angle<.3
        # A stable calibrated image is useful even when a contact/servo offset
        # leaves the requested Cartesian position slightly unmet. Bounds here
        # govern image acquisition only; collision/standoff gates remain intact.
        goal_valid=position_error<.035;goal_details={}
        if requested_eye is not None and focus is not None:
            measured=np.asarray(eye)-focus;requested=np.asarray(requested_eye)-focus
            distance=float(np.linalg.norm(measured));requested_distance=float(np.linalg.norm(requested))
            direction_error=float(np.degrees(np.arccos(np.clip(measured@requested/max(distance*requested_distance,1e-12),-1,1))))
            relative_distance_error=abs(distance-requested_distance)/max(requested_distance,1e-12)
            goal_valid=direction_error<10 and relative_distance_error<.15 and min(distance,requested_distance)>.01
            goal_details={'optical_direction_goal_error_deg':direction_error,'relative_standoff_goal_error':relative_distance_error,
                'optical_goal_limits':{'direction_deg':10,'relative_standoff':.15}}
        ready=bool(motion_finished and settled and goal_valid and pointing_error<7)
        return {'ready':ready,'measured_settled':settled,'window_translation_m':translation,
            'window_rotation_deg':angle,'position_goal_error_m':float(position_error),
            **goal_details,
            'acceptance_basis':'measured_stable_camera_with_validated_RGB_capture'}
