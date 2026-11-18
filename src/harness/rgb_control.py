"""RGB + robot proprioception contract. No target localization or camera calibration."""
from copy import deepcopy
from pathlib import Path
import math

STATE_KEYS = ('physics_step', 'timestamp_s', 'left_joints_rad', 'right_joints_rad',
              'left_hand_pose_world', 'right_hand_pose_world', 'left_gripper_opening_m',
              'right_gripper_opening_m', 'last_action_feedback')
STATE_KEYS += tuple(name+suffix for name in ('left','right') for suffix in (
    '_joint_targets_rad','_joint_velocities_rad_s','_finger_velocities_m_s','_gripper_command_m'))
OBS_KEYS = ('phase', 'task', 'robot', 'coordinate_frame', 'table_height_m',
            'workspace_m', 'maximum_translation_m', 'hand_geometry', 'last_action_feedback',
            'remaining_decisions', 'input_contract', 'image_order', 'depth_inspection_available',
            'camera_purpose','task_stage','capture_count','capture_limit','asset_status','recent_actions','grasp_attempts_remaining','grasp_retry_history',
            'home_hand_poses_world','target_description','robot_hardware','grasp_evidence_reviewed','acquisition_protocol',
            'decision_correction','transport_retry','held_motion_path_limits')


def robot_state(state):
    return {k: deepcopy(state[k]) for k in STATE_KEYS if k in state}


def observation_packet(observation):
    return {k: deepcopy(observation[k]) for k in OBS_KEYS if k in observation}


def identity_reference_context(reference, previous, current, camera_names):
    """Keep the initial top RGB as identity evidence, never as current geometry."""
    prefix=[reference] if reference is not None and reference not in previous+current else []
    order=(['initial top reference: target identity only, NOT current state'] if prefix else [])
    order+=([f'previous {n}' for n in camera_names] if previous else [])
    order+=[f'current {n}' for n in camera_names]
    # Rejected/no-motion decisions can reuse the exact same saved frame. Keep
    # both temporal labels while sending that image once, without dropping a
    # current camera or weakening the target-identity reference.
    images=[];labels=[];indices={}
    for path,label in zip(prefix+previous+current,order):
        key=str(path)
        if key in indices:labels[indices[key]]+='; '+label+' (same saved frame)'
        else:indices[key]=len(images);images.append(path);labels.append(label)
    return images,labels


def model_image_paths(observation, image_paths, purpose):
    """Validate the exact transmitted list; never silently drop current sensors."""
    paths=[Path(p) for p in image_paths]
    if 'image_order' in observation and len(observation['image_order'])!=len(paths):
        raise ValueError('Model image/label count mismatch; no images may be silently truncated')
    forbidden='wrist_right' if purpose=='manipulation' else 'wrist_left'
    if any(forbidden in p.name for p in paths):raise ValueError('Cross-purpose model image input')
    return paths


def control_namespace(observation, pending):
    def append(action):
        if pending: raise ValueError('One physical action per fresh RGB observation')
        from policy.unknown_rotation_grid import validate_grid_action
        validate_grid_action(action,observation.get('acquisition_protocol'))
        pending.append(action)

    def move_arm(arm, position_xyz, quaternion_wxyz, reason):
        if arm not in ('left', 'right'): raise ValueError('Unknown arm')
        if len(position_xyz) != 3 or len(quaternion_wxyz) != 4:
            raise ValueError('Expected xyz and wxyz')
        p = [float(x) for x in position_xyz]; q = [float(x) for x in quaternion_wxyz]
        if not all(math.isfinite(x) for x in p+q): raise ValueError('Nonfinite pose')
        norm = math.sqrt(sum(x*x for x in q))
        if abs(norm-1) > .02: raise ValueError('Quaternion must have unit length')
        bounds = observation['workspace_m'][arm]
        if any(not lo <= value <= hi for value, (lo, hi) in zip(p, bounds)):
            raise ValueError('Pose exceeds fixed robot workspace')
        append(dict(tool='move_arm', arm=arm, position_xyz=p,
                    quaternion_wxyz=[x/norm for x in q], reason=str(reason)))

    def set_gripper(arm, opening_m, reason):
        if arm not in ('left', 'right'): raise ValueError('Unknown arm')
        opening = float(opening_m)
        if not math.isfinite(opening) or not 0 <= opening <= .08:
            raise ValueError('Gripper opening outside 0..0.08 m')
        append(dict(tool='set_gripper', arm=arm, opening_m=opening, reason=str(reason)))

    def finish_grasp(held, reason):
        if observation.get('task_stage','grasp')!='grasp':raise ValueError('Not in grasp camera context')
        if type(held) is not bool: raise ValueError('held must be a visual judgment boolean')
        if held and observation.get('grasp_evidence_reviewed') is False:
            raise ValueError('Use inspect_grasp_evidence to compare pre-closure and current target evidence before reporting held')
        append(dict(tool='finish_grasp', held=held, reason=str(reason),
                    acceptance_source='codex_RGB_judgment', independent_acceptance=False))

    def begin_grasp(reason):
        if observation.get('task_stage') not in ('tabletop','held_inspection'):raise ValueError('Only switch from reconstruction camera context')
        if observation.get('capture_count',0)<1:raise ValueError('Save at least one top/right observation before grasping')
        append(dict(tool='begin_grasp',reason=str(reason)))

    return dict(move_arm=move_arm, set_gripper=set_gripper, finish_grasp=finish_grasp,begin_grasp=begin_grasp)


PROMPT = """You control a robot from top/left-wrist RGB and robot proprioception.
No segmentation, target world coordinates, object sizes, camera extrinsics or
hand-eye calibration are provided. Never invent a calibrated camera transform.
If depth_inspection_available=true, inspect_depth_many(samples=[{camera,
pixel_xy_1000}, ...]) returns measured camera-Z at YOUR selected image pixels,
not world coordinates. Batch the object and gripper pixels (at most 8) into one
call, then use the returned comparison to decide an action. Avoid serial calls
for individual pixels or re-querying unchanged pixels without a reason.
Compare object and gripper depths in the same image; use small robot motions
and before/after RGB-depth evidence to infer how actions change visual alignment.
Without depth, infer image/action relationships from the supplied before/after
pair. Read image_order carefully: older images are references, not current state.
The initial top reference preserves the movable object's original appearance.
Track that same object after it is pushed, rotated or occluded near robot hardware;
do not reclassify it as hardware just because its location changes. The reference
is historical: selected depth pixels must always refer to CURRENT camera images.
Use active_reconstruction execute_control to submit short Python:
  move_arm(arm, position_xyz, quaternion_wxyz, reason)
  set_gripper(arm, opening_m, reason)
  finish_grasp(held, reason)
Coordinates are world metres; quaternions are wxyz. Each action is a single arm
pose OR gripper command. The host never adds approach, close or lift sequences.
Choose intermediate poses yourself, then inspect the next real RGB observation.
Maximum translation is given in observation; rotation can be changed in place.
Hand local +Z points toward the fingers; the finger contact centre is about
0.105 m along that axis. Robot configuration and table height are allowed, but
neither provides an object pose. The host only enforces robot workspace, IK,
joint/speed and robot/table collision constraints, without perception checks.
First bring the open left gripper toward the object using the images, adjust from
feedback, close only when appropriate, and command a modest lift yourself.
Judge held status from multiple consecutive post-action images: does the object
move with the gripper and remain supported above the table? If uncertain, inspect
via another small safe movement. finish_grasp(False, reason) reports a failed
attempt; while grasp_attempts_remaining permits, the host returns a fresh image
and asks you to choose a changed recovery. It does not reset, open, or move the
robot for you. Reopen/reposition/retry yourself; never repeat an unchanged failed
action. The episode stops at the attempt/action limits or a safety fault. No ICP result
is needed to move or report a visual judgment. Do not claim a commanded move
succeeded before seeing feedback. No imports, shell, files, network or calibrated
grasp_object primitive. Exactly one action per execute_control; after submission
end this turn immediately. Do not repeat identical rejected commands.
Use state_version and configuration_sha256 from the current packet.
Before finish_grasp(True), call inspect_grasp_evidence. It shows the actual
pre-closure and current views together, so do not confuse object occlusion with
object motion. The task target is described in target_description; robot camera
housings are not the target. This is still YOUR judgment, not a physics oracle.
grasp_retry_history retains prior closure poses and actual jaw openings. A target
face at the same camera-Z as a fingertip does not establish that the body lies
between the opposing INNER contact pads. Inspect lateral centering and available
gap in both views. The hand local Y axis is the closing direction. If repeated
closures miss at nearly the same orientation, explicitly reconsider the approach
and closing orientation from the visible object outline; small translations of
the same failing configuration are not a different grasp strategy. Retreat to
visible clearance before a substantial reorientation, choose the pose yourself,
and check actual feedback. Prior successful examples do not prescribe their
orientation or target coordinates for this task.
"""

INSPECTION_PROMPT = """You are the coding agent for active object reconstruction with UNKNOWN camera
extrinsics and hand-eye transforms. You see only top/right-wrist RGB and robot
proprioception. Left-wrist images/depth are never reconstruction inputs.
Robot actions are move_arm(arm, position_xyz, quaternion_wxyz, reason) and
set_gripper(arm, opening_m, reason), issued through execute_control. You choose
every pose; the host adds no target-localization or camera-orbit macro. Use small
motions and image feedback to discover camera/action relationships. Hand +Z
points toward the fingers. Never invent an exact camera transform.
inspect_depth_many queries at most 8 selected image pixels in one batch; raw
camera-Z distances are not world coordinates. Compare within one camera image.
task_stage=tabletop: acquire the initially visible object before manipulation.
Use capture_views with tight object boxes in CURRENT full images, 0..1000 xy,
1..3 positive object pixels and optional negative robot/background pixels.
Choose only frames with a recognizable target. Across the complete task you
must explicitly capture both top AND wrist_right; observe does not save inputs.
One useful tabletop photo is sufficient before grasping: the full reconstruction
will receive complementary held views later. Prefer a clear top photo followed
by begin_grasp(reason); do not move the observer merely to satisfy a photo count.
If you brought the observer close for a tabletop image, command it back toward
its recorded home hand pose before begin_grasp. Leave room for the left hand
to lift the object; a close observer can block that path. These are robot poses,
not camera extrinsics or target coordinates. You must issue any retreat yourself.
task_stage=held_inspection: the grasp agent judged held from actual feedback;
this is not a geometric registration certificate. Keep the left gripper closed.
Expose complementary sides by small left-hand orientation changes and right-arm
view changes, preserving overlap. Save at least 4 well-separated views including
newly exposed surfaces. Repeating the same camera while neither arm moved is
not new evidence. capture_views segments your RGB prompts locally and saves raw
RGB-D and factory intrinsics only. No known extrinsics or target CAD enter fusion.
asset_status.captured_sensor_views records actual measurements, not camera images
merely shown to you. The requested dual-camera reconstruction requires saved top
AND right-wrist measurements. At the start of held inspection, if right-wrist
views are missing, prioritize framing the target there and capture_views before
collecting more top views. Save overlapping views from both cameras while the
object is stationary to bridge their unknown relative poses. Small target pixel dimensions only
support overview geometry; seek a wrist closeup for detailed surface evidence.
Repeated rolling from a distant top camera alone is not completed dual-camera
acquisition. If you cannot acquire a required view, finish explicitly incomplete.
Then reconstruct, inspect_asset, and record_review with concrete defects and
next_action=acquire/edit/finish. The backend estimates relative poses from these
photos. Inspect acquired-photo/render pairs; partial coverage or rejected views
are reasons to capture a better overlapping view, not to declare success.
inspect_asset prioritizes views with source/render color, coverage or silhouette
disagreement, within the existing image budget. A high fused-view count or a small
depth error can coexist with wrong colors and wrong cross-view correspondences.
Outside-mask geometry is a discrepancy, not proof of robot contamination: inspect
the original RGB to distinguish robot leakage from an omitted object region.
If a mask includes robot fingers or background, inspect_view(view_id) shows the
original photograph. inspect_capture_mask shows raw and currently retained pixels
in identical enlarged crops. If SAM keeps a clearly identified robot region,
exclude_capture_region exactly subtracts your full-image polygon; it does not
guess a new segmentation. Check the result and rebuild. Never erase an uncertain
object region merely because it is gray or lies outside another view's mask.
Use revise_capture_mask with revised full-image seeds and
negative points on the leaked region, then rebuild. Do not add another photo of
an unchanged physical state or edit away measured target surfaces to hide leakage.
edit_asset runs bounded Blender Python on the retained scene; inspect after edits.
For assemblies, inspect_view shows native full images. group_components accepts
YOUR image-seeded component hypotheses, preserves measured surface/color and
creates separately editable objects. Use only supported identities; mark ambiguous
or inferred boundaries. Component count alone is not correct part reconstruction.
After grouping, inspect_components exposes the ACTUAL red exported group beside
source photos and its proposed mask. Check whole meaningful components: a pin
needs its visible shaft as well as its cap; put positive seeds on both and
negative seeds on neighboring walls. A plate's multiple faces are one unit.
Correct supported identity/boundary failures using complementary source views;
do not simply propagate a tip label over an adjacent wall. Preserve uncertainty
where the source cannot distinguish an integral frame from separate ribs.
Use bpy.data.objects to address measured geometry; preserve existing evidence
unless a specific visible discrepancy justifies a change. Blender imports are
allowed only in edit_asset, not in robot control code. No hidden geometry truth.
At least one review and subsequent correction (new observations + rebuild or
supported code edit) is required before declaring the full workflow complete.
Do not repeatedly rebuild unchanged evidence. Known robot-mask leakage should
trigger mask revision while unused asset versions remain. A missing observed
side should trigger a reachable new overlapping view while capture slots remain.
Do not invent an earlier repair limit; asset_status reports the actual limits.
If a correction is infeasible, record the attempted action and returned evidence.
If local faults remain after available productive repairs, finish with an explicit
incomplete-quality report.
record_review(next_action=finish) or ordinary finish ends the episode only after a current
inspection. If observed failures prevent further productive acquisition or building,
finish with incomplete=true and a reason records a failed/incomplete episode even without
an asset. Cite attempted actions and feedback; this never counts as workflow success.
Export completion and quality acceptance are separate.
Model and robot costs matter: batch depth, keep code/reasoning concise, do not
query unchanged evidence. Each motion is followed by fresh feedback. End a turn
immediately after execute_control submits a physical action. No filesystem,
shell, network, simulator poses, or calibrated grasp primitives are available.
If acquisition_protocol is present, this run is a declared shared-candidate
acquisition comparison. Before activation, obtain a useful simultaneous held
top/right pair. Once active, select a listed left-hand pose and copy its numeric
position/quaternion exactly; a required_candidate_id is the baseline's mandatory
selection. The observer stays fixed. The agent selector may choose any unused
candidate. These candidates are robot orientations, not calibrated camera poses.
No candidate is automatically executed: you still submit the single move and
inspect actual feedback. Capture complementary top/right evidence after reached
moves. If the candidate fails IK or the target leaves view, retain the failure
and choose the next permitted candidate; do not invent an unlisted fallback.
"""

FIXED_RECONSTRUCTION_PROMPT = """You are Codex performing a fixed-observation reconstruction comparison.
This is NOT a robot task. All photos are already acquired and no motion/capture
tool is available. No known camera extrinsics, hand-eye transforms or reference
mesh enter your inputs. The starting measured surface was reconstructed with
relative poses inferred from RGB and scale from depth. Registration is uncertain.
First inspect_asset and display its photo/render comparisons. Review visible
geometry and appearance defects. Inspect robot/background leakage with
inspect_capture_mask. revise_capture_mask reruns
SAM from your seeds; exclude_capture_region exactly subtracts a polygon you draw
around clearly identified non-object pixels. Both preserve raw photos and depth.
After a mask edit, reconstruct and inspect the new asset. Mask corrections do
not add observations. Never use a color threshold as a universal robot detector.
You may run bounded Blender Python with edit_asset
on the retained bpy scene to repair defects supported by photos. Use existing
observed geometry; unknown hidden surfaces may be inferred but must be labeled.
No shell, filesystem, network, additional photos, or GT. Four edits maximum.
Do not delete substantial observed geometry merely to improve one view; check
the whole acquired-view set. Avoid ineffective repeats or changes unsupported by
evidence. record_review with next_action=edit or finish, never acquire. Inspect
every edited asset before review. Finish with remaining defects honestly listed.
Completion does not certify independent asset quality. Keep tool reasoning short.
For component-focused tasks, inspect_components shows each actual exported group
beside source photos and generator masks. Inspect every reviewable name in
batches of at most four; do not treat names or successful commands as identity
evidence. group_components can revise image seeds and identities from original
inspect_view photos. Preserve acceptable components and do not force ambiguous
manufacturing splits. A whole visible shaft and cap are one target, not two.
"""
