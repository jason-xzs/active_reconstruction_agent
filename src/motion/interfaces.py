"""Integration contracts for the forthcoming robot SDK; no hardware implementation.

All poses map local coordinates INTO world, in metres. Joint positions are
radians. SDK-specific units must be converted in the concrete adapter. This
module never connects to a device or sends a command on import.
"""
from dataclasses import dataclass
from typing import Protocol, Sequence, Any


@dataclass(frozen=True)
class ArmState:
    timestamp_s: float
    joints_rad: Sequence[float]
    joint_velocity_rad_s: Sequence[float]
    T_world_flange: Sequence[Sequence[float]]
    fault: str | None


@dataclass(frozen=True)
class CameraFrame:
    camera_id: str  # top, wrist_left, wrist_right
    timestamp_s: float  # one synchronized monotonic clock for robot + images
    rgb: Any
    depth_m: Any | None  # RGB: None; top_rgbd: top only; rgbd: each aligned depth camera.
    intrinsics: Sequence[float]  # fx, fy, cx, cy for rectified RGB
    T_world_camera: Sequence[Sequence[float]]


@dataclass(frozen=True)
class ObjectEstimate:
    timestamp_s: float
    T_world_object: Sequence[Sequence[float]]
    valid: bool
    confidence: float
    source: str  # visual tracking / visually validated hand-object prior
    masks: dict[str, Any]


class ArmSDK(Protocol):
    def read_state(self) -> ArmState: ...
    def hold(self) -> None: ...
    def stop(self, reason: str) -> None: ...
    def execute_joint_trajectory(self, times_s: Sequence[float], positions_rad: Sequence[Sequence[float]]) -> None:
        """Only the local checked executor may call this, never generated LLM code."""
        ...


class GripperSDK(Protocol):
    def read_state(self) -> dict: ...  # measured width_m, force_N/contact if available
    def command(self, width_m: float, force_limit_N: float) -> None: ...
    def hold(self) -> None: ...


class CameraSDK(Protocol):
    def read_synchronized_frames(self) -> dict[str, CameraFrame]: ...


class PerceptionAdapter(Protocol):
    def estimate(self, frames: dict[str, CameraFrame], arms: dict[str, ArmState]) -> ObjectEstimate: ...
    def verify_grasp(self, frames: dict[str, CameraFrame], gripper_state: dict) -> dict: ...


class CheckedDualArmExecutor(Protocol):
    def plan(self, action: dict, arms: dict[str, ArmState], object_estimate: ObjectEstimate) -> dict:
        """Use actual robot FK/IK, limits, robot/held-object collision geometry."""
        ...
    def execute(self, checked_plan: dict) -> dict:
        """Recheck measured start state; monitor stale data, slip, clearance and limits.

        Watchdog and emergency stop are local/controller-level. While the LLM
        runs, robot/gripper hold and safety monitoring must continue in real time.
        """
        ...
    def stop(self, reason: str) -> None: ...
