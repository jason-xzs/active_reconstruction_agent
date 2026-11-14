"""Explicit single-RGB-D contracts, separate from the legacy depth-mode flag."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SingleCameraProtocol:
    setup: str

    def __post_init__(self):
        if self.setup not in ("fixed_top", "moving_observer"):
            raise ValueError("Unknown single-camera setup")

    @property
    def camera(self):
        return "top" if self.setup == "fixed_top" else "wrist_right"

    def validate_records(self, records):
        if not records or any(r.get("camera") != self.camera for r in records):
            raise ValueError("Nonselected or missing camera in strict single-camera packet")
        if any(r.get("sensor_mode") != "rgbd" or not r.get("depth_npy") for r in records):
            raise ValueError("Strict comparison requires aligned RGB-D")

    def validate_action(self, initial_right, commanded_right):
        if self.setup == "fixed_top" and not np.allclose(initial_right, commanded_right, atol=1e-8, rtol=0):
            raise ValueError("Fixed-top condition must not command right-arm motion")

    def manifest(self):
        return dict(setup=self.setup, allowed_camera=self.camera, camera_count=1,
                    sensor_mode="rgbd", nonselected_camera_data_allowed=False,
                    right_arm_motion_allowed=self.setup == "moving_observer")
