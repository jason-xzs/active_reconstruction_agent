"""Keep a fixed local camera mount with USD physics updates enabled.

This single-scene experiment uses SimulationCfg(use_fabric=False), so camera
extrinsics and rendered articulation transforms share the updated USD stage.
"""
from isaaclab.sensors import Camera
from isaaclab.utils.math import convert_camera_frame_orientation_convention
import torch


class RigidWristCamera(Camera):
    def reset(self, env_ids=None):
        super().reset(env_ids)
        indices=self._ALL_INDICES if env_ids is None else env_ids
        # XFormPrim's post-reset callback restores its initial WORLD pose.
        # For an articulation child this changes the rigid local mount when
        # the parent has settled. Restore the specified LOCAL pose once at
        # reset; never servo the camera independently during motion.
        position=torch.tensor(self.cfg.offset.pos,device=self.device,dtype=torch.float32).repeat(len(indices),1)
        quaternion=torch.tensor(self.cfg.offset.rot,device=self.device,dtype=torch.float32).repeat(len(indices),1)
        quaternion=convert_camera_frame_orientation_convention(quaternion,origin=self.cfg.offset.convention,target='opengl')
        self._view.set_local_poses(position,quaternion,indices)
        self._update_poses(indices)
