"""Local one-camera RGB-D pilot perception; calibrated workspace, no target oracle.

The target is the single isolated above-table object in a declared workspace.
This is a controlled segmentation baseline, not general language grounding.
"""
import numpy as np
from scipy.ndimage import label, binary_erosion
from sensing.vision_geometry import transform
from sensing.measured_depth import surface_packet, DepthSurfaceTracker
from geometry.robot_visibility import GripperVisibility


class TrackingLost(RuntimeError):
    """A sensor registration failed; the last accepted map remains unchanged."""


def foreground(record, rgb, depth, center=None, radius=.18):
    depth = np.asarray(depth)
    y, x = np.indices(depth.shape)
    fx, fy, cx, cy = record['intrinsics']
    valid = np.isfinite(depth) & (depth > .10) & (depth < 2.)
    z = np.where(valid, depth, 0)
    pc = np.stack(((x-cx)*z/fx, (y-cy)*z/fy, z), -1)
    camera = transform(record['camera_pos_xyz'], record['camera_quat_wxyz'])
    world = pc @ camera[:3, :3].T + camera[:3, 3]
    valid &= (world[:, :, 2] > .755) & (world[:, :, 2] < 1.65)
    if center is None:
        valid &= (np.abs(world[:, :, 0]) < .23) & (np.abs(world[:, :, 1]) < .25) & (world[:,:,2]<1.0)
    else:
        valid &= np.linalg.norm(world - center, axis=-1) < radius
    ids = np.where(valid)
    if len(ids[0]) and record.get('robot_grippers'):
        valid[ids] &= GripperVisibility(record).unoccluded(camera[:3, 3], world[ids])
    for sphere in record.get('robot_arm_spheres',[]):
        ids=np.where(valid)
        if not len(ids[0]):break
        valid[ids] &= np.linalg.norm(world[ids]-sphere['center'],axis=1)>sphere['radius']+.003
    labels, count = label(valid)
    if count:
        sizes = np.bincount(labels.ravel());sizes[0] = 0
        # Keep separate substantial pieces within the same declared object workspace.
        valid &= sizes[labels] >= max(15, int(sizes.max() * .01))
    return binary_erosion(valid, iterations=1)


class SingleRGBDTracker:
    def __init__(self):
        self.tracker = None
        self.pose = None
        self.hand_object = None
        self.initial_center = None
        self.rgbd_anchor = None

    def observe(self, record, rgb, depth, hand, held=False):
        prior = hand @ self.hand_object if held and self.hand_object is not None else self.pose
        center = prior[:3, 3] if prior is not None else None
        mask = foreground(record, rgb, depth, center)
        points, normals, colors = surface_packet([record], [rgb], [mask], [depth])
        if len(points) < 120:
            return dict(accepted=False, reason='too_few_measured_target_points', points=len(points)), mask
        if self.tracker is None:
            bounds = np.quantile(points, [.01, .99], axis=0)
            self.pose = np.eye(4);self.pose[:3, 3] = bounds.mean(0)
            self.initial_center = self.pose[:3, 3].copy()
            # This is the sole sensor: a distinct accepted pregrasp view must
            # extend the map before a hand occludes the original anchor. A
            # four-packet cadence discarded three of four new visible surfaces.
            self.tracker = DepthSurfaceTracker(points, normals, self.pose,integration_stride=1)
            report = dict(accepted=True, reason='initial_measured_frame', initial_bounds=bounds.tolist(),
                          pose_observability_tested=False)
        else:
            pose, report = self.tracker.track(points, normals, prior, commit=True)
            if pose is None and self.rgbd_anchor is not None:
                from sensing.rgbd_correspondence import feature_packet,match_packets,register_rgbd_pairs
                packet=feature_packet(record,rgb,depth,mask)
                source,target=match_packets(self.rgbd_anchor,packet)
                fallback_pose,fallback=register_rgbd_pairs(source,target,prior,
                    dense_reference=self.tracker.reference,dense_observed=points)
                if fallback_pose is not None:
                    fallback['surface_registration_failure']=report
                    pose,report=fallback_pose,fallback
                    self.tracker.commit_registered(points,normals,pose,report)
                else:report['RGBD_feature_fallback']=fallback
            if pose is None:
                return report, mask
            self.pose = pose
        from sensing.rgbd_correspondence import feature_packet
        packet=feature_packet(record,rgb,depth,mask)
        packet['xyz']=(packet['xyz']-self.pose[:3,3])@self.pose[:3,:3]
        self.rgbd_anchor=packet
        if held:
            self.hand_object = np.linalg.inv(hand) @ self.pose
        report.update(estimated_pose=self.pose.tolist(), surface_center=np.median(points, axis=0).tolist(),
                      measured_points=len(points), lift_m=float(self.pose[2, 3]-self.initial_center[2]),
                      GT_read=False, single_camera=True)
        return report, mask

    def lock(self, hand):
        if self.pose is None:
            raise ValueError('Cannot lock an uninitialized measured object')
        self.hand_object = np.linalg.inv(hand) @ self.pose
