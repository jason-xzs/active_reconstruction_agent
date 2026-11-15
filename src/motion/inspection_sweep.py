"""Ordered object-relative directions, independent of robot and target geometry.

An orbit plus two lateral checks is an acquisition plan, not a certificate that
all surfaces are visible. Only registered photographs retire its directions.
"""
import numpy as np
from motion.view_evidence import history


class InspectionSweep:
    def __init__(self, records, step_deg=30):
        if step_deg not in (20, 30, 45, 60):
            raise ValueError('Sweep step must be 20, 30, 45 or 60 degrees')
        rows = history(records)
        if not rows:
            raise ValueError('Sweep requires registered camera/object poses')
        start = np.asarray(rows[0]['direction_object'])
        up = np.asarray(rows[0]['world_up_direction_object'])
        tangent = up - start * np.dot(up, start)
        if np.linalg.norm(tangent) < 1e-6:
            axis = np.eye(3)[np.argmin(abs(start))]
            tangent = axis - start * np.dot(axis, start)
        tangent /= np.linalg.norm(tangent)
        lateral = np.cross(start, tangent)
        angles = np.radians(np.arange(0, 360, step_deg))
        self.targets = np.vstack([np.cos(angles)[:, None] * start + np.sin(angles)[:, None] * tangent,
                                  lateral, -lateral])
        self.step_deg = step_deg
        self.tolerance_deg = step_deg / 2

    def status(self, records):
        rows = history(records)
        directions = np.asarray([r['direction_object'] for r in rows])
        nearest = (np.degrees(np.arccos(np.clip(self.targets @ directions.T, -1, 1))).min(axis=1)
                   if len(rows) else np.full(len(self.targets), 180.))
        covered = nearest <= self.tolerance_deg + 1e-8
        return dict(step_deg=self.step_deg, tolerance_deg=self.tolerance_deg,
                    target_directions_object=self.targets.tolist(),
                    nearest_registered_view_deg=nearest.tolist(),
                    covered_target_indices=np.flatnonzero(covered).tolist(),
                    missing_target_indices=np.flatnonzero(~covered).tolist(),
                    direction_plan_complete=bool(covered.all()),
                    registered_photographs=len(rows),
                    scope='Measured viewing directions only; occlusion, pixel density and surface completeness require separate checks.')

    def offer(self, candidates, records):
        """Offer the next reachable sector; otherwise a bounded bridge toward it.

        Missing sectors are never retired because IK failed or a command was
        issued. All original candidate payloads and execution guards survive.
        """
        status = self.status(records)
        if status['direction_plan_complete'] or not candidates:
            return candidates, status
        directions = np.asarray([c['camera_direction_object'] for c in candidates])
        errors = np.degrees(np.arccos(np.clip(self.targets @ directions.T, -1, 1)))
        missing = status['missing_target_indices']
        direct = next((i for i in missing if errors[i].min() <= self.tolerance_deg), None)
        target = missing[0] if direct is None else direct
        # Preserve alternative heights/grasps for the same next optical sector.
        limit = self.tolerance_deg if direct is not None else errors[target].min() + 3.
        selected = [dict(c, sweep_target_index=int(target),
                         sweep_target_error_deg=float(errors[target, j]),
                         sweep_bridge_only=direct is None)
                    for j, c in enumerate(candidates) if errors[target, j] <= limit + 1e-8]
        selected.sort(key=lambda c: (c['sweep_target_error_deg'], c.get('estimated_joint_distance_rad', 0.)))
        status.update(current_target_index=int(target), bridge_only=direct is None,
                      earlier_sectors_without_direct_candidate=[i for i in missing if i < target],
                      offered_candidates=len(selected))
        return selected, status
