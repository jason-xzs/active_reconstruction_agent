"""Measured grasp search bounds; no grasp point or hidden geometry is selected."""
import math


def visible_center(observation):
    return observation.get('measured_localization', observation.get('rgb_localization', {})).get('center_xyz', [0, 0, 1])


def grasp_workspace(observation):
    center = visible_center(observation)
    legacy = {'offset_xy_bounds_m': [[-.025, .025], [-.025, .025]],
              'surface_offset_z_bounds_m': [.045, .105], 'source': 'legacy_bounded_workspace'}
    geometry = observation.get('measured_visible_geometry') or {}
    if geometry.get('method') != 'calibrated_measured_RGBD_surface' or geometry.get('GT_used') is not False:
        return legacy
    bounds = geometry.get('bounds_world_m')
    if not isinstance(bounds, list) or len(bounds) != 2 or any(len(r) != 3 for r in bounds):
        return legacy
    if not all(math.isfinite(v) for r in [center, *bounds] for v in r):
        raise ValueError('Nonfinite measured grasp bounds')
    if any(bounds[0][i] > bounds[1][i] for i in range(3)):
        raise ValueError('Reversed measured grasp bounds')
    # The box bounds possible choices, not local thickness or graspability.
    # Absolute tool limits, table clearance, IK and collision gates still apply.
    xy = [[max(-.12, min(-.025, bounds[0][i] - center[i] - .005)),
           min(.12, max(.025, bounds[1][i] - center[i] + .005))] for i in range(2)]
    z = [max(float(observation.get('minimum_hand_height_m', .867)) - center[2],
             min(.045, bounds[0][2] + .105 - center[2] - .005)), min(.105, 1.25 - center[2])]
    return {'offset_xy_bounds_m': xy, 'surface_offset_z_bounds_m': z,
            'source': 'current_measured_visible_surface', 'GT_used': False,
            'scope': 'Search envelope only. Agent chooses the contact region from RGB; local width, IK, collision and actual hold still need checks.'}


def validate_grasp_offsets(xy, z, workspace):
    ranges = workspace['offset_xy_bounds_m'] + [workspace['surface_offset_z_bounds_m']]
    if len(xy) != 2 or not all(math.isfinite(v) and lo <= v <= hi for v, (lo, hi) in zip([*xy, z], ranges)):
        raise ValueError('Generated grasp outside workspace (current measured bounds)')
