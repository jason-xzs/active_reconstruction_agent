"""Apply predeclared simulator placement variation, never a control estimate."""
import math


def initial_object_state(position, quaternion, offset_xy, yaw_deg):
    if len(position) != 3 or len(quaternion) != 4 or len(offset_xy) != 2:
        raise ValueError('Invalid initial-condition dimensions')
    values = [*position, *quaternion, *offset_xy, yaw_deg]
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError('Initial conditions must be finite')
    if max(abs(float(v)) for v in offset_xy) > .03 or abs(yaw_deg) > 180:
        raise ValueError('Initial placement variation exceeds declared development bounds')
    if abs(sum(float(v)**2 for v in quaternion) - 1.) > 1e-5:
        raise ValueError('Initial object quaternion must be normalized')
    pos = [position[0] + offset_xy[0], position[1] + offset_xy[1], position[2]]
    if max(abs(pos[0]), abs(pos[1])) > .18:
        raise ValueError('Initial position outside the calibrated tabletop workspace')
    c, s = math.cos(math.radians(yaw_deg) / 2), math.sin(math.radians(yaw_deg) / 2)
    w, x, y, z = quaternion
    return pos, [c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w]
