"""Duration for bounded joint interpolation; never silently truncate the path."""
import math


def joint_motion_steps(current,goal,maximum_step,settling_steps=160):
    if len(current)!=len(goal) or not current or maximum_step<=0 or settling_steps<0:
        raise ValueError('Invalid joint interpolation parameters')
    if not all(math.isfinite(float(v)) for v in (*current,*goal,maximum_step)):
        raise ValueError('Nonfinite joint interpolation parameters')
    return math.ceil(max(abs(float(a)-float(b)) for a,b in zip(current,goal))/maximum_step)+settling_steps
