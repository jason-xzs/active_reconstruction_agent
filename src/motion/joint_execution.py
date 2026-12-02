"""Duration for bounded joint interpolation; never silently truncate the path."""
import math


def next_joint_target(current, goal, maximum_step):
    """The same bounded update for NumPy prechecks and Torch execution."""
    delta = goal - current
    scale = min(1., maximum_step / max(float(abs(delta).max()), 1e-9))
    return current + delta * scale


def command_path_rejection(check, acceptable, commands, index, goal, maximum_step):
    """Check every commanded state, including the other arm's retained target.

    These are the float32 commands actually sent to Isaac, rather than a sparse
    interpolation from measured joints with the other arm held at its measured
    position. Runtime checks on actual joints are still necessary.
    """
    import numpy as np
    targets = [np.array(q, dtype=np.float32, copy=True) for q in commands]
    destination = np.array(goal, dtype=np.float32)
    steps = joint_motion_steps(targets[index].tolist(), destination.tolist(), maximum_step, 0)
    for step in range(steps + 2):
        result = check(*targets)
        if not acceptable(result):
            return dict(check=result, command_step=step, planned_command_steps=steps)
        delta = float(abs(destination - targets[index]).max())
        if delta == 0:
            return None
        targets[index] = next_joint_target(targets[index], destination, maximum_step)
    raise ValueError('Joint command precheck did not reach its destination')


def joint_motion_steps(current,goal,maximum_step,settling_steps=160):
    if len(current)!=len(goal) or not current or maximum_step<=0 or settling_steps<0:
        raise ValueError('Invalid joint interpolation parameters')
    if not all(math.isfinite(float(v)) for v in (*current,*goal,maximum_step)):
        raise ValueError('Nonfinite joint interpolation parameters')
    return math.ceil(max(abs(float(a)-float(b)) for a,b in zip(current,goal))/maximum_step)+settling_steps
