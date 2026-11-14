"""Keep actuator failures distinct from lost visual registration."""
from motion.dual_arm_safety import held_route_rejection


def registered_hold_allowed(check, registration_report):
    """A missed goal is not a completed view, even if the current pose is usable."""
    return (held_route_rejection(check) is None and
            registration_report.get('accepted') is True)
