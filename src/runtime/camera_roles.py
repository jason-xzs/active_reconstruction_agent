"""Camera input contracts shared by grasping and reconstruction.

The physical scene may render three cameras, but an experiment must declare
which streams are visible to each decision.  Keeping this policy in a small
dependency-free module makes strict ablations testable without importing
Isaac Sim.
"""
from __future__ import annotations

PRECONTACT_PHASES = frozenset({
    "home", "pregrasp", "bootstrap", "park_observer", "inspect_grasp", "approach",
    "descend", "close", "recover_open", "retreat", "observe",
})

DEFAULT_GRASP_CAMERAS = ('top', 'wrist_left')
DEFAULT_RECONSTRUCTION_CAMERAS = ('top', 'wrist_right')


def perception_purpose(phase, action_phase):
    """Observer positioning and held registration belong to reconstruction."""
    if phase == 'held' or action_phase in ('bootstrap', 'park_observer', 'inspect_grasp', 'descend', 'close'):
        return 'reconstruction'
    return 'manipulation'


def camera_usage(grasp_cameras, reconstruction_cameras):
    grasp, reconstruction = set(grasp_cameras), set(reconstruction_cameras)
    return {name: ('reconstruction_and_manipulation' if name in grasp & reconstruction
                   else 'manipulation_only' if name in grasp
                   else 'reconstruction_only' if name in reconstruction else 'unused')
            for name in ('top', 'wrist_left', 'wrist_right')}


def allowed_cameras(phase: str, grasp_cameras: tuple[str, ...] | list[str],
                   reconstruction_cameras: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Return the ordered sensor streams visible to perception at *phase*.

    Before contact the grasp contract is authoritative.  Once the object is
    held, only reconstruction streams enter the pose/TSDF path; a manipulation
    wrist cannot silently become reconstruction evidence.
    """
    names = grasp_cameras if phase in PRECONTACT_PHASES else reconstruction_cameras
    ordered = tuple(dict.fromkeys(names))
    if "top" not in ordered:
        raise ValueError("top camera is required for the localization reference")
    return ordered


def camera_contract(grasp_cameras: tuple[str, ...] | list[str],
                    reconstruction_cameras: tuple[str, ...] | list[str]) -> dict:
    grasp = tuple(dict.fromkeys(grasp_cameras))
    reconstruction = tuple(dict.fromkeys(reconstruction_cameras))
    if "top" not in grasp or "top" not in reconstruction:
        raise ValueError("top must be present in both grasp and reconstruction contracts")
    return {
        "precontact_inputs": list(grasp),
        "held_reconstruction_inputs": list(reconstruction),
        "dual_camera_grasp": len(grasp)==2,
        "dual_camera_reconstruction": len(reconstruction)==2,
        "strict_single_camera": len(grasp) == 1,
        "depth_required_for_single_camera": len(grasp) == 1,
        "left_wrist_reconstruction_excluded": "wrist_left" not in reconstruction,
    }
