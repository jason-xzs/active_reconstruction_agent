"""Offline rigid holding checks; simulator object poses never go to control."""
import numpy as np
from scipy.spatial.transform import Rotation


def relative_motion(before_hand,after_hand,before_object,after_object):
    hb,hc,ob,oc=(np.asarray(x,dtype=float) for x in (before_hand,after_hand,before_object,after_object))
    rb=np.linalg.inv(hb)@ob;rc=np.linalg.inv(hc)@oc
    return dict(relative_translation_drift_m=float(np.linalg.norm(rc[:3,3]-rb[:3,3])),
        relative_rotation_drift_deg=float(np.degrees(Rotation.from_matrix(rc[:3,:3]@rb[:3,:3].T).magnitude())),
        object_lift_m=float(oc[2,3]-ob[2,3]),hand_lift_m=float(hc[2,3]-hb[2,3]),
        legacy_translation_only_error_m=float(np.linalg.norm((oc[:3,3]-ob[:3,3])-(hc[:3,3]-hb[:3,3]))))


def confirmed_lift(motion,opening_m):
    # Retain the existing 3 cm lift / 15 mm drift / 75 mm opening thresholds.
    # Add orientation consistency rather than loosening tolerances to fit a run.
    return bool(motion['hand_lift_m']>=.03 and motion['object_lift_m']>.03 and opening_m<=.075
        and motion['relative_translation_drift_m']<.015 and motion['relative_rotation_drift_deg']<10)
