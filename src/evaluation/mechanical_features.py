"""Offline annotated opening probes on frozen mechanical reconstructions.

Probe coordinates belong to the evaluator only. Never pass this report, target
CAD coordinates or reference meshes back to the generation/selection loop.
"""
import numpy as np
from geometry.model_ray_visibility import ModelRayVisibility


def compare_features(prediction, reference, probes):
    rays=[ModelRayVisibility(m.vertices,m.faces) for m in (reference,prediction)]
    result=[]
    for probe in probes:
        origin=np.asarray(probe['origin_m'],float);axis=np.asarray(probe['axis'],float)
        if origin.shape!=(3,) or axis.shape!=(3,) or not np.isfinite(np.r_[origin,axis]).all() or abs(np.linalg.norm(axis)-1)>1e-6:
            raise ValueError('Opening probe needs a finite metric origin and unit axis')
        distances=[r.first_hit_distance(origin,np.array([origin+axis*.04,origin-axis*.04]),extra_distance_m=.04) for r in rays]
        widths=[float(d.sum()*1000) if np.isfinite(d).all() else None for d in distances]
        row={'name':probe['name'],'reference_width_mm':widths[0],'prediction_width_mm':widths[1],
            'absolute_width_error_mm':abs(widths[1]-widths[0]) if all(v is not None for v in widths) else None,
            'probe':probe}
        if 'through_axis' in probe:
            a=np.asarray(probe['through_axis'],float);start=origin-a*.06;end=origin+a*.06
            clear=[not bool(np.isfinite(r.first_hit_distance(start,np.array([end]),extra_distance_m=0)[0])) for r in rays]
            row.update(reference_through_open=clear[0],prediction_through_open=clear[1],through_topology_agrees=clear[0]==clear[1])
        result.append(row)
    return {'GT_read':True,'online_feedback_allowed':False,'features':result,
        'scope':'Fixed annotated interior-gap/bore width probes and through-ray checks, no ICP or rescaling. Not full hole count, complete topology or tolerance certification.'}
