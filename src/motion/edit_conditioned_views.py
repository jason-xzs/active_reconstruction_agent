"""Local experimental-design proxy conditioned on executable edit controls.

The caller supplies features, normalized controls, visibility and feasible views.
This numerical core is not an Agent, posterior model or robot motion planner.
"""
import numpy as np


def normalized_jacobian(function,parameters,ranges,step=.02):
    parameters=np.asarray(parameters,float);ranges=np.asarray(ranges,float)
    if parameters.ndim!=1 or parameters.shape!=ranges.shape or not np.isfinite(parameters).all() or not np.isfinite(ranges).all() or (ranges<=0).any() or not 0<step<=.1:
        raise ValueError('Expected finite controls and positive fixed parameter ranges')
    columns=[]
    for i,width in enumerate(ranges):
        delta=np.zeros_like(parameters);delta[i]=step*width
        plus=np.asarray(function(parameters+delta),float).ravel();minus=np.asarray(function(parameters-delta),float).ravel()
        if plus.shape!=minus.shape or not np.isfinite(plus).all() or not np.isfinite(minus).all():raise ValueError('Unstable feature support across edit perturbations')
        columns.append((plus-minus)/(2*step))
    return np.stack(columns,axis=1)


def rank_edit_views(existing,candidates,surface_jacobian,prior_precision=1.,feature_sigma=1.):
    """Area-mean surface variance reduction / action time, in normalized controls.

    Jacobians have fixed feature support. Rows of surface_jacobian are XYZ
    coordinates of equally weighted surface points, in meters; use uniform
    area samples when interpreting this as an area metric. Candidate records
    contain name, jacobian, cost_seconds, and feasible. No future RGB enters.
    """
    current=np.asarray(existing,float);surface=np.asarray(surface_jacobian,float)
    if current.ndim!=2 or surface.ndim!=2 or current.shape[1]!=surface.shape[1] or len(surface)%3 or not len(surface):raise ValueError('Inconsistent feature/surface Jacobians')
    if not np.isfinite(current).all() or not np.isfinite(surface).all() or not np.isfinite([prior_precision,feature_sigma]).all() or prior_precision<=0 or feature_sigma<=0:raise ValueError('Invalid finite information prior/noise scale')
    dimensions=current.shape[1];h=current.T@current/feature_sigma**2+prior_precision*np.eye(dimensions)
    covariance=np.linalg.solve(h,np.eye(dimensions));metric=surface.T@surface/(len(surface)/3)
    before=float(np.trace(metric@covariance));rows=[]
    for candidate in candidates:
        if not candidate.get('feasible',True):
            rows.append(dict(name=candidate['name'],feasible=False,score=None));continue
        j=np.asarray(candidate['jacobian'],float);cost=float(candidate['cost_seconds'])
        if j.ndim!=2 or j.shape[1]!=dimensions or not np.isfinite(j).all() or not np.isfinite(cost) or cost<=0:raise ValueError('Invalid candidate feature/cost')
        posterior=np.linalg.solve(h+j.T@j/feature_sigma**2,np.eye(dimensions))
        after=float(np.trace(metric@posterior));gain=max(0.,before-after)
        rows.append(dict(name=candidate['name'],feasible=True,expected_surface_variance_before_m2=before,
            expected_surface_variance_after_m2=after,expected_reduction_m2=gain,cost_seconds=cost,score=gain/cost))
    valid=[x for x in rows if x['feasible'] and x['expected_reduction_m2']>1e-16]
    return dict(selected=max(valid,key=lambda x:x['score'])['name'] if valid else None,candidates=rows,
        scope='Local normalized-curvature proxy; no calibrated posterior, future observation, GT, IK or robot execution claim')
