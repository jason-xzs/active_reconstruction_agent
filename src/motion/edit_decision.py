"""Bounded-fit/observability decision for a declared local edit.

No semantic operator discovery or posterior calibration is claimed. The caller
must check registration and hold the residual support fixed during fitting.
"""
import numpy as np


def decide_local_edit(jacobian, surface_jacobian, before_rmse_m, after_rmse_m,
                      *, feature_sigma_m=.001, maximum_uncertainty_m=.0005,
                      residual_limit_m=.00075, minimum_reduction=.25, region_residuals=None):
    j, s = np.asarray(jacobian, float), np.asarray(surface_jacobian, float)
    values = [before_rmse_m, after_rmse_m, feature_sigma_m, maximum_uncertainty_m, residual_limit_m]
    if (j.ndim != 2 or s.ndim != 2 or j.shape[1] != s.shape[1] or not j.shape[1]
            or not len(s) or len(s) % 3 or not np.isfinite(j).all() or not np.isfinite(s).all()
            or not np.isfinite(values).all() or min(values) < 0
            or min(feature_sigma_m, maximum_uncertainty_m, residual_limit_m) <= 0
            or not 0 < minimum_reduction < 1):
        raise ValueError('Invalid local edit evidence')
    h = j.T @ j / feature_sigma_m**2
    covariance = np.linalg.solve(h + np.eye(j.shape[1]), np.eye(j.shape[1]))
    metric = s.T @ s / (len(s) / 3)
    uncertainty = float(np.sqrt(max(0, np.trace(metric @ covariance))))
    reduction = 1 - after_rmse_m**2 / max(before_rmse_m**2, 1e-30)
    region_checks=[]
    for row in region_residuals or []:
        b,a=float(row['before_rmse_m']),float(row['after_rmse_m'])
        if not np.isfinite([b,a]).all() or min(b,a)<0:raise ValueError('Invalid local region residual')
        gain=1-a*a/max(b*b,1e-30)
        region_checks.append(dict(**row,squared_residual_reduction=gain,
            adequate=bool(a<=residual_limit_m and (b<=residual_limit_m or gain>=minimum_reduction))))
    regions_adequate=all(r['adequate'] for r in region_checks)
    if uncertainty > maximum_uncertainty_m:
        action, reason = 'acquire', 'Consequential edit directions remain weakly constrained'
    elif regions_adequate and after_rmse_m <= residual_limit_m and (before_rmse_m <= residual_limit_m or reduction >= minimum_reduction):
        action, reason = 'edit_then_verify', 'Current evidence constrains the operation and its bounded fit reduces residuals'
    else:
        action, reason = 'revise_operation', 'Constrained operation cannot explain current evidence; verify pose/correspondence before switching'
    return dict(action=action, reason=reason, surface_uncertainty_proxy_m=uncertainty,
        information_eigenvalues=np.linalg.eigvalsh(h).tolist(), before_rmse_m=before_rmse_m,
        after_rmse_m=after_rmse_m, squared_residual_reduction=float(reduction),
        region_residual_checks=region_checks,
        calibrated_posterior=False, complete_asset_accepted=False)
