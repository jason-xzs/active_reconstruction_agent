"""Observation-only readiness and regression gates for RGB surface fusion."""
import numpy as np


def bidirectional_rgb_support(mesh,points,threshold_m=.0025):
    """Expose missing observed geometry as well as unsupported predicted area."""
    import trimesh
    from scipy.spatial import cKDTree
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Need finite RGB-derived surface points')
    # Remove repeated stereo samples without treating dense texture as area.
    _,ids=np.unique(np.floor(points/.001).astype(np.int64),axis=0,return_index=True)
    witnesses=points[np.sort(ids)]
    samples,_=trimesh.sample.sample_surface(mesh,30000,seed=23)
    precision=float((cKDTree(witnesses).query(samples)[0]<=threshold_m).mean())
    recall=float((cKDTree(samples).query(witnesses)[0]<=threshold_m).mean())
    return {'predicted_area_supported_fraction':precision,'observed_voxels_recovered_fraction':recall,
        'observed_voxels':len(witnesses),'threshold_m':threshold_m,'voxel_m':.001,
        'mesh_samples':30000,'GT_used':False,
        'scope':'Agreement with estimated RGB stereo, not target accuracy. Voxel occupancy reduces repeated point density; it is not true area coverage.'}


def surface_evidence_conflict(candidate_fit,baseline_fit,candidate_support,baseline_support):
    delta=np.asarray(candidate_fit)-np.asarray(baseline_fit)
    if not len(delta):return False
    mask_conflict=delta.mean()<-.015 or delta.min()<-.03
    precision_gain=candidate_support['predicted_area_supported_fraction']-baseline_support['predicted_area_supported_fraction']
    recall_gain=candidate_support['observed_voxels_recovered_fraction']-baseline_support['observed_voxels_recovered_fraction']
    return bool(mask_conflict and precision_gain>=.03 and recall_gain>=.03)


def poisson_readiness(protocol):
    support={(r['step'],r['camera']):r for r in protocol.get('per_view_stereo_support',[])}
    directions=[]
    for r in protocol['records']:
        s=support.get((r['step'],r['camera']),{})
        if s.get('valid_stereo_pixels',0)<1000 or s.get('stereo_supported_mask_fraction',0)<.2:continue
        eye=np.asarray(r['T_object_camera'])[:3,3]
        directions.append(eye/np.linalg.norm(eye))
    d=np.asarray(directions).reshape(-1,3)
    angle=float(np.degrees(np.arccos(np.clip((d@d.T).min(),-1,1)))) if len(d)>1 else 0.
    # Initial object coordinates inherit the calibrated table Z axis. Require
    # supported observations from both the initially exposed and hidden sides.
    upper=int((d[:,2]>.2).sum());lower=int((d[:,2]<-.2).sum())
    return {'eligible':bool(upper>=3 and lower>=3 and angle>=110),'supported_views':len(d),
        'above_initial_table_side_views':upper,'below_initial_table_side_views':lower,
        'maximum_supported_view_separation_deg':angle,'GT_used':False}


def rgb_support_preserved(candidate,baseline):
    """Do not improve apparent precision by deleting observed geometry."""
    keys=('predicted_area_supported_fraction','observed_voxels_recovered_fraction')
    if not all(np.isfinite(r[k]) and 0<=r[k]<=1 for r in (candidate,baseline) for k in keys):return False
    return (candidate[keys[0]]>=baseline[keys[0]]-.03
            and candidate[keys[1]]>=baseline[keys[1]]-.01)


def accept_surface(candidate_fit,baseline_fit,candidate_support,baseline_support):
    delta=np.asarray(candidate_fit)-np.asarray(baseline_fit)
    return bool(len(delta)>0 and delta.mean()>=-.015 and delta.min()>=-.03
        and candidate_support['predicted_area_supported_fraction']>=baseline_support['predicted_area_supported_fraction']+.03
        and rgb_support_preserved(candidate_support,baseline_support))
