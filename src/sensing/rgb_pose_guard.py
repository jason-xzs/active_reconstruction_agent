"""Bound vision innovations relative to the measured-hand motion prior.

Large RGB corrections require relocalization; landmark count alone cannot
certify monocular metric depth. These bounds reuse the existing weak-PnP
limits and are not a reconstruction accuracy threshold or a slip detector.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def check_innovation(prior, candidate):
    prior, candidate = np.asarray(prior, float), np.asarray(candidate, float)
    for pose in (prior, candidate):
        if pose.shape != (4,4) or not np.isfinite(pose).all():
            raise ValueError('Invalid pose matrix')
        if not np.allclose(pose[3], [0,0,0,1]) or not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-5) or np.linalg.det(pose[:3,:3]) < .999:
            raise ValueError('Pose must be rigid')
    delta = np.linalg.inv(prior) @ candidate
    translation = float(np.linalg.norm(delta[:3,3]))
    rotation = float(Rotation.from_matrix(delta[:3,:3]).magnitude())
    return {'accepted': bool(translation <= .005 and rotation <= .08),
            'translation_m': translation, 'rotation_rad': rotation,
            'limits': {'translation_m':.005, 'rotation_rad':.08},
            'scope':'Bounded RGB innovation, not pose truth. Large corrections require independent relocalization.'}


def may_update_hand_prior(method):
    return method in ('measured_top_RGBD_3D_registration', 'calibrated_multiview_RGB_registration',
                      'independently_grounded_multiview_RGB_relocalization')


def apply_pose_refinement(record,prior,change,report,report_path):
    """Apply one audited proposal without promoting fixed/unregistered poses.

    The caller verifies report provenance and the RGB image identities. A
    globally accepted report does not validate every individual camera pose.
    """
    from sensing.vision_geometry import transform,pose_fields
    candidate=np.asarray(change['T_object_camera'],float)
    check_innovation(candidate,candidate)
    if type(change.get('fixed')) is not bool:raise ValueError('Missing per-view fixed-pose declaration')
    updated=dict(record);heldout=False
    if change['fixed']:
        if not np.allclose(candidate,prior,rtol=0,atol=1e-8):raise ValueError('Fixed pose unexpectedly changed')
        status='static_reference_unchanged' if record.get('phase')=='pregrasp' else 'retained_unverified'
    else:
        if report.get('partial_registration'):
            audit=next((a for a in report.get('audits',[]) if a['name']==change['name']),{})
            if audit.get('accepted') is not True:raise ValueError('Static pose change lacks accepted per-view holdout audit')
            heldout=True;status='static_landmarks_heldout';method='visual_RGB_static_landmarks'
            if report.get('incremental_chain'):
                status='incremental_landmarks_heldout';method='visual_RGB_incremental_landmarks'
        else:status='bundle_adjusted_without_holdout';method='visual_RGB_bundle_adjustment'
        world_object=transform(record['camera_pos_xyz'],record['camera_quat_wxyz'])@np.linalg.inv(candidate)
        updated.update(**pose_fields(world_object),object_pose_source=method)
    updated.update(pose_refinement_report=str(report_path),RGB_pose_validation={
        'status':status,'independent_holdout_pass':heldout,'report':str(report_path),
        'correlated_incremental_map':bool(report.get('incremental_chain')),
        'scope':'RGB proposal validation, not absolute pose accuracy or live hand-prior authorization.'})
    return updated,candidate


def fit_static_landmark_pose(points,pixels,intrinsics,prior,*,accept_supported_prior=False):
    """Propose a camera pose against a fixed RGB map, with withheld landmarks.

    The caller must establish the map's metric, static, RGB-only provenance.
    This offline proposal does not authorize updating a live hand-object prior.
    """
    import cv2
    points=np.asarray(points,float);pixels=np.asarray(pixels,float);prior=np.asarray(prior,float)
    if points.ndim!=2 or points.shape[1]!=3 or pixels.shape!=(len(points),2):
        raise ValueError('Expected matching Nx3 landmarks and Nx2 pixels')
    if not np.isfinite(points).all() or not np.isfinite(pixels).all():raise ValueError('Nonfinite landmarks')
    check_innovation(prior,prior)
    fx,fy,cx,cy=intrinsics
    if not np.isfinite(intrinsics).all() or min(fx,fy)<=0:raise ValueError('Invalid RGB intrinsics')
    K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    audit={'accepted':False,'landmarks':len(points),'scope':'Withheld RGB landmark reprojection, not pose truth or live-motion authorization.'}
    if len(points)<20:return None,{**audit,'reason':'insufficient_static_landmarks'}
    _,indices=np.unique(np.floor(points/.001).astype(np.int64),axis=0,return_index=True)
    points=points[indices];pixels=pixels[indices]
    # SIFT may assign multiple orientations to one image location. Those
    # descriptors must not place the same observation in fit and holdout sets.
    _,unique_pixels=np.unique(np.rint(pixels).astype(np.int64),axis=0,return_index=True)
    unique_pixels=np.sort(unique_pixels);points=points[unique_pixels];pixels=pixels[unique_pixels]
    order=np.random.default_rng(41).permutation(len(points));train=order[::2];test=order[1::2]
    audit.update(distinct_landmarks=len(points),distinct_image_features=len(unique_pixels),training=len(train),heldout=len(test))
    if min(len(train),len(test))<8:return None,{**audit,'reason':'insufficient_distinct_landmarks'}
    cv2.setRNGSeed(41)
    ok,rv,tv,inliers=cv2.solvePnPRansac(points[train],pixels[train],K,None,
        iterationsCount=1000,reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers)<8:return None,{**audit,'reason':'insufficient_PnP_consensus'}
    fit_indices=train[inliers.ravel()]
    rv,tv=cv2.solvePnPRefineLM(points[fit_indices],pixels[fit_indices],K,None,rv,tv)
    camera_from_object=np.eye(4);camera_from_object[:3,:3]=cv2.Rodrigues(rv)[0];camera_from_object[:3,3]=tv.ravel()
    proposed=np.linalg.inv(camera_from_object)
    def project_errors(pose):
        pc=(points[test]-pose[:3,3])@pose[:3,:3];uv=pc@K.T
        return np.linalg.norm(uv[:,:2]/np.maximum(uv[:,2,None],1e-12)-pixels[test],axis=1),pc[:,2]
    before,prior_z=project_errors(prior);after,z=project_errors(proposed)
    translation=float(np.linalg.norm(proposed[:3,3]-prior[:3,3]))
    angle=float(np.degrees(Rotation.from_matrix(proposed[:3,:3]@prior[:3,:3].T).magnitude()))
    spread=np.linalg.svd(points[fit_indices]-points[fit_indices].mean(0),compute_uv=False)
    distributed=bool(spread[1]>.004 and spread[2]>.0005 and np.linalg.norm(np.ptp(pixels[fit_indices],axis=0))>40)
    accepted=bool(distributed and np.all(z>.03) and np.median(after)<1.5 and np.quantile(after,.9)<3
        and np.median(after)<np.median(before) and translation<.03 and angle<10)
    # Revalidation is different from optimization: an already accurate pose
    # need not improve on every noisy frame. Require current withheld image
    # evidence and a nearby independent PnP fit before retaining it unchanged.
    if (accept_supported_prior and distributed and np.all(prior_z>.03) and np.all(z>.03)
            and translation<.002 and angle<1.5 and
            np.median(before)<1.5 and np.quantile(before,.9)<3 and not accepted):
        proposed=prior.copy();after=before.copy();translation=0.;angle=0.;accepted=True
        audit['existing_pose_independently_supported']=True
    audit.update(accepted=accepted,train_inliers=len(fit_indices),spatially_distributed=distributed,
        landmark_singular_values_m=spread.tolist(),before_median_px=float(np.median(before)),
        after_median_px=float(np.median(after)),after_p90_px=float(np.quantile(after,.9)),
        translation_change_m=translation,rotation_change_deg=angle)
    if not accepted:audit['reason']='heldout_geometry_or_boundedness_check_failed'
    return proposed if accepted else None,audit


def check_multiview_relocalization(prior,candidate,groups,original_counts):
    """Require distributed, agreeing calibrated rays for a larger correction.

    Inputs are RGB landmarks and independently predicted masks, never GT.
    Numeric limits are conservative correspondence/observability checks, not
    reconstruction accuracy guarantees. Repeated cameras do not add evidence.
    """
    from sensing.vision_geometry import project,camera
    innovation=check_innovation(prior,candidate)
    reasons=[];views=[];directions=[];ids=set()
    if innovation['translation_m']>.035 or innovation['rotation_rad']>.4:
        reasons.append('outside_bounded_relocalization_search')
    for record,points,pixels in groups:
        name=record['camera'];points=np.asarray(points);pixels=np.asarray(pixels)
        if name in ids:
            reasons.append('repeated_camera');continue
        ids.add(name)
        uv,z=project(points@candidate[:3,:3].T+candidate[:3,3],record)
        errors=np.linalg.norm(uv-pixels,axis=1)
        spread=np.linalg.svd(points-points.mean(0),compute_uv=False)
        original=original_counts.get(name,0)
        fraction=len(points)/original if original else 0.
        # These are already robust-fit inliers from independent cameras.
        # Descriptor matching across many anchors can contain >50% outliers;
        # its raw ratio is diagnostic, not a substitute for calibrated ray
        # agreement. Reuse the upstream fit's 3-pixel inlier convention.
        ok=(len(points)>=8 and original>=len(points) and np.all(z>.03)
            and len(spread)>1 and spread[1]>.008
            and np.linalg.norm(np.ptp(pixels,axis=0))>=80
            and np.median(errors)<3. and np.percentile(errors,90)<3.)
        views.append({'camera':name,'inliers':len(points),'inlier_fraction':float(fraction),
                      'second_landmark_singular_value_m':float(spread[1]) if len(spread)>1 else 0.,
                      'image_span_px':float(np.linalg.norm(np.ptp(pixels,axis=0))),
                      'median_reprojection_px':float(np.median(errors)),
                      'p90_reprojection_px':float(np.percentile(errors,90)),'accepted':bool(ok)})
        if ok:
            t,_=camera(record);direction=t[:3,3]-candidate[:3,3]
            if np.linalg.norm(direction)>1e-6:directions.append(direction/np.linalg.norm(direction))
    separation=max((float(np.degrees(np.arccos(np.clip(a@b,-1,1))))
                    for i,a in enumerate(directions) for b in directions[i+1:]),default=0.)
    if len(directions)<2 or sum(v['inliers'] for v in views if v['accepted'])<20:
        reasons.append('insufficient_independent_camera_support')
    if separation<5.:reasons.append('insufficient_ray_baseline')
    return {'accepted':not reasons,'reasons':reasons,'views':views,
            'maximum_supported_view_separation_deg':separation,
            'innovation':innovation,'scope':'Independently grounded calibrated RGB relocalization; no GT or sensor depth.'}
