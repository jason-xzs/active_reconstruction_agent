"""Estimate camera transforms from RGB-D and measured robot motion, never GT."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares


def pose_vector(t):return np.r_[Rotation.from_matrix(t[:3,:3]).as_rotvec(),t[:3,3]]


def pose_matrix(x):
    t=np.eye(4);t[:3,:3]=Rotation.from_rotvec(x[:3]).as_matrix();t[:3,3]=x[3:];return t


def motion_excitation(left):
    vectors=np.array([Rotation.from_matrix(t[:3,:3]@left[0][:3,:3].T).as_rotvec() for t in left])
    singular=np.linalg.svd(vectors,compute_uv=False)
    return dict(rotation_singular_values_rad=singular.tolist(),
        sufficient_nonparallel_rotation=bool(len(singular)>=2 and singular[1]>.08),
        scope='Necessary motion diversity check, not a sufficient calibration certificate')


def calibration_condition(history):
    if not history:return dict(usable=False,reason='no_supported_surface_fit')
    singular=np.array(history[-1]['jacobian_singular_values']);ratio=float(singular[-1]/max(singular[0],1e-15))
    return dict(usable=bool(len(singular)==12 and ratio>1e-5),singular_ratio=ratio,
        reason='locally_conditioned' if len(singular)==12 and ratio>1e-5 else 'unobservable_camera_parameters')


def predict_poses(parameters,left,right,cameras):
    top,handeye=pose_matrix(parameters[:6]),pose_matrix(parameters[6:12])
    return [np.linalg.inv(l)@(top if c=='top' else r@handeye) for l,r,c in zip(left,right,cameras)]


def initialize_from_visual(left,right,cameras,visual):
    """The free visual gauge is fitted jointly, not read from world/object truth."""
    first=next(i for i,c in enumerate(cameras) if c=='top');wrist=next(i for i,c in enumerate(cameras) if c=='wrist_right')
    z=np.eye(4);top=left[first]@visual[first];eye=np.linalg.inv(right[wrist])@left[wrist]@visual[wrist]
    start=np.r_[pose_vector(top),pose_vector(eye),pose_vector(z)]
    def residual(x):
        z=pose_matrix(x[12:]);pred=predict_poses(x,left,right,cameras);rows=[]
        for p,v in zip(pred,visual):
            d=np.linalg.inv(z@v)@p
            rows.extend(Rotation.from_matrix(d[:3,:3]).as_rotvec()*.07);rows.extend(d[:3,3])
        return rows
    fit=least_squares(residual,start,loss='soft_l1',f_scale=.005,max_nfev=300)
    return fit.x[:12],dict(visual_prior_fit_rmse_m=float(np.sqrt(np.mean(np.array(residual(fit.x))**2))),
        visual_gauge_to_left_hand=pose_matrix(fit.x[12:]).tolist(),initialization_only=True)


def refine_surface(parameters,left,right,cameras,clouds,normals,colors,iterations=10):
    """Alternate fixed material-compatible associations and shared-transform fitting.

    Each point's held-out membership is fixed before fitting. No view gets its
    own free correction; all poses follow measured robot motion and 2 transforms.
    """
    from scipy.spatial import cKDTree
    x=parameters.copy();history=[]
    def transformed(x):
        poses=predict_poses(x,left,right,cameras)
        return poses,[p@t[:3,:3].T+t[:3,3] for p,t in zip(clouds,poses)],[n@t[:3,:3].T for n,t in zip(normals,poses)]
    for iteration in range(iterations):
        poses,points,ns=transformed(x);pairs=[];held=[]
        radius=(.015,.01,.007,.005,.004,.003)[min(iteration,5)]
        for i in range(len(points)):
            for j in range(i):
                # Incorporate color in correspondence search, instead of treating
                # equally flat but differently painted surfaces as interchangeable.
                tree=cKDTree(np.c_[points[j],colors[j]*.025]);_,match=tree.query(np.c_[points[i],colors[i]*.025])
                dist=np.linalg.norm(points[i]-points[j][match],axis=1)
                color=np.linalg.norm(colors[i]-colors[j][match],axis=1)
                good=(dist<radius)&(color<.26)&(np.abs((ns[i]*ns[j][match]).sum(1))>.75)
                ids=np.flatnonzero(good)
                if len(ids)<25:continue
                for selection,dest in ((ids[ids%5!=0],pairs),(ids[ids%5==0],held)):
                    # Bound per-pair influence; large overviews do not drown small closeups.
                    selection=selection[np.linspace(0,len(selection)-1,min(350,len(selection)),dtype=int)] if len(selection) else selection
                    if len(selection):dest.append((i,j,selection,match[selection]))
        if not pairs:break
        def residual(v,items):
            _,ps,nv=transformed(v);result=[]
            for i,j,ia,ib in items:
                delta=ps[i][ia]-ps[j][ib]
                result.append((delta*nv[j][ib]).sum(1));result.append((delta*nv[i][ia]).sum(1))
            return np.concatenate(result) if result else np.empty(0)
        before=residual(x,held)
        fit=least_squares(lambda v:residual(v,pairs),x,loss='soft_l1',f_scale=.0015,max_nfev=35,diff_step=1e-5)
        after=residual(fit.x,held)
        singular=np.linalg.svd(fit.jac,compute_uv=False)
        history.append(dict(iteration=iteration,pair_count=len(pairs),train_residuals=len(fit.fun),
            held_before_rmse_m=float(np.sqrt(np.mean(before**2))) if len(before) else None,
            held_after_rmse_m=float(np.sqrt(np.mean(after**2))) if len(after) else None,
            jacobian_singular_values=singular.tolist(),optimizer_success=bool(fit.success)))
        if len(after) and np.sqrt(np.mean(after**2))>np.sqrt(np.mean(before**2))+.0001:break
        x=fit.x
    return x,history
