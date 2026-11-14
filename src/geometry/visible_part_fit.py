"""Local RGB mask fitting with first-hit occlusion by frozen neighboring parts.

Only generated meshes, calibrated observations and observed part masks enter
this module. Hidden dimensions remain prior-dependent, not measured surfaces.
"""
import cv2
import numpy as np
import trimesh
from scipy.optimize import minimize
from geometry.model_ray_visibility import ModelRayVisibility


class VisiblePartProjector:
    def __init__(self, parts, target, views, masks):
        if target not in parts or len(views)!=len(masks):
            raise ValueError('Expected one existing part and aligned masks/views')
        self.mesh=trimesh.Trimesh(**parts[target],process=False)
        self.pivot=self.mesh.bounds.mean(axis=0)
        self.target=ModelRayVisibility(self.mesh.vertices,self.mesh.faces)
        others=[trimesh.Trimesh(**value,process=False) for name,value in parts.items() if name!=target]
        fixed=trimesh.util.concatenate(others) if others else None
        blocker=ModelRayVisibility(fixed.vertices,fixed.faces) if fixed is not None else None
        self.records=[]
        for v,mask in zip(views,masks):
            mask=np.asarray(mask,bool)
            if mask.shape!=(v['height'],v['width']):raise ValueError('Mask/calibration dimensions differ')
            eye=np.asarray(v['camera_position_object']);rotation=np.asarray(v['camera_rotation_ros_to_object'])
            k=np.asarray(v['intrinsics']);h,w=mask.shape
            # The ROI is fixed before fitting and includes both observed and
            # current projected support, with room for bounded local edits.
            pc=(self.mesh.vertices-eye)@rotation
            if (pc[:,2]<=.005).any():raise ValueError('Part crosses camera near plane')
            uv=pc[:,:2]/pc[:,2,None]*k[:2]+k[2:]
            y,x=np.where(mask);observed=np.c_[x,y] if len(x) else uv
            extent=np.concatenate((uv,observed))
            margin=32+int(np.ceil(.008*max(k[:2])/pc[:,2].min()))
            # An unrelated close-up can put this entire part outside the frame.
            # Clamp both ends so empty evidence yields a harmless border ROI,
            # never negative dimensions or wrapped NumPy slices.
            lo=np.clip(np.floor(extent.min(0)).astype(int)-margin,0,[w-1,h-1])
            hi=np.clip(np.ceil(extent.max(0)).astype(int)+margin,0,[w-1,h-1])
            yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
            directions=np.stack(((xx-k[2])/k[0],(yy-k[3])/k[1],np.ones(xx.shape)),axis=-1).reshape(-1,3)@rotation.T
            directions/=np.linalg.norm(directions,axis=1,keepdims=True)
            depth=blocker.first_hit_distance(eye,eye+directions) if blocker else np.full(len(directions),np.nan)
            self.records.append(dict(view=v,eye=eye,directions=directions,blocker_depth=np.nan_to_num(depth,nan=np.inf),
                shape=xx.shape,offset=lo,mask=mask[lo[1]:hi[1]+1,lo[0]:hi[0]+1]))

    def render(self, index, translation, scale):
        r=self.records[index];translation=np.asarray(translation);scale=np.asarray(scale)
        if scale.shape!=(3,) or (scale<=0).any():raise ValueError('Expected positive per-axis scales')
        # Inverse-transform rays through the immutable generated mesh. This
        # avoids rebuilding an acceleration structure for every fit candidate.
        eye=self.pivot+(r['eye']-self.pivot-translation)/scale
        directions=r['directions']/scale
        distance=self.target.first_hit_distance(eye,eye+directions)
        distance/=np.linalg.norm(directions,axis=1)
        visible=np.isfinite(distance)&(distance<=r['blocker_depth']+1e-7)
        return visible.reshape(r['shape'])


def mask_metrics(predicted, observed):
    predicted=np.asarray(predicted,bool);observed=np.asarray(observed,bool)
    intersection=int((predicted&observed).sum());union=int((predicted|observed).sum())
    def boundary(mask):return mask&~cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    pe=boundary(predicted);oe=boundary(observed)
    if not pe.any() or not oe.any():
        return dict(iou=intersection/max(union,1),edge_error_px=float(max(observed.shape)) if union else 0.,
            observed_boundary_coverage_2px=0.,visible_boundary_samples=int(pe.sum()),intersection=intersection,union=union)
    pd=cv2.distanceTransform((~pe).astype(np.uint8),cv2.DIST_L2,5)
    od=cv2.distanceTransform((~oe).astype(np.uint8),cv2.DIST_L2,5)
    return dict(iou=intersection/max(union,1),edge_error_px=float((pd[oe].mean()+od[pe].mean())*.5),
        observed_boundary_coverage_2px=float((pd[oe]<=2).mean()),visible_boundary_samples=int(pe.sum()),
        intersection=intersection,union=union)


def fit_visible_part(parts, views, masks, target, holdout_ids=(), max_evaluations=650,
                     translation_limit_m=.004):
    if not 3<=len(views)<=8 or any(v.get('phase') not in ('pregrasp','pregrasp_auxiliary') for v in views):
        raise ValueError('Expected 3..8 static calibrated views')
    projector=VisiblePartProjector(parts,target,views,masks)
    # A larger search domain is an explicit hypothesis, not a relaxed accuracy
    # gate. None scales it from the current part's size for a coarse repair.
    if translation_limit_m is None:translation_limit_m=min(.05,max(.001,.5*float(max(projector.mesh.extents))))
    if not np.isfinite(translation_limit_m) or not 0<translation_limit_m<=.05:
        raise ValueError('Expected a translation search radius in (0, 0.05] metres')
    translation_limit_mm=translation_limit_m*1000
    # Existing rotational symmetry ties radial scales. No target CAD or
    # semantic primitive dimensions are used to choose the parameterization.
    variance=np.var(projector.mesh.vertices,axis=0)
    error,a,b=min((abs(variance[a]-variance[b])/max(variance[a],variance[b],1e-12),a,b)
        for a,b in ((0,1),(0,2),(1,2)))
    radial=(a,b) if error<.035 else None
    groups=[list(radial),[next(i for i in range(3) if i not in radial)]] if radial else [[0],[1],[2]]
    def unpack(parameters):
        scale=np.ones(3)
        for group,value in zip(groups,parameters[3:]):scale[group]=np.exp(value)
        return np.asarray(parameters[:3])*.001,scale
    initial=np.zeros(3+len(groups));training=np.array([v['id'] not in holdout_ids for v in views])
    usable=np.array([r['mask'].sum()>=40 for r in projector.records])
    if (training&usable).sum()<2 or (holdout_ids and (~training&usable).sum()<1):
        raise ValueError('Insufficient observed part masks in training/held-out cameras')
    indices=np.flatnonzero(training&usable);evaluations=0;best_value=np.inf;best=initial.copy();history=[]
    def objective(parameters):
        nonlocal evaluations,best_value,best
        translation,scale=unpack(parameters);intersection=0;union=0
        for i in indices:
            pred=projector.render(i,translation,scale);observed=projector.records[i]['mask']
            intersection+=(pred&observed).sum();union+=(pred|observed).sum()
        # Pixel-area weighting keeps almost-occluded slivers from outweighing
        # views with a full visible surface. Weak priors bound hidden extent.
        value=1-intersection/max(union,1)+1e-4*float(np.dot(parameters,parameters))
        evaluations+=1
        if value<best_value:
            best_value=value;best=np.array(parameters);history.append({'evaluation':evaluations,'training_loss':float(value)})
        return float(value)
    objective(initial)
    minimize(objective,initial,method='Powell',bounds=[(-translation_limit_mm,translation_limit_mm)]*3+[(-.4,.4)]*len(groups),
        options={'maxfev':max_evaluations,'xtol':.015,'ftol':1e-4,'direc':np.diag([.35]*3+[.1]*len(groups))})
    translation,scale=unpack(best)
    before=[mask_metrics(projector.render(i,np.zeros(3),np.ones(3)),r['mask']) for i,r in enumerate(projector.records)]
    after=[mask_metrics(projector.render(i,translation,scale),r['mask']) for i,r in enumerate(projector.records)]
    def aggregate(rows,selection):
        return sum(rows[i]['intersection'] for i in np.flatnonzero(selection))/max(1,sum(rows[i]['union'] for i in np.flatnonzero(selection)))
    train_before=aggregate(before,training&usable);train_after=aggregate(after,training&usable)
    held_before=aggregate(before,~training&usable);held_after=aggregate(after,~training&usable)
    held_no_regression=all(after[i]['iou']>=before[i]['iou']-.02 for i in np.flatnonzero(~training&usable))
    # Use the same correspondence-support rule as the edge fitter. A large
    # frontal mask can otherwise hide an unexplained side view, and a holdout
    # IoU change from 0.01 to 0.02 would incorrectly certify a usable local fit.
    outline_supported=all(after[i]['observed_boundary_coverage_2px']>=.5 for i in np.flatnonzero(usable))
    accepted=bool(outline_supported and train_after>train_before+.01 and
        (not holdout_ids or (held_after>=held_before and held_no_regression)))
    rows={name:dict(translation_m=translation.tolist() if name==target else [0.,0.,0.],
        scale_xyz=scale.tolist() if name==target else [1.,1.,1.],
        pivot_m=projector.pivot.tolist() if name==target else [0.,0.,0.],rotation_matrix=np.eye(3).tolist()) for name in parts}
    return dict(parts=rows,method='first_hit_visible_part_mask_fit',RGB_candidate_accepted=accepted,
        baseline_edge_error_px=[r['edge_error_px'] for r in before],candidate_edge_error_px=[r['edge_error_px'] for r in after],
        visible_edge_samples_before=[r['visible_boundary_samples'] for r in before],visible_edge_samples_after=[r['visible_boundary_samples'] for r in after],
        observed_edge_coverage_before=[r['observed_boundary_coverage_2px'] for r in before],
        observed_edge_coverage_after=[r['observed_boundary_coverage_2px'] for r in after],
        mask_iou_before=[r['iou'] for r in before],mask_iou_after=[r['iou'] for r in after],
        training_IoU_before=train_before,training_IoU_after=train_after,heldout_IoU_before=held_before,heldout_IoU_after=held_after,
        heldout_view_ids=list(holdout_ids),view_ids=[v['id'] for v in views],active_parts=[target],frozen_parts=[n for n in parts if n!=target],
        part_outline_minimum_coverage=.5,part_outline_supported=bool(outline_supported),
        translation_search_limit_m=float(translation_limit_m),
        acceptance_rule='Training visible-mask IoU improves by >0.01; held-out aggregate does not worsen and no held-out camera drops by >0.02. Every usable view must explain at least half its observed boundary within the existing 2 px correspondence tolerance. Local candidate only; not a metric accuracy threshold.',
        status='candidate_requires_validation',history=history,evaluations=evaluations,GT_read=False,API_calls=0,
        scope='Visible part masks with generated-neighbor occlusion. Hidden surface/connection dimensions remain inferred; no CAD, new topology, material or autonomous robot claim.')
