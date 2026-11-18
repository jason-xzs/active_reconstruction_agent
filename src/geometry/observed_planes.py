"""Color-associated measured plane registration for low-texture RGB-D objects.

Planes are hypotheses extracted from sensor points, not primitive/CAD priors.
No expected angles, dimensions, part count, camera pose or category is supplied.
"""
from itertools import combinations,permutations
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation


def choose_unambiguous(candidates,center):
    """Do not arbitrarily pick among observationally similar rigid explanations."""
    if not candidates:return None,False
    cost,best,_=candidates[0]
    for other_cost,other,_ in candidates[1:]:
        if other_cost>cost+max(.0005,.15*cost):continue
        angle=np.degrees(Rotation.from_matrix(best[:3,:3]@other[:3,:3].T).magnitude())
        shift=np.linalg.norm((best[:3,:3]-other[:3,:3])@center+best[:3,3]-other[:3,3])
        if angle>10 or shift>.005:return None,True
    return best,False


def extract_planes(cloud,o3d):
    remaining=cloud;planes=[]
    for _ in range(7):
        if len(remaining.points)<80:break
        coeff,ids=remaining.segment_plane(distance_threshold=.0008,ransac_n=3,num_iterations=800)
        if len(ids)<max(60,len(cloud.points)*.035):break
        selected=remaining.select_by_index(ids);points=np.asarray(selected.points);colors=np.asarray(selected.colors)
        center=np.median(points,axis=0);normal=np.array(coeff[:3]);normal/=np.linalg.norm(normal)
        if np.dot(normal,center)>0:normal=-normal
        color=np.median(colors,axis=0);span=np.linalg.svd(points-points.mean(0),compute_uv=False)
        if span[1]>.006:
            planes.append(dict(normal=normal,offset=float(normal@points.mean(0)),center=center,color=color,count=len(ids)))
        remaining=remaining.select_by_index(ids,invert=True)
    return planes


def plane_pose_candidates(source,target,a,b,ca,cb):
    """Two nonparallel observed normals fix rotation; RGB-D support fixes sliding."""
    candidates=[];tree=cKDTree(np.c_[b,cb*.03]);centera=a.mean(0);centerb=b.mean(0)
    # Three independent measured planes constrain all translations directly;
    # prefer these constraints when actually observed, without assuming a box.
    for ia in combinations(range(len(source)),3):
        na=np.array([source[i]['normal'] for i in ia])
        if abs(np.linalg.det(na))<.2:continue
        for ib in permutations(range(len(target)),3):
            nb=np.array([target[j]['normal'] for j in ib])
            if np.max(np.abs(na@na.T-nb@nb.T))>.12:continue
            if max(np.linalg.norm(source[i]['color']-target[j]['color']) for i,j in zip(ia,ib))>.2:continue
            u,_,vt=np.linalg.svd(na.T@nb);sign=np.eye(3);sign[-1,-1]=np.linalg.det(vt.T@u.T);r=vt.T@sign@u.T
            if np.max(np.linalg.norm(na@r.T-nb,axis=1))>.1:continue
            rhs=np.array([target[j]['offset']-source[i]['offset'] for i,j in zip(ia,ib)])
            t=np.linalg.solve(nb,rhs);selected=np.arange(len(a))%5!=0
            dist,_=tree.query(np.c_[a[selected]@r.T+t,ca[selected]*.03]);cost=float(np.mean(np.minimum(dist,.015)))
            matrix=np.eye(4);matrix[:3,:3]=r;matrix[:3,3]=t
            candidates.append((cost,matrix,dict(source_planes=list(ia),target_planes=list(ib),train_color_geometry_cost_m=cost,translation_constraint='three_independent_observed_planes')))
    for ia in combinations(range(len(source)),2):
        na=np.array([source[i]['normal'] for i in ia])
        if np.linalg.norm(np.cross(*na))<.35:continue
        for ib in permutations(range(len(target)),2):
            nb=np.array([target[i]['normal'] for i in ib])
            if abs(na[0]@na[1]-nb[0]@nb[1])>.12:continue
            if max(np.linalg.norm(source[i]['color']-target[j]['color']) for i,j in zip(ia,ib))>.2:continue
            u,_,vt=np.linalg.svd(na.T@nb);sign=np.eye(3);sign[-1,-1]=np.linalg.det(vt.T@u.T);r=vt.T@sign@u.T
            if np.max(np.linalg.norm(na@r.T-nb,axis=1))>.1:continue
            rhs=np.array([target[j]['offset']-source[i]['offset'] for i,j in zip(ia,ib)])
            t=np.linalg.lstsq(nb,rhs,rcond=None)[0];axis=np.cross(*nb);axis/=np.linalg.norm(axis)
            initial=float((centerb-r@centera-t)@axis)
            # Score only a deterministic subset, reserving the rest for the caller's check.
            selected=np.arange(len(a))%5!=0;aa=a[selected];cc=ca[selected]
            def loss(slide):
                xyz=aa@r.T+t+axis*slide;dist,idx=tree.query(np.c_[xyz,cc*.03])
                return float(np.mean(np.minimum(dist,.015)))
            grid=initial+np.linspace(-.04,.04,25);costs=[loss(v) for v in grid];best=int(np.argmin(costs));lo=grid[max(0,best-1)];hi=grid[min(len(grid)-1,best+1)]
            fit=minimize_scalar(loss,bounds=(lo,hi),method='bounded',options={'xatol':1e-5})
            matrix=np.eye(4);matrix[:3,:3]=r;matrix[:3,3]=t+axis*fit.x
            candidates.append((float(fit.fun),matrix,dict(source_planes=list(ia),target_planes=list(ib),train_color_geometry_cost_m=float(fit.fun))))
    return sorted(candidates,key=lambda r:r[0])[:5]
