"""Plane/plate proposals from a measured surface, without CAD identities.

These are editable geometric groups, not certified physical parts. Every input
triangle is retained exactly once. Thin parallel opposite faces may form one
plate; images or an independent evaluation must resolve semantic ambiguity.
"""
import numpy as np
from scipy.spatial import cKDTree
import trimesh


def partition_surface(mesh, *, voxel_m=.00075, seed=24, maximum_planes=32):
    import sys
    from project_paths import WORKSPACE
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'))
    import open3d as o3d
    if voxel_m <= 0 or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Invalid measured surface')
    count=min(60000,max(8000,len(mesh.faces)))
    points,faces=trimesh.sample.sample_surface(mesh,count,seed=seed)
    normals=mesh.face_normals[faces]
    o3d.utility.random.seed(seed)
    remaining=np.arange(len(points));planes=[]
    for _ in range(maximum_planes):
        if len(remaining)<500:break
        cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[remaining]))
        model,inliers=cloud.segment_plane(distance_threshold=voxel_m*.8,ransac_n=3,num_iterations=700)
        model=np.asarray(model,float);model/=np.linalg.norm(model[:3])
        local=np.asarray(inliers,int)
        local=local[np.abs(normals[remaining[local]]@model[:3])>=np.cos(np.radians(30))]
        if len(local)<max(300,count*.012):break
        support=points[remaining[local]]
        normal=model[:3];axis=np.eye(3)[np.argmin(abs(normal))]
        first=np.cross(normal,axis);first/=np.linalg.norm(first);second=np.cross(normal,first)
        planes.append(dict(normal=normal,offset=model[3],support=support,
            axes=np.stack([first,second]),samples=len(local)))
        keep=np.ones(len(remaining),bool);keep[local]=False;remaining=remaining[keep]
    if not planes:
        return {-1:np.arange(len(mesh.faces))}, dict(GT_read=False,source_part_count_used=False,
            seed=seed,voxel_m=voxel_m,planes=0,groups=1,merged=[],
            group_faces={'-1':len(mesh.faces)},surface_preserved=True,semantic_parts_verified=False,
            fallback_reason='No supported planar groups; preserve all measured geometry as one unresolved object.',
            scope='Unresolved measured surface; no physical-part decomposition claim.')
    centers=mesh.triangles_center;face_normals=mesh.face_normals
    scores=np.full((len(mesh.faces),len(planes)),np.inf)
    for index,plane in enumerate(planes):
        distance=abs(centers@plane['normal']+plane['offset'])
        valid=(distance<=voxel_m*1.6)&(abs(face_normals@plane['normal'])>=np.cos(np.radians(38)))
        scores[valid,index]=distance[valid]
    labels=np.argmin(scores,axis=1);known=np.isfinite(scores.min(axis=1));labels[~known]=-1
    parent=list(range(len(planes)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    merged=[]
    for i in range(len(planes)):
        a=planes[i];fa=np.flatnonzero(labels==i)
        if len(fa)<20:continue
        for j in range(i):
            b=planes[j];fb=np.flatnonzero(labels==j)
            if len(fb)<20 or abs(a['normal']@b['normal'])<np.cos(np.radians(5)):continue
            separation=abs(np.median(b['support']@a['normal'])+a['offset'])
            if separation>min(.01,.07*max(mesh.extents)):continue
            pa=centers[fa]@a['axes'].T;pb=centers[fb]@a['axes'].T
            lo=np.maximum(pa.min(0),pb.min(0));hi=np.minimum(pa.max(0),pb.max(0))
            intersection=np.prod(np.maximum(0,hi-lo))
            overlap=intersection/max(1e-12,min(np.prod(np.ptp(pa,axis=0)),np.prod(np.ptp(pb,axis=0))))
            na=np.average(face_normals[fa],axis=0,weights=mesh.area_faces[fa]);nb=np.average(face_normals[fb],axis=0,weights=mesh.area_faces[fb])
            opposite=(na@nb)<-.5*np.linalg.norm(na)*np.linalg.norm(nb)
            if separation<voxel_m*1.2:
                close=cKDTree(centers[fa]).query(centers[fb],k=1)[0].min()<voxel_m*3
                join=bool(close and overlap>.3);reason='contiguous_coplanar'
            else:
                join=bool(opposite and overlap>.65);reason='thin_opposite_faces'
            if join:
                parent[root(i)]=root(j)
                merged.append(dict(first=i,second=j,reason=reason,separation_m=float(separation),overlap_proxy=float(overlap)))
    labels[known]=[root(i) for i in labels[known]]
    # Edge strips inherit a nearby supported group. Remote unknown surfaces
    # remain a separate object; no triangles are filled, cut or discarded.
    if known.any() and (~known).any():
        distance,nearest=cKDTree(centers[known]).query(centers[~known],k=1)
        unknown=np.flatnonzero(~known);close=distance<voxel_m*5
        labels[unknown[close]]=labels[known][nearest[close]]
    groups={int(label):np.flatnonzero(labels==label) for label in np.unique(labels)}
    assert sum(map(len,groups.values()))==len(mesh.faces)
    report=dict(GT_read=False,source_part_count_used=False,seed=seed,voxel_m=voxel_m,
        planes=len(planes),groups=len(groups),merged=merged,
        group_faces={str(k):len(v) for k,v in groups.items()},
        surface_preserved=True,semantic_parts_verified=False,
        scope='Measured plane/plate grouping proposals, not physical-part identity or hidden-surface completion.')
    return groups,report
