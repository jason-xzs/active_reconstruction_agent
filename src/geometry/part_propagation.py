"""Conservative surface-neighbour label inference; no part count or GT prior."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def propagate_labels(mesh,labels,max_distance_m=None,ambiguity_margin_m=.003):
    labels=np.asarray(labels);result=labels.copy();adj=mesh.face_adjacency
    if max_distance_m is None:max_distance_m=float(max(mesh.extents))*.1
    if max_distance_m<=0 or ambiguity_margin_m<0:raise ValueError('Invalid propagation limits')
    dot=(mesh.face_normals[adj[:,0]]*mesh.face_normals[adj[:,1]]).sum(1)
    # Crossing a sharp crease would invent ownership of a different face.
    adj=adj[dot>=np.cos(np.radians(30))];dot=dot[dot>=np.cos(np.radians(30))]
    distance=np.linalg.norm(mesh.triangles_center[adj[:,0]]-mesh.triangles_center[adj[:,1]],axis=1)
    weight=np.maximum(distance,1e-9)/np.maximum(dot,.1)**2
    graph=coo_matrix((np.r_[weight,weight],(np.r_[adj[:,0],adj[:,1]],np.r_[adj[:,1],adj[:,0]])),shape=(len(labels),len(labels))).tocsr()
    classes=np.unique(labels[labels>=0])
    if not len(classes):return result,np.zeros(len(labels),bool)
    distances=np.stack([dijkstra(graph,directed=False,indices=np.flatnonzero(labels==c),min_only=True,limit=max_distance_m) for c in classes],axis=1)
    order=np.argsort(distances,axis=1);best=np.take_along_axis(distances,order[:,:1],axis=1)[:,0]
    second=np.take_along_axis(distances,order[:,1:2],axis=1)[:,0] if len(classes)>1 else np.full(len(labels),np.inf)
    eligible=(labels<0)&np.isfinite(best)&(best<=max_distance_m)
    margin=np.zeros(len(labels));margin[eligible]=second[eligible]-best[eligible]
    inferred=eligible&(margin>=ambiguity_margin_m);result[inferred]=classes[order[inferred,0]]
    return result,inferred


def veto_observed_mask_conflicts(mesh, labels, inferred, views, masks, depths, tolerance_m=.003, boundary_pixels=2):
    """Reject geometric label extensions contradicted by a visible image mask.

    Only inferred ownership is removed. Missing masks, occluded surfaces,
    rejected poses and unsupported depth cannot veto a label. Mask underfill
    can make this conservative; it is not independent semantic acceptance.
    """
    import cv2
    from geometry.model_ray_visibility import ModelRayVisibility
    result = np.asarray(labels).copy(); inferred = np.asarray(inferred, dtype=bool).copy()
    visibility = ModelRayVisibility(mesh.vertices, mesh.faces)
    centers = mesh.triangles_center
    rejected = np.zeros(len(labels), dtype=bool); by_view = []
    for view in views:
        if view.get('pose_overlap_accepted') is False:
            continue
        view_id = view['id']
        if view_id not in depths:
            continue
        eye = np.asarray(view['camera_position_object'])
        pc = (centers - eye) @ np.asarray(view['camera_rotation_ros_to_object'])
        z = pc[:, 2]; fx, fy, cx, cy = view['intrinsics']
        uv = np.rint(pc[:, :2] / np.maximum(z[:, None], 1e-9) * [fx, fy] + [cx, cy]).astype(int)
        depth = depths[view_id]; height, width = depth.shape
        valid = inferred & (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        ids = np.flatnonzero(valid); x, y = uv[ids].T
        ids = ids[np.isfinite(depth[y, x]) & (depth[y, x] > 0) & (np.abs(depth[y, x] - z[ids]) <= tolerance_m)]
        if not len(ids):
            continue
        ids = ids[visibility.visible(eye, centers[ids])]
        count = 0
        for label in np.unique(result[ids]):
            mask = masks.get(int(label), {}).get(view_id)
            if mask is None:
                continue
            if mask.shape != depth.shape:
                raise ValueError('Part mask and depth dimensions differ')
            keep = cv2.dilate(mask.astype(np.uint8), np.ones((2 * boundary_pixels + 1,) * 2, np.uint8))
            selected = ids[result[ids] == label]; x, y = uv[selected].T
            conflicts = selected[keep[y, x] == 0]
            rejected[conflicts] = True; count += len(conflicts)
        by_view.append(dict(view_id=view_id, conflicting_inferences=count))
    result[rejected] = -1; inferred[rejected] = False
    return result, inferred, dict(rejected_inferred_faces=int(rejected.sum()), by_view=by_view,
        boundary_pixels=boundary_pixels, depth_tolerance_m=tolerance_m,
        scope='Conservative contradiction check against generator masks, not independent semantic acceptance')
