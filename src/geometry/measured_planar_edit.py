"""Bounded planar denoising; preserve topology and open-group boundaries."""
import numpy as np


def planar_projection(vertices, faces, plane_equations, maximum_displacement_m=.00075):
    import trimesh
    xyz=np.asarray(vertices,float);tri=np.asarray(faces,int);planes=np.asarray(plane_equations,float)
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or tri.ndim!=2 or tri.shape[1]!=3
            or planes.ndim!=2 or planes.shape[1]!=4 or not len(planes)
            or not np.isfinite(xyz).all() or not np.isfinite(planes).all()
            or not 0<maximum_displacement_m<=.00075):
        raise ValueError('Invalid bounded planar edit')
    length=np.linalg.norm(planes[:,:3],axis=1)
    if (length<1e-8).any():raise ValueError('Degenerate plane')
    planes=planes/length[:,None]
    # UV/material seams often duplicate every exported corner. Recover only
    # exact coordinate adjacency for this calculation; never weld the scene.
    unique,inverse=np.unique(xyz,axis=0,return_inverse=True)
    mesh=trimesh.Trimesh(unique,inverse[tri],process=False)
    # Separate manufacturing hypotheses may share an open edge. Leaving its
    # coordinates verbatim prevents a local denoiser from opening new cracks.
    edges,counts=np.unique(np.sort(mesh.edges,axis=1),axis=0,return_counts=True)
    locked=np.zeros(len(unique),bool);locked[np.unique(edges[counts!=2])]=True
    distance=unique@planes[:,:3].T+planes[:,3]
    facing=np.abs(mesh.vertex_normals@planes[:,:3].T)
    # At a manufactured crease, averaged vertex normals point between the
    # two measured planes. Requiring a .9 vertex dot product discarded exactly
    # those edge vertices. Require adjacent FACE support for each constraint.
    supported=np.zeros((len(unique),len(planes)),bool)
    face_facing=np.abs(mesh.face_normals@planes[:,:3].T)
    face_gap=np.abs(mesh.triangles_center@planes[:,:3].T+planes[:,3])
    for i in range(len(planes)):
        ids=(face_facing[:,i]>=.9)&(face_gap[:,i]<=maximum_displacement_m)
        supported[np.unique(mesh.faces[ids]),i]=True
    eligible=(np.abs(distance)<=maximum_displacement_m)&((facing>=.9)|supported)&~locked[:,None]
    costs=np.where(eligible,np.abs(distance),np.inf)
    labels=np.argmin(costs,axis=1);selected=eligible.any(1)
    ids=np.flatnonzero(selected)
    edited=unique.copy();edited[ids]-=distance[ids,labels[ids],None]*planes[labels[ids],:3]
    crease_vertices=0
    # Project to an intersection only with independent, locally supported
    # constraints. Parallel opposite sides cannot collapse a thin part.
    multiple=np.flatnonzero(eligible.sum(1)>1)
    for vertex in multiple:
        ordered=np.flatnonzero(eligible[vertex])
        ordered=ordered[np.argsort(np.abs(distance[vertex,ordered]),kind='stable')]
        selected_planes=[]
        for index in ordered:
            candidate=selected_planes+[int(index)]
            normals=planes[candidate,:3]
            if len(candidate)<=3 and np.linalg.eigvalsh(normals@normals.T).min()>.1:
                selected_planes=candidate
        if len(selected_planes)<2:continue
        normals=planes[selected_planes,:3]
        delta=normals.T@np.linalg.solve(normals@normals.T,distance[vertex,selected_planes])
        if np.linalg.norm(delta)<=maximum_displacement_m:
            edited[vertex]=unique[vertex]-delta;crease_vertices+=1
    result=edited[inverse];labels=labels[inverse];locked=locked[inverse]
    changed=np.linalg.norm(result-xyz,axis=1)>1e-9
    return result,dict(vertices_changed=int(changed.sum()),boundary_vertices_locked=int(locked.sum()),
        maximum_displacement_m=float(np.linalg.norm(result-xyz,axis=1).max(initial=0)),
        selected_plane_vertex_counts=[int((changed&(labels==i)).sum()) for i in range(len(planes))],
        crease_unique_vertices_projected=crease_vertices,
        topology_preserved=True,boundary_preserved=bool(np.array_equal(result[locked],xyz[locked])),
        scope='Nearby measured-plane projection, with independently supported plane intersections at creases. Open boundaries locked. No inferred thickness, hole filling, part regrouping or acceptance.')
