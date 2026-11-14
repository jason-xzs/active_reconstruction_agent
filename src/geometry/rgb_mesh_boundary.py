"""Close Poisson box-boundary openings only beyond the observed clipping hull.

The added cap is an algebraic aid for solid intersection and must lie strictly
outside the RGB hull. It is never a completion of a target hole or hidden face.
"""
import numpy as np
import trimesh


def close_external_planar_boundaries(mesh,clip_bounds,margin=.001):
    bounds=np.asarray(clip_bounds,float)
    counts=np.bincount(mesh.edges_unique_inverse)
    if np.any(counts>2):raise ValueError('Poisson has nonmanifold shared edges')
    directed=mesh.edges[counts[mesh.edges_unique_inverse]==1]
    if not len(directed):
        if not mesh.is_volume:raise ValueError('Poisson has invalid closed orientation')
        return mesh,{'added_faces':0,'caps':[]}
    neighbors={}
    for a,b in directed:
        neighbors.setdefault(int(a),[]).append(int(b));neighbors.setdefault(int(b),[]).append(int(a))
    if any(len(v)!=2 for v in neighbors.values()):raise ValueError('Poisson boundary is not a simple loop')
    remaining=set(neighbors);components=[]
    while remaining:
        group=set();stack=[min(remaining)]
        while stack:
            vertex=stack.pop()
            if vertex in group:continue
            group.add(vertex);stack.extend(neighbors[vertex])
        remaining-=group;components.append(group)
    vertices=list(mesh.vertices);faces=list(mesh.faces);caps=[]
    for group in components:
        ids=np.array(sorted(group));xyz=mesh.vertices[ids];span=np.ptp(xyz,axis=0)
        axes=np.flatnonzero(span<1e-8)
        if len(axes)!=1:raise ValueError('Poisson opening is not a planar box boundary')
        axis=int(axes[0]);coordinate=float(xyz[:,axis].mean())
        separation=max(bounds[0,axis]-coordinate,coordinate-bounds[1,axis])
        if separation<=margin:raise ValueError('Refuse to cap an opening inside or near the observed RGB hull')
        edges=directed[np.isin(directed[:,0],ids)]
        center=xyz.mean(axis=0)
        # Reverse boundary edges so new cap and old surface share opposite
        # edge directions. Reject a non-star-shaped fan instead of guessing.
        cross=np.cross(mesh.vertices[edges[:,0]]-mesh.vertices[edges[:,1]],center-mesh.vertices[edges[:,1]])
        signed=cross[:,axis]
        if not (np.all(signed>1e-14) or np.all(signed<-1e-14)):
            raise ValueError('External boundary cannot be safely triangulated as a planar fan')
        center_index=len(vertices);vertices.append(center)
        faces.extend([[int(b),int(a),center_index] for a,b in edges])
        caps.append({'axis':axis,'coordinate_m':coordinate,'distance_outside_RGB_hull_m':float(separation),
            'boundary_vertices':len(ids),'cap_area_m2':float(np.abs(signed).sum()/2)})
    result=trimesh.Trimesh(np.array(vertices),np.array(faces),process=False)
    if not result.is_volume:raise ValueError('External cap did not produce a consistently oriented solid')
    return result,{'added_faces':len(result.faces)-len(mesh.faces),'caps':caps,
        'scope':'Temporary planar caps strictly beyond the observed RGB clipping-hull bounds; removed by subsequent solid intersection. No target hole filled.'}
