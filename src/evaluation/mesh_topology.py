"""Offline topology with explicit numerical cleanup, never a geometry repair."""
import numpy as np


def component_count(mesh):
    """Count face components without constructing a mesh for every fragment."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    edges=mesh.face_adjacency
    graph=coo_matrix((np.ones(len(edges),dtype=np.uint8),(edges[:,0],edges[:,1])),
        shape=(len(mesh.faces),len(mesh.faces)))
    return int(connected_components(graph,directed=False,return_labels=False))


def _nonmanifold_vertices(mesh):
    """Closed triangulated surfaces require every vertex link to be one cycle."""
    faces=np.asarray(mesh.faces)
    center=faces.reshape(-1)
    links=np.stack((np.roll(faces,-1,axis=1).reshape(-1),
                    np.roll(faces,-2,axis=1).reshape(-1)),axis=1)
    order=np.argsort(center,kind='stable');center=center[order];links=links[order]
    boundaries=np.r_[0,np.flatnonzero(np.diff(center))+1,len(center)]
    invalid=0
    for start,end in zip(boundaries[:-1],boundaries[1:]):
        adjacency={}
        for a,b in links[start:end]:
            adjacency.setdefault(int(a),[]).append(int(b))
            adjacency.setdefault(int(b),[]).append(int(a))
        if any(len(v)!=2 for v in adjacency.values()):
            invalid+=1;continue
        seen=set();pending=[next(iter(adjacency))]
        while pending:
            vertex=pending.pop()
            if vertex in seen:continue
            seen.add(vertex);pending.extend(v for v in adjacency[vertex] if v not in seen)
        invalid+=len(seen)!=len(adjacency)
    return int(invalid)


def topology(mesh,check_vertex_links=False):
    _,counts=np.unique(mesh.edges_unique_inverse,return_counts=True)
    report={'vertices_after_uv_seam_merge':len(mesh.vertices),'faces':len(mesh.faces),
        'watertight':bool(mesh.is_watertight),'winding_consistent':bool(mesh.is_winding_consistent),
        'boundary_edges':int((counts==1).sum()),'nonmanifold_edges':int((counts>2).sum()),
        'degenerate_faces':int((mesh.area_faces<1e-14).sum()),'euler_number':int(mesh.euler_number),
        'connected_components':component_count(mesh),
        'extents_mm':(mesh.extents*1000).tolist(),'surface_area_cm2':float(mesh.area*1e4)}
    if check_vertex_links:
        valid_edges=report['watertight'] and not report['degenerate_faces']
        report['nonmanifold_vertices']=_nonmanifold_vertices(mesh) if valid_edges else None
        valid=valid_edges and report['nonmanifold_vertices']==0 and report['winding_consistent']
        report['closed_orientable_vertex_manifold']=bool(valid)
        if valid:
            b0=report['connected_components'];b1=2*b0-report['euler_number']
            if b1>=0 and b1%2==0:
                report['surface_betti_z2']=[b0,b1,b0]
                report['total_surface_genus']=b1//2
                report['betti_protocol']='Closed orientable triangular boundary surface: b2=b0; b1=2*b0-Euler. Vertex links checked. Not solid-volume homology or voxel homology.'
    return report


def inspect_topology(mesh):
    raw=mesh.copy();raw.merge_vertices(merge_tex=True,merge_norm=True,digits_vertex=10)
    before=topology(raw)
    clean=raw.copy()
    clean.update_faces(clean.nondegenerate_faces(height=1e-9))
    clean.update_faces(clean.unique_faces());clean.remove_unreferenced_vertices()
    after=topology(clean,check_vertex_links=True)
    return {'raw_after_uv_merge':before,'numerically_cleaned':after,
        'cleanup':{'protocol':'Merge coincident UV/normals seams at 10 decimal places in metres; remove triangles with height <=1e-9 m and exact duplicate faces; remove unused vertices. No hole filling, remeshing or smoothing. Evaluation only; exported assets untouched.',
            'faces_removed':len(raw.faces)-len(clean.faces),
            'surface_area_change_m2':float(clean.area-raw.area),
            'relative_surface_area_change':float((clean.area-raw.area)/max(raw.area,1e-30))}}
