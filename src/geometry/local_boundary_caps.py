"""Bounded triangulation proposals for simple measured-surface boundary loops.

Only current generated geometry enters. New faces are inferred, never measured
coverage. The caller must independently check depth/free space and appearance.
"""
import numpy as np


def _cross(a, b):
    return a[0]*b[1]-a[1]*b[0]


def _simple_polygon(uv, eps=2e-14):
    """Reject crossing/touching non-neighbor edges before triangulation."""
    n=len(uv)
    for i in range(n):
        a,b=uv[i],uv[(i+1)%n]
        for j in range(i+1,n):
            if j in (i,(i+1)%n) or (j+1)%n==i:continue
            c,d=uv[j],uv[(j+1)%n]
            if np.any(np.maximum(np.minimum(a,b),np.minimum(c,d))>
                      np.minimum(np.maximum(a,b),np.maximum(c,d))+1e-10):continue
            ab=np.array([_cross(b-a,c-a),_cross(b-a,d-a)])
            cd=np.array([_cross(d-c,a-c),_cross(d-c,b-c)])
            if ab.min()<=eps and ab.max()>=-eps and cd.min()<=eps and cd.max()>=-eps:return False
    return True


def _ear_triangles(uv, sign, eps=2e-14):
    """Deterministic ear clipping; no simplification of boundary vertices."""
    remaining=list(range(len(uv)));triangles=[]
    while len(remaining)>3:
        found=False
        for k,b in enumerate(remaining):
            a,c=remaining[k-1],remaining[(k+1)%len(remaining)]
            if _cross(uv[b]-uv[a],uv[c]-uv[b])*sign<=eps:continue
            others=[q for q in remaining if q not in (a,b,c)]
            if any(min(_cross(uv[b]-uv[a],uv[q]-uv[a])*sign,
                       _cross(uv[c]-uv[b],uv[q]-uv[b])*sign,
                       _cross(uv[a]-uv[c],uv[q]-uv[c])*sign)>=-eps for q in others):continue
            triangles.append((a,b,c));remaining.pop(k);found=True;break
        if not found:return None
    a,b,c=remaining
    if _cross(uv[b]-uv[a],uv[c]-uv[b])*sign<=eps:return None
    return triangles+[tuple(remaining)]


def _subdivided_cap(points, ears):
    """Split internal diagonals to avoid reusing any pre-existing mesh edge.

    Every non-boundary edge touches a new vertex. A previously existing face
    across the same pair of boundary vertices cannot become nonmanifold.
    """
    n=len(points);new=[];midpoints={};faces=[]
    for tri in ears:
        center=n+len(new);new.append(points[list(tri)].mean(0))
        for a,b in zip(tri,tri[1:]+tri[:1]):
            if (a-b)%n in (1,n-1):chain=[a,b]
            else:
                edge=tuple(sorted((a,b)))
                if edge not in midpoints:
                    midpoints[edge]=n+len(new);new.append((points[a]+points[b])/2)
                chain=[a,midpoints[edge],b]
            # Reverse boundary winding relative to the existing surface.
            faces.extend((chain[i+1],chain[i],center) for i in range(len(chain)-1))
    return np.asarray(new),np.asarray(faces,int)


def _oriented_boundary_cycles(faces, boundary):
    """Follow incident triangle fans through pinched boundary vertices.

    A degree-four boundary vertex can be two small holes touching at one
    point. Degree alone cannot separate them. Opposite halfedges determine
    which outgoing boundary edge belongs to the same surface fan. Ambiguous
    nonmanifold edges or inconsistent winding remain unsupported.
    """
    successors={};ambiguous=set()
    for a,b,c in faces:
        for key,value in (((int(a),int(b)),(int(b),int(c))),
                          ((int(b),int(c)),(int(c),int(a))),
                          ((int(c),int(a)),(int(a),int(b)))):
            if key in successors:ambiguous.add(key)
            successors[key]=value
    boundary_set={tuple(map(int,e)) for e in boundary};following={}
    for edge in boundary_set:
        cursor=edge;seen=set()
        while cursor not in seen and cursor not in ambiguous and cursor in successors:
            seen.add(cursor);nxt=successors[cursor]
            if nxt in boundary_set:
                following[edge]=nxt;break
            if nxt in ambiguous:break
            cursor=(nxt[1],nxt[0])
    cycles=[];pending=set(boundary_set);rejected=0
    while pending:
        start=min(pending);chain=[];visited=set();edge=start
        while edge not in visited and edge in pending and edge in following:
            chain.append(edge);visited.add(edge);edge=following[edge]
        pending-=visited
        if edge!=start or not chain:
            pending.discard(start);rejected+=1;continue
        # A fan cycle may revisit a vertex. Extract each closed simple loop,
        # retaining every boundary edge exactly once and its original winding.
        path=[chain[0][0]];positions={path[0]:0}
        for _,b in chain:
            if b in positions:
                k=positions[b];loop=path[k:]
                if len(loop)>=3:cycles.append(loop)
                else:rejected+=1
                for v in path[k+1:]:positions.pop(v,None)
                path=path[:k+1]
            else:
                positions[b]=len(path);path.append(b)
        if len(path)>1:rejected+=1
    return cycles,rejected


def propose_boundary_caps(vertices, faces, center_xyz, radius_m,
                          max_loop_diameter_m=.006, max_planarity_m=.00075):
    vertices=np.asarray(vertices,float);faces=np.asarray(faces,int);center=np.asarray(center_xyz,float)
    if (vertices.ndim!=2 or vertices.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3
            or center.shape!=(3,) or not np.isfinite(vertices).all() or not np.isfinite(center).all()
            or not np.isfinite([radius_m,max_loop_diameter_m,max_planarity_m]).all()
            or not 0<radius_m<=.5 or not 0<max_loop_diameter_m<=.02
            or not 0<max_planarity_m<=.002 or (faces<0).any() or (faces>=len(vertices)).any()):
        raise ValueError('Finite metric mesh and bounded local cap region required')
    xyz,first,inverse=np.unique(vertices,axis=0,return_index=True,return_inverse=True)
    f=inverse[faces];directed=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    _,idx,counts=np.unique(np.sort(directed,axis=1),axis=0,return_index=True,return_counts=True)
    boundary=directed[idx[counts==1]]
    adjacent={}
    for a,b in boundary:
        adjacent.setdefault(int(a),set()).add(int(b));adjacent.setdefault(int(b),set()).add(int(a))
    outgoing={}
    for a,b in boundary:outgoing.setdefault(int(a),[]).append(int(b))
    remaining=set(adjacent);caps=[];skipped={};loops=[];branched_edges=[];regions=[]
    def reject(reason):skipped[reason]=skipped.get(reason,0)+1
    def local_reject(reason,points):
        reject(reason)
        regions.append(dict(reason=reason,boundary_vertices=len(points),
            center_object_m=points.mean(0).tolist(),bounds_object_m=[points.min(0).tolist(),points.max(0).tolist()],
            bounding_diameter_m=float(np.linalg.norm(np.ptp(points,axis=0)))))
    while remaining:
        seed=min(remaining);stack=[seed];component=set()
        while stack:
            v=stack.pop()
            if v in component:continue
            component.add(v);stack.extend(adjacent[v]-component)
        remaining-=component
        if any(len(adjacent[v])!=2 or len(outgoing.get(v,[]))!=1 for v in component):
            branched_edges.extend((a,b) for a in sorted(component) for b in outgoing.get(a,[]));continue
        loop=[seed];cursor=outgoing[seed][0]
        while cursor not in loop:
            loop.append(cursor);cursor=outgoing[cursor][0]
        if cursor!=seed or len(loop)!=len(component) or len(loop)<3:
            reject('not_one_oriented_loop');continue
        loops.append(loop)
    fan_cycles=0
    if branched_edges:
        recovered,invalid=_oriented_boundary_cycles(f,branched_edges)
        loops.extend(recovered);fan_cycles=len(recovered)
        if invalid:skipped['ambiguous_or_inconsistent_boundary_fan']=invalid
    for loop in loops:
        points=xyz[loop]
        if np.any(np.linalg.norm(points-center,axis=1)>radius_m):
            reject('outside_declared_region');continue
        if np.linalg.norm(np.ptp(points,axis=0))>max_loop_diameter_m:
            local_reject('diameter_bound',points);continue
        midpoint=points.mean(0);_,_,basis=np.linalg.svd(points-midpoint,full_matrices=False)
        if np.max(np.abs((points-midpoint)@basis[-1]))>max_planarity_m:
            local_reject('nonplanar',points);continue
        uv=(points-midpoint)@basis[:2].T;cross=uv[:,0]*np.roll(uv[:,1],-1)-uv[:,1]*np.roll(uv[:,0],-1)
        area=cross.sum()/2
        if abs(area)<1e-14:
            reject('zero_projected_area');continue
        centroid=((uv+np.roll(uv,-1,axis=0))*cross[:,None]).sum(0)/(6*area)
        edge=np.roll(uv,-1,axis=0)-uv;ray=centroid-uv
        support=(edge[:,0]*ray[:,1]-edge[:,1]*ray[:,0])*np.sign(area)
        if not _simple_polygon(uv):
            local_reject('self_intersecting_projected_boundary',points);continue
        if (support<=2e-14).any():
            ears=_ear_triangles(uv,np.sign(area))
            if ears is None:
                reject('no_nondegenerate_ear_triangulation');continue
            added,local_faces=_subdivided_cap(points,ears)
            # The subdivision must not silently weld to existing geometry.
            if any(np.min(np.linalg.norm(xyz-point,axis=1))<=1e-7 for point in added):
                reject('new_vertex_coincides_with_existing_vertex');continue
            if len(np.unique(added.astype(np.float32),axis=0))!=len(added):
                reject('coincident_new_cap_vertices');continue
            triangles=np.concatenate([points,added])[local_faces]
            areas=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
            if (areas<2e-14).any():
                reject('degenerate_cap_triangle');continue
            caps.append(dict(boundary_vertex_indices=first[loop].tolist(),
                added_vertices=added.tolist(),local_faces=local_faces.tolist(),
                triangulation='subdivided_ear_clipping',inferred=True,projected_area_m2=float(abs(area))))
            continue
        point=midpoint+centroid@basis[:2]
        if np.min(np.linalg.norm(xyz-point,axis=1))<=1e-7:
            reject('center_coincides_with_existing_vertex');continue
        # New radial edges all terminate at a NEW vertex. They cannot reuse
        # an existing diagonal and create a third face on that old edge.
        triangles=np.stack([np.roll(points,-1,axis=0),points,np.broadcast_to(point,points.shape)],axis=1)
        areas=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
        if (areas<2e-14).any():
            reject('degenerate_cap_triangle');continue
        caps.append(dict(boundary_vertex_indices=first[loop].tolist(),center_xyz=point.tolist(),
                         triangulation='star_fan',inferred=True,projected_area_m2=float(abs(area))))
    return caps,dict(accepted_loops=len(caps),new_faces=sum(len(c.get('local_faces',c['boundary_vertex_indices'])) for c in caps),
        triangulations={method:sum(c['triangulation']==method for c in caps) for method in ('star_fan','subdivided_ear_clipping')},
        pinched_boundary_cycles_recovered=fan_cycles,
        unresolved_boundary_regions=sorted(regions,key=lambda r:-r['bounding_diameter_m'])[:8],
        unresolved_regions_omitted=max(0,len(regions)-8),
        skipped_loops=skipped,region_center_xyz=center.tolist(),region_radius_m=float(radius_m),
        max_loop_diameter_m=float(max_loop_diameter_m),max_planarity_m=float(max_planarity_m),
        original_vertices_modified=False,GT_read=False,quality_accepted=False,
        scope='Local simple projected-polygon caps; inferred closure, not proof of a missing surface. '
              'Unresolved boundary boxes locate generated-mesh defects or genuine openings; check acquired RGB/depth before any further cap or view. '
              'No full 3D self-intersection/depth/appearance certificate.')
