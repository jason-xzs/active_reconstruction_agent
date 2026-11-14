"""Boundary-preserving local surface plans, independent of Blender and GT.

Builds a new triangulated disk with a harmonic interior and the original 3D
boundary. It does not flatten the possibly non-disk old interior. Faces outside
the declared patch remain unchanged; interior topology changes are explicit.
"""
import hashlib
import json
from pathlib import Path
import numpy as np


def triangle_keys(vertices,faces):
    triangles=np.rint(np.asarray(vertices)[faces]*1e9).astype('<i8')
    order=np.lexsort((triangles[:,:,2],triangles[:,:,1],triangles[:,:,0]),axis=1)
    return np.take_along_axis(triangles,order[:,:,None],axis=1).reshape(-1,9)


def surface_signature(vertices,faces):
    rows=triangle_keys(vertices,faces)
    return hashlib.sha256(rows[np.lexsort(rows.T[::-1])].tobytes()).hexdigest()


def load_editable_object(output,object_name=None):
    """Read a named raw mesh, bound to BOTH the retained scene and its export.

    Exported combined geometry is for evaluation, not object-level editing.
    Only applied, directly editable objects share the calibrated object frame.
    """
    output=Path(output);path=output/'editable_geometry.npz'
    if not path.is_file():raise ValueError('Render the retained scene to refresh editable object geometry first')
    with np.load(path,allow_pickle=False) as data:
        manifest=json.loads(str(data['manifest']))
        if manifest.get('schema')!=1:raise ValueError('Unsupported editable geometry schema')
        for filename,key in (('scene.blend','scene_sha256'),('mesh.ply','export_sha256')):
            current=output/filename
            if not current.is_file() or hashlib.sha256(current.read_bytes()).hexdigest()!=manifest.get(key):
                raise ValueError('Editable geometry is stale relative to '+filename+'; render the current scene')
        rows=manifest['objects']
        if not object_name:
            if len(rows)!=1:raise ValueError('Choose object_name explicitly in a multi-object scene: '+', '.join(r['name'] for r in rows))
            object_name=rows[0]['name']
        selected=[r for r in rows if r['name']==object_name]
        if len(selected)!=1:raise ValueError('Object name is missing or ambiguous in this checkpoint')
        row=selected[0]
        if row['partition_block_reason']:raise ValueError(row['partition_block_reason'])
        vertices=data[row['array_prefix']+'_vertices'].copy();faces=data[row['array_prefix']+'_faces'].copy()
        if surface_signature(vertices,faces)!=row['surface_signature']:raise ValueError('Editable object array integrity mismatch')
    return vertices,faces,dict(row,scene_sha256=manifest['scene_sha256'],export_sha256=manifest['export_sha256'])


def semantic_distance(points,records):
    """Minimum signed mask distance in calibrated pixels, not target depth."""
    import cv2
    from scipy.ndimage import map_coordinates
    from sensing.vision_geometry import transform
    distance=np.full(len(points),np.inf)
    for record in records:
        mask=np.load(record['mask_npy'],allow_pickle=False).astype(np.uint8)
        if mask.ndim!=2 or not np.isin(mask,[0,1]).all():raise ValueError('Expected a binary semantic mask')
        field=cv2.distanceTransform(mask,cv2.DIST_L2,5)-cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
        pose=np.linalg.inv(transform(record['object_pos_xyz'],record['object_quat_wxyz']))@transform(record['camera_pos_xyz'],record['camera_quat_wxyz'])
        pc=(np.asarray(points)-pose[:3,3])@pose[:3,:3];fx,fy,cx,cy=record['intrinsics']
        uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*[fx,fy]+[cx,cy]
        sampled=map_coordinates(field,[uv[:,1],uv[:,0]],order=1,mode='constant',cval=-1e6)
        sampled[pc[:,2]<=.001]=-1e6;distance=np.minimum(distance,sampled)
    return distance


def _semantic_patch(tri,vertices,selected,records):
    """Restrict excision itself, then prune boundary pinches without expansion."""
    import trimesh
    before=int(selected.sum());ids=np.flatnonzero(selected)
    selected[ids[semantic_distance(vertices[tri[ids]].mean(axis=1),records)<-1.]]=False
    allowed=selected.copy()
    adjacency=trimesh.Trimesh(vertices,tri,process=False).face_adjacency
    for iteration in range(16):
        if selected.sum()<16:raise ValueError('No bounded semantic mask support for surface replacement')
        components=trimesh.graph.connected_components(adjacency[selected[adjacency].all(axis=1)],nodes=np.flatnonzero(selected))
        ids=max(components,key=len);selected[:]=False;selected[ids]=True
        part=tri[ids];edges=np.sort(np.concatenate([part[:,[0,1]],part[:,[1,2]],part[:,[2,0]]]),axis=1)
        edges,counts=np.unique(edges,axis=0,return_counts=True)
        nodes,degree=np.unique(edges[counts==1],return_counts=True);bad=nodes[degree!=2]
        if not len(bad):break
        selected[ids[np.isin(part,bad).any(axis=1)]]=False
    else:raise ValueError('Semantic surface boundary remains pinched; refine the region')
    return selected,{'radius_selected_faces':before,'semantic_allowed_faces':int(allowed.sum()),
        'semantic_selected_faces':int(selected.sum()),'semantic_boundary_pruning_steps':iteration,
        'semantic_excision_margin_pixels':1.,'semantic_excision_rule':'Face centers inside all supplied masks with at most one pixel boundary allowance; retain largest edge-connected component and only shrink pinched boundaries.'}


def prepare_surface_part(mesh,seed_xyz,radius_m=.015,spacing_m=.0005,replace_topology=False,mask_records=None):
    """Rebuild one bounded patch while keeping its original boundary verbatim.

    The smooth interior is inferred from its rim, not measured. Non-disk or
    nonmanifold interiors require explicit replace_topology=True. Holes within
    that region can be removed; never use it indiscriminately on real openings.
    """
    from scipy.sparse import coo_matrix,diags
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import spsolve
    from scipy.spatial import Delaunay
    if not .002<=radius_m<=.04 or not .0002<=spacing_m<=.002:raise ValueError('Invalid local radius/resolution')
    xyz=np.asarray(mesh.vertices,float);faces=np.asarray(mesh.faces,int)
    signature=surface_signature(xyz,faces)
    vertices,inverse=np.unique(xyz,axis=0,return_inverse=True);tri=inverse[faces]
    edges=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
    distance=np.linalg.norm(vertices[edges[:,0]]-vertices[edges[:,1]],axis=1)
    graph=coo_matrix((np.r_[distance,distance],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(vertices),)*2).tocsr()
    seed=np.asarray(seed_xyz,float)
    if seed.shape!=(3,) or not np.isfinite(seed).all():raise ValueError('Invalid local seed')
    seed_id=int(np.argmin(np.linalg.norm(vertices-seed,axis=1)))
    geodesic=dijkstra(graph,directed=False,indices=seed_id,limit=radius_m*1.2)
    selected=geodesic[tri].mean(axis=1)<radius_m
    selection_audit={}
    if mask_records:selected,selection_audit=_semantic_patch(tri,vertices,selected,mask_records)
    if not 16<=selected.sum()<len(tri)*.25:raise ValueError('Surface edit must be a bounded local patch')
    part=tri[selected];oriented=np.concatenate([part[:,[0,1]],part[:,[1,2]],part[:,[2,0]]])
    edge_set,ids,counts=np.unique(np.sort(oriented,axis=1),axis=0,return_index=True,return_counts=True)
    boundary=oriented[ids[counts==1]]
    nodes,degrees=np.unique(boundary,return_counts=True)
    if not len(boundary) or (degrees!=2).any() or len(np.unique(boundary[:,0]))!=len(boundary):raise ValueError('Boundary is not a simple oriented loop')
    following=dict(boundary.tolist());loop=[int(boundary[0,0])]
    for _ in range(len(boundary)-1):loop.append(following[loop[-1]])
    if len(set(loop))!=len(boundary) or following[loop[-1]]!=loop[0]:raise ValueError('Selected patch has multiple boundary loops')
    euler=len(np.unique(part))-len(edge_set)+len(part)
    if (euler!=1 or (counts>2).any()) and not replace_topology:raise ValueError('Non-disk/nonmanifold interior needs explicit topology replacement')
    lengths=np.linalg.norm(np.roll(vertices[loop],-1,axis=0)-vertices[loop],axis=1)
    angles=np.r_[0,np.cumsum(lengths[:-1])]/lengths.sum()*2*np.pi
    rim=np.c_[np.cos(angles),np.sin(angles)]
    area=np.linalg.norm(np.cross(vertices[part[:,1]]-vertices[part[:,0]],vertices[part[:,2]]-vertices[part[:,0]]),axis=1).sum()/2
    step=spacing_m/np.sqrt(area/np.pi)
    grid=np.mgrid[-1:1:step,-1:1:step].reshape(2,-1).T;grid=grid[np.linalg.norm(grid,axis=1)<1-step]
    uv=np.r_[rim,grid]
    if len(uv)>20000:raise ValueError('Local patch exceeds vertex budget')
    new_faces=Delaunay(uv).simplices
    all_edges=np.sort(np.concatenate([new_faces[:,[0,1]],new_faces[:,[1,2]],new_faces[:,[2,0]]]),axis=1)
    edge,count=np.unique(all_edges,axis=0,return_counts=True)
    if {tuple(e) for e in edge[count==1]}!={tuple(sorted((i,(i+1)%len(rim)))) for i in range(len(rim))}:
        raise ValueError('Triangulation did not preserve every original boundary edge')
    # Solve a smooth membrane INSIDE the new disk. The old interior is not
    # flattened or smoothed in place: its handles/fragmentary triangles go away.
    adj=coo_matrix((np.ones(2*len(edge)),(np.r_[edge[:,0],edge[:,1]],np.r_[edge[:,1],edge[:,0]])),shape=(len(uv),)*2).tocsr()
    lap=diags(np.asarray(adj.sum(axis=1)).ravel())-adj
    rest=np.zeros((len(uv),3));rest[:len(rim)]=vertices[loop]
    rest[len(rim):]=spsolve(lap[len(rim):,len(rim):],-(lap[len(rim):,:len(rim)]@rest[:len(rim)]))
    weights=np.clip((1-np.linalg.norm(uv,axis=1))/.2,0,1);weights=weights*weights*(3-2*weights);weights[:len(rim)]=0
    if mask_records:
        for record in mask_records:weights*=np.clip(semantic_distance(rest,[record])/2.,0,1)
        if not np.any(weights>0):raise ValueError('No semantic mask support for the proposed surface controls')
    return {'source_signature':np.array(signature),'removed_triangle_keys':triangle_keys(xyz,faces[selected]),
        'rest_vertices':rest,'faces':new_faces.astype(np.int64),'weights':weights,'boundary_count':np.array(len(rim)),
        'audit':{'source_triangles':len(faces),'removed_triangles':int(selected.sum()),'new_triangles':len(new_faces),
                 'old_patch_euler_characteristic':int(euler),'old_patch_nonmanifold_edges':int((counts>2).sum()),
                 'explicit_topology_replacement':bool(replace_topology),'boundary_vertices':len(rim),
                 'outside_triangles_unchanged':True,'new_boundary_vertices':False,
                 'semantic_mask_views':len(mask_records or []),'rest_is_inferred_membrane':True,
                 **selection_audit,
                 'radius_m':radius_m,'spacing_m':spacing_m,'GT_read':False,
                 'scope':'Declared local region, exact existing boundary and inferred smooth membrane. Not automatic semantic segmentation, a measured part surface or a hole-preservation guarantee.'}}


def part_coordinates(rest,weights,controls,max_displacement_m=.004):
    """Evaluate named ellipsoidal controls from immutable rest coordinates.

    Later controls blend over earlier ones (e.g. a cap over a pad). Controls
    are explicitly inferred geometry; this does not discover semantic parts.
    """
    rest=np.asarray(rest,float);weights=np.asarray(weights,float)
    if rest.ndim!=2 or rest.shape[1]!=3 or weights.shape!=(len(rest),):raise ValueError('Invalid part arrays')
    if not np.isfinite(rest).all() or not np.isfinite(weights).all() or (weights<0).any() or (weights>1).any():raise ValueError('Invalid part coordinates/weights')
    if not 0<max_displacement_m<=.01 or len(controls)>8:raise ValueError('Invalid displacement/control budget')
    result=rest.copy();names=[]
    for control in controls:
        name=control['name'];center=np.asarray(control['center_object_m'],float);r=np.asarray(control['radii_m'],float);rot=np.asarray(control['rotation_part_to_object'],float)
        if not isinstance(name,str) or not name or name in names:raise ValueError('Use unique named component controls')
        names.append(name)
        if center.shape!=(3,) or r.shape!=(3,) or rot.shape!=(3,3) or not np.isfinite(np.r_[center,r,rot.ravel()]).all() or np.any(r<=.0001) or np.any(r>.05):raise ValueError('Invalid component parameters')
        if not np.allclose(rot.T@rot,np.eye(3),atol=1e-5) or np.linalg.det(rot)<.999:raise ValueError('Invalid component orientation')
        n=rot[:,int(np.argmin(r))];inverse=rot@np.diag(r**-2)@rot.T;delta=rest-center
        a=n@inverse@n;b=delta@inverse@n;q=np.einsum('ij,ij->i',delta@inverse,delta)
        closest=q-b*b/a;valid=closest<1
        t=np.zeros(len(rest));t[valid]=(-b[valid]+np.sqrt(np.maximum(0,b[valid]**2-a*(q[valid]-1))))/a
        alpha=np.clip((1-closest)/.2,0,1);alpha=weights*alpha*alpha*(3-2*alpha)
        result=result*(1-alpha[:,None])+(rest+t[:,None]*n)*alpha[:,None]
    distance=np.linalg.norm(result-rest,axis=1)
    if distance.max(initial=0)>max_displacement_m:raise ValueError('Part controls exceed the declared displacement bound')
    return result,{'controls':names,'max_displacement_m':float(distance.max(initial=0)),'boundary_unchanged':bool(np.array_equal(result[weights==0],rest[weights==0])),
                  'scope':'Explicit component shape priors evaluated from stored rest coordinates; not a geometry quality certificate.'}
