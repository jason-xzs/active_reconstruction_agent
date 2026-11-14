"""Metric solid helpers for generated Blender programs; no reference data.

These execute explicit geometric hypotheses. They do not infer object shape,
hole depth, dimensions or hidden geometry from an asset name.
"""
import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.geometry import intersect_line_line_2d


def _number(value):
    value=float(value)
    if not math.isfinite(value) or abs(value)>2:raise ValueError('Expected finite metre coordinates within +/-2 m')
    return value


def _closed_volume(obj):
    if obj.type!='MESH':raise ValueError('Solid operation requires a mesh')
    bm=bmesh.new()
    try:
        bm.from_mesh(obj.data)
        if not len(bm.faces) or any(not edge.is_manifold for edge in bm.edges):
            raise ValueError('Solid operation requires a closed manifold surface')
        bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.normal_update()
        if bm.calc_volume(signed=True)<0:bmesh.ops.reverse_faces(bm,faces=list(bm.faces))
        volume=abs(bm.calc_volume(signed=True)*obj.matrix_world.to_3x3().determinant())
        if volume<1e-12:raise ValueError('Solid volume is zero or too small')
        bm.to_mesh(obj.data);obj.data.update()
        return volume
    finally:bm.free()


def solid_prism(name,outline_xy,z_min,z_max):
    """Extrude a simple 2D polygon; either winding is normalized outward."""
    z_min,z_max=_number(z_min),_number(z_max)
    if z_max-z_min<=1e-6:raise ValueError('Prism needs z_max > z_min by more than 1 micrometre')
    poly=[(_number(p[0]),_number(p[1])) for p in outline_xy]
    if len(poly)<3 or len(poly)>128 or len(set(poly))!=len(poly):raise ValueError('Use 3..128 distinct polygon vertices')
    n=len(poly)
    for i in range(n):
        for j in range(i+1,n):
            if j in (i,(i+1)%n) or i==(j+1)%n:continue
            if intersect_line_line_2d(Vector(poly[i]),Vector(poly[(i+1)%n]),Vector(poly[j]),Vector(poly[(j+1)%n])) is not None:
                raise ValueError('Prism polygon self-intersects')
    area=sum(poly[i][0]*poly[(i+1)%n][1]-poly[(i+1)%n][0]*poly[i][1] for i in range(n))
    if abs(area)<1e-10:raise ValueError('Prism polygon has negligible area')
    if area<0:poly.reverse()
    vertices=[(x,y,z_min) for x,y in poly]+[(x,y,z_max) for x,y in poly]
    faces=[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]
    faces.extend((i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n))
    mesh=bpy.data.meshes.new(str(name)+'_mesh');mesh.from_pydata(vertices,[],faces);mesh.update()
    obj=bpy.data.objects.new(str(name),mesh);bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.update();_closed_volume(obj)
    return obj


def solid_box(name,lower_xyz,upper_xyz):
    lo=[_number(v) for v in lower_xyz];hi=[_number(v) for v in upper_xyz]
    if len(lo)!=3 or len(hi)!=3 or any(b-a<=1e-6 for a,b in zip(lo,hi)):raise ValueError('Box needs ordered 3D bounds')
    return solid_prism(name,[(lo[0],lo[1]),(hi[0],lo[1]),(hi[0],hi[1]),(lo[0],hi[1])],lo[2],hi[2])


def solid_shading(obj, angle_deg=40.):
    """Split hard-edge normals without altering vertices, faces or materials.

    Uniform smoothing of Boolean-cut cylinders bends planar cap normals across
    the rim and can make a correct circular bore look pinched or filled.
    """
    angle=float(angle_deg)
    if obj.type!='MESH' or not math.isfinite(angle) or not 0<angle<180:
        raise ValueError('Expected a mesh and a finite crease angle in (0,180)')
    obj.data.set_sharp_from_angle(angle=math.radians(angle))
    obj.data.update()
    return obj


def solid_cylinder(name,axis,radius,axial_min,axial_max,center_uv=(0,0),segments=64):
    """Cylinder specified by endpoints, not a guessed center/depth sign.

    center_uv follows X:(Y,Z), Y:(X,Z), Z:(X,Y).
    """
    axis=str(axis).upper();radius=_number(radius);a=_number(axial_min);b=_number(axial_max)
    uv=[_number(v) for v in center_uv]
    if axis not in ('X','Y','Z') or len(uv)!=2 or radius<=1e-6 or b-a<=1e-6:raise ValueError('Invalid cylinder dimensions or axis')
    # Low-sided regular prisms are valid solids: hexagonal bolt heads are a
    # common mechanical primitive. Keep the closed-volume check below.
    if type(segments) is not int or not 3<=segments<=256:raise ValueError('Cylinder segments must be 3..256 (6 for a hexagonal prism)')
    index='XYZ'.index(axis);location=[];remaining=iter(uv)
    for i in range(3):location.append((a+b)/2 if i==index else next(remaining))
    bpy.ops.mesh.primitive_cylinder_add(vertices=segments,radius=radius,depth=b-a,location=location)
    obj=bpy.context.object;obj.name=str(name);direction=Vector([int(i==index) for i in range(3)])
    obj.rotation_mode='QUATERNION';obj.rotation_quaternion=Vector((0,0,1)).rotation_difference(direction)
    bpy.context.view_layer.update();_closed_volume(obj);solid_shading(obj)
    return obj


class _BooleanNumericalError(ValueError):
    """Valid operands produced an invalid result in Blender's exact solver."""


def solid_boolean(target,cutter,operation='DIFFERENCE',remove_cutter=True):
    """Checked exact Boolean, with transactional Manifold retry on solver failure.

    The fallback uses the same operands and operation, never inferred filling.
    Property-split Manifold results stay with that backend for subsequent edits.
    """
    if target.get('last_solid_backend')=='manifold3d':
        return solid_boolean_manifold(target,cutter,operation,remove_cutter)
    try:
        return _solid_boolean_exact(target,cutter,operation,remove_cutter)
    except _BooleanNumericalError as error:
        # The exact solver's finally block restored both input meshes first.
        result=solid_boolean_manifold(target,cutter,operation,remove_cutter)
        result['last_exact_solver_failure']=str(error)
        return result


def _solid_boolean_exact(target,cutter,operation='DIFFERENCE',remove_cutter=True):
    """Commit a checked Boolean atomically; failed edits preserve both inputs."""
    if operation not in ('DIFFERENCE','UNION','INTERSECT'):raise ValueError('Unknown Boolean operation')
    if target is cutter:raise ValueError('A solid cannot be its own cutter')
    if any(obj.type!='MESH' or len(obj.modifiers) for obj in (target,cutter)):
        raise ValueError('Checked Boolean requires meshes with modifiers explicitly applied first')
    original_target,original_cutter=target.data,cutter.data
    target.data=original_target.copy();cutter.data=original_cutter.copy()
    modifier_name=None;committed=False
    try:
        bpy.context.view_layer.update();before=_closed_volume(target);cutter_volume=_closed_volume(cutter)
        bounds=[]
        for obj in (target,cutter):
            xyz=[obj.matrix_world@Vector(p) for p in obj.bound_box]
            bounds.append(([min(v[i] for v in xyz) for i in range(3)],[max(v[i] for v in xyz) for i in range(3)]))
        overlap=[min(bounds[0][1][i],bounds[1][1][i])-max(bounds[0][0][i],bounds[1][0][i]) for i in range(3)]
        if min(overlap)<-1e-8 or (operation!='UNION' and min(overlap)<=1e-8):
            raise ValueError('Cutter does not overlap the solid interior; check explicit endpoint bounds')
        bpy.ops.object.select_all(action='DESELECT');target.select_set(True);bpy.context.view_layer.objects.active=target
        modifier=target.modifiers.new('Checked_'+operation,'BOOLEAN');modifier_name=modifier.name
        modifier.operation=operation;modifier.solver='EXACT';modifier.object=cutter
        bpy.ops.object.modifier_apply(modifier=modifier_name);bpy.context.view_layer.update()
        try:after=_closed_volume(target)
        except ValueError as error:raise _BooleanNumericalError(str(error)) from error
        tolerance=max(before,cutter_volume)*1e-6
        lower,upper={'UNION':(max(before,cutter_volume),before+cutter_volume),
            'INTERSECT':(0.,min(before,cutter_volume)),
            'DIFFERENCE':(max(0.,before-cutter_volume),before)}[operation]
        if not math.isfinite(after) or not lower-tolerance<=after<=upper+tolerance:
            raise _BooleanNumericalError('Boolean violated volume bounds; inputs restored')
        if operation=='DIFFERENCE' and after>=before*(1-1e-8):
            raise _BooleanNumericalError('Boolean removed no measurable volume; inspect cutter endpoints and face winding')
        committed=True
    finally:
        if modifier_name and target.modifiers.get(modifier_name):target.modifiers.remove(target.modifiers[modifier_name])
        temporary_cutter=cutter.data;cutter.data=original_cutter
        if not temporary_cutter.users:bpy.data.meshes.remove(temporary_cutter)
        if not committed:
            failed_mesh=target.data;target.data=original_target
            if not failed_mesh.users:bpy.data.meshes.remove(failed_mesh)
        elif not original_target.users and not original_target.use_fake_user:
            bpy.data.meshes.remove(original_target)
        bpy.context.view_layer.update()
    if remove_cutter:bpy.data.objects.remove(cutter,do_unlink=True)
    target['last_solid_operation']=operation;target['last_solid_backend']='blender_exact'
    target['last_volume_before_m3']=before;target['last_volume_after_m3']=after
    return target


def scene_geometry_signature():
    """World-space evaluated triangle geometry, invariant to names/materials."""
    import hashlib,numpy as np
    bpy.context.view_layer.update();graph=bpy.context.evaluated_depsgraph_get();parts=[]
    for obj in bpy.context.scene.objects:
        if obj.type!='MESH':continue
        evaluated=obj.evaluated_get(graph);mesh=evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            if not mesh.loop_triangles:continue
            vertices=np.array([evaluated.matrix_world@v.co for v in mesh.vertices])
            if not np.isfinite(vertices).all():raise ValueError('Nonfinite evaluated geometry')
            parts.append(np.rint(vertices[np.array([t.vertices[:] for t in mesh.loop_triangles])]*1e6).astype('<i8'))
        finally:evaluated.to_mesh_clear()
    if not parts:return None
    triangles=np.concatenate(parts)
    order=np.lexsort((triangles[:,:,2],triangles[:,:,1],triangles[:,:,0]),axis=1)
    triangles=np.take_along_axis(triangles,order[:,:,None],axis=1).reshape(-1,9)
    return hashlib.sha256(triangles[np.lexsort(triangles.T[::-1])].tobytes()).hexdigest()


def solid_boolean_manifold(target,cutter,operation='DIFFERENCE',remove_cutter=True,numerical_tolerance_m=1e-7,
                           _replacement=None,_max_removed_fraction=.1):
    """Property-aware solid edit, avoiding destructive coordinate-only welding.

    Manifold stitches directed open edges from per-corner input. UV/material
    seams remain properties, instead of becoming nonmanifold geometry through
    a global merge. No mesh-repair or target-shape inference is performed.
    """
    import sys,os,numpy as np
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from project_paths import WORKSPACE
    dependency=Path(os.getenv('GEOMETRY_DEPS',str(WORKSPACE/'omnisugar/software/geometry-deps')))
    if dependency.is_dir() and str(dependency) not in sys.path:sys.path.insert(0,str(dependency))
    import manifold3d as mf
    tolerance=_number(numerical_tolerance_m)
    if not 1e-8<=tolerance<=1e-5:raise ValueError('Numerical tolerance must be between 0.01 and 10 micrometres')
    if target is cutter or operation not in ('UNION','DIFFERENCE','INTERSECT'):raise ValueError('Invalid solid operation')
    operands=(target,cutter) if _replacement is None else (target,cutter,_replacement)
    if any(o.type!='MESH' or o.modifiers for o in operands):raise ValueError('Apply mesh modifiers before the solid edit')
    materials=[]
    patch_attributes=sorted({a.name for obj in operands for a in obj.data.attributes
        if a.name.startswith('ColorPatch_') and a.data_type=='FLOAT' and a.domain=='POINT'})
    for obj in operands:
        if len(obj.data.uv_layers)>1 or obj.data.shape_keys:
            raise ValueError('Solid edits currently preserve one UV layer and cannot preserve shape keys')
        supported={'position','sharp_face','sharp_edge','material_index','custom_normal'}|{u.name for u in obj.data.uv_layers}|set(patch_attributes)
        custom=[a.name for a in obj.data.attributes if not a.name.startswith('.') and a.name not in supported]
        if custom or obj.vertex_groups:
            raise ValueError('Topology edit cannot silently discard custom attributes or vertex groups: '+str(custom))
        for material in obj.data.materials:
            if material not in materials:materials.append(material)
    if materials and (any(m is None for m in materials) or any(not o.data.materials for o in operands)):
        raise ValueError('Assign explicit materials to both solids before a material-preserving Boolean')
    bpy.context.view_layer.update()
    original_material={}
    def native(obj):
        mesh=obj.data;mesh.calc_loop_triangles()
        xyz=np.array([obj.matrix_world@v.co for v in mesh.vertices])
        if not len(mesh.loop_triangles) or not np.isfinite(xyz).all():raise ValueError('Solid has no finite surface')
        faces=np.array([t.vertices[:] for t in mesh.loop_triangles]);loops=np.array([t.loops[:] for t in mesh.loop_triangles])
        uv=mesh.uv_layers.active
        tex=np.array([p.uv[:] for p in uv.data])[loops] if uv else np.zeros((*faces.shape,2))
        slots=np.array([materials.index(mesh.materials[mesh.polygons[t.polygon_index].material_index]) if materials else 0
            for t in mesh.loop_triangles])
        normals=np.array([n.vector[:] for n in mesh.corner_normals])[loops]
        normal_matrix=np.asarray(obj.matrix_world.to_3x3().inverted().transposed())
        normals=normals@normal_matrix.T;normals/=np.maximum(np.linalg.norm(normals,axis=2,keepdims=True),1e-12)
        # Material IDs are discrete provenance, not interpolated vertex data.
        # Interpolating an integer channel can create fractional IDs after
        # sequential cuts near coincident triangles.
        order=np.argsort(slots,kind='stable');sorted_slots=slots[order]
        unique,starts=np.unique(sorted_slots,return_index=True);base=mf.Manifold.reserve_ids(len(unique))
        ids=np.arange(base,base+len(unique),dtype=np.uint32)
        original_material.update({int(i):int(s) for i,s in zip(ids,unique)})
        channels=[xyz[faces],tex,normals]
        for name in patch_attributes:
            values=np.zeros(len(mesh.vertices),np.float32);attribute=mesh.attributes.get(name)
            if attribute:
                if attribute.data_type!='FLOAT' or attribute.domain!='POINT':raise ValueError('Incompatible material patch attribute')
                attribute.data.foreach_get('value',values)
            if not np.isfinite(values).all():raise ValueError('Nonfinite material patch attribute')
            channels.append(values[faces,None])
        properties=np.concatenate(channels,axis=2)[order].reshape(-1,8+len(patch_attributes))
        native_mesh=mf.Mesh64(np.ascontiguousarray(properties),np.arange(len(properties),dtype=np.uint64).reshape(-1,3),
            run_index=np.r_[starts*3,len(properties)].astype(np.uint64),run_original_id=ids)
        native_mesh.merge();solid=mf.Manifold(native_mesh)
        if solid.status()!=mf.Error.NoError or solid.volume()<=1e-12:raise ValueError('Input is not an oriented solid; no inferred hole filling is allowed')
        return solid
    left,right=native(target),native(cutter)
    before=float(left.volume());other=float(right.volume())
    solid=left+right if operation=='UNION' else left-right if operation=='DIFFERENCE' else left^right
    if solid.status()!=mf.Error.NoError or solid.is_empty():raise ValueError('Solid edit failed or produced an empty result')
    after=float(solid.volume());tol=max(before,other)*1e-6
    low,high={'UNION':(max(before,other),before+other),'DIFFERENCE':(max(0,before-other),before),'INTERSECT':(0,min(before,other))}[operation]
    if not low-tol<=after<=high+tol or operation=='DIFFERENCE' and after>=before*(1-1e-8):raise ValueError('Solid edit violated volume/change constraints')
    removed=before-after
    if _replacement is not None:
        if operation!='DIFFERENCE' or not 0<removed/before<=_max_removed_fraction:
            raise ValueError('Replacement exceeds the declared removed-volume bound')
        patch=native(_replacement)^right
        if patch.status()!=mf.Error.NoError or patch.is_empty():raise ValueError('Replacement does not intersect the editing region')
        # Keep all three operations in float64. Intermediate Blender meshes
        # quantize intersection vertices before the next cut and can collapse
        # narrow triangles along UV/material seams.
        solid=solid+patch
        if solid.status()!=mf.Error.NoError or solid.is_empty():raise ValueError('Replacement union failed')
        combined=float(solid.volume())
        if not max(after,float(patch.volume()))-tol<=combined<=after+float(patch.volume())+tol:
            raise ValueError('Replacement union violated volume bounds')
        after=combined
    # Check overlap before simplification, so numerical cleanup cannot turn a
    # no-op into a purported cut. Bound displacement before
    # Blender's float32 storage and audit the associated volume change.
    simplified=solid.simplify(tolerance)
    if abs(float(simplified.volume())-after)>max(tol,float(solid.surface_area())*tolerance):
        raise ValueError('Numerical simplification exceeded its volume bound')
    solid=simplified;after=float(solid.volume())
    # Two extra UV channels precede the normal channels. Manifold reverses
    # normals on subtraction faces when their location is declared.
    result=solid.to_mesh64(normal_idx=2);properties=np.asarray(result.vert_properties);faces=np.asarray(result.tri_verts,dtype=np.int64)
    slots=np.full(len(faces),-1,dtype=np.int32)
    for start,end,original_id in zip(result.run_index[:-1],result.run_index[1:],result.run_original_id):
        if original_id not in original_material:raise ValueError('Unknown material provenance after solid edit')
        slots[start//3:end//3]=original_material[original_id]
    if (slots<0).any():raise ValueError('Incomplete material provenance after solid edit')
    inverse=np.asarray(target.matrix_world.inverted())
    xyz=properties[:,:3]@inverse[:3,:3].T+inverse[:3,3]
    previous_mesh=target.data
    candidate=bpy.data.meshes.new(target.data.name+'_solid_edit');committed=False
    try:
        candidate.from_pydata(xyz.tolist(),[],faces.tolist());candidate.update()
        for material in materials:candidate.materials.append(material)
        uv=candidate.uv_layers.new(name=target.data.uv_layers.active.name if target.data.uv_layers.active else 'UVMap')
        uv.data.foreach_set('uv',properties[faces,:][:,:,3:5].astype(np.float32).ravel())
        if materials:candidate.polygons.foreach_set('material_index',slots)
        candidate.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
        normals=properties[:,5:8]@np.asarray(target.matrix_world.to_3x3())
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
        candidate.normals_split_custom_set_from_vertices(normals.tolist())
        for index,name in enumerate(patch_attributes):
            attribute=candidate.attributes.new(name=name,type='FLOAT',domain='POINT')
            attribute.data.foreach_set('value',properties[:,8+index].astype(np.float32))
        target.data=candidate;committed=True
    finally:
        if not committed:bpy.data.meshes.remove(candidate)
    if previous_mesh.users==0:bpy.data.meshes.remove(previous_mesh)
    if remove_cutter:bpy.data.objects.remove(cutter,do_unlink=True)
    target['last_solid_operation']=operation;target['last_solid_backend']='manifold3d'
    target['last_volume_before_m3']=before;target['last_volume_after_m3']=after
    target['last_operand_volume_m3']=other
    target['last_operand_effect_fraction']=abs(after-before)/other
    target['last_simplification_tolerance_m']=tolerance
    if _replacement is not None:target['last_replacement_removed_fraction']=removed/before
    return target


def solid_replace_region(target,region,replacement,name,max_removed_fraction=.1,numerical_tolerance_m=1e-7):
    """Atomic (target - region) union (replacement intersect region).

    Explicitly replaces an enclosing wrong surface, preserving per-corner
    material properties. Neither a smooth seam nor target accuracy is implied.
    """
    if len({o.as_pointer() for o in (target,region,replacement)})!=3:raise ValueError('Use distinct replacement solids')
    if not isinstance(name,str) or not name or not 0<max_removed_fraction<=.25:raise ValueError('Invalid bounded replacement')
    temporary=[];original=target.data
    try:
        for source in (target,region,replacement):
            obj=source.copy();obj.data=source.data;obj.name='_LocalReplacement_'+source.name
            bpy.context.collection.objects.link(obj);temporary.append(obj)
        body,cut,part=temporary
        solid_boolean_manifold(body,cut,'DIFFERENCE',remove_cutter=False,numerical_tolerance_m=numerical_tolerance_m,
                               _replacement=part,_max_removed_fraction=max_removed_fraction)
        before=float(body['last_volume_before_m3'])
        target.data=body.data
        target['last_replacement_name']=name;target['last_replacement_removed_fraction']=body['last_replacement_removed_fraction']
        target['last_replacement_volume_before_m3']=before
        target['last_replacement_volume_after_m3']=float(body['last_volume_after_m3'])
    finally:
        for obj in temporary:
            mesh=obj.data;bpy.data.objects.remove(obj,do_unlink=True)
            if mesh is not original and mesh.users==0:bpy.data.meshes.remove(mesh)
    bpy.data.objects.remove(region,do_unlink=True);bpy.data.objects.remove(replacement,do_unlink=True)
    return target


def cap_surface_boundaries(obj,center_xyz,radius_m,max_loop_diameter_m=.006,max_planarity_m=.00075):
    """Infer small local caps without reusing existing triangulation diagonals.

    Original faces/UV/materials stay intact. Caps receive a declared constant
    material prior; they are not recovered texture and need normal review.
    """
    import json,numpy as np
    from geometry.local_boundary_caps import propose_boundary_caps
    if obj.type!='MESH' or obj.modifiers or obj.data.shape_keys or obj.data.users!=1:
        raise ValueError('Local caps require an applied mesh without shape keys')
    if not np.allclose(obj.matrix_world.to_scale(),(1,1,1),atol=1e-6):
        raise ValueError('Apply scale before metric boundary repair')
    mesh=obj.data;mesh.calc_loop_triangles()
    v=np.array([p.co[:] for p in mesh.vertices]);f=np.array([t.vertices[:] for t in mesh.loop_triangles])
    caps,report=propose_boundary_caps(v,f,center_xyz,radius_m,max_loop_diameter_m,max_planarity_m)
    if not caps:raise ValueError('No bounded simple local cap: '+json.dumps(report))
    prior_colors=[m.diffuse_color[:3] for m in mesh.materials if m is not None]
    prior=np.median(prior_colors,axis=0) if prior_colors else np.array([.5,.5,.5])
    material=bpy.data.materials.new(obj.name+'_InferredCapPrior');material.use_nodes=True
    material.diffuse_color=(*prior,1);nodes=material.node_tree.nodes;nodes.clear()
    emission=nodes.new('ShaderNodeEmission');emission.inputs['Color'].default_value=(*prior,1)
    output=nodes.new('ShaderNodeOutputMaterial');material.node_tree.links.new(emission.outputs[0],output.inputs['Surface'])
    mesh.materials.append(material);slot=len(mesh.materials)-1
    bm=bmesh.new()
    try:
        bm.from_mesh(mesh);bm.verts.ensure_lookup_table();original=list(bm.verts)
        for cap in caps:
            ids=cap['boundary_vertex_indices']
            if 'local_faces' in cap:
                local=[original[i] for i in ids]+[bm.verts.new(p) for p in cap['added_vertices']]
                triangles=[tuple(local[i] for i in tri) for tri in cap['local_faces']]
            else:
                middle=bm.verts.new(cap['center_xyz'])
                triangles=[(original[ids[(i+1)%len(ids)]],original[start],middle) for i,start in enumerate(ids)]
            for tri in triangles:
                face=bm.faces.new(tri)
                face.material_index=slot;face.smooth=True
        bm.normal_update();bm.to_mesh(mesh);mesh.update()
    finally:bm.free()
    obj['inferred_boundary_caps']=json.dumps(report)
    return report


def remesh_surface(obj,voxel_m=.0002,max_sample_distance_m=.0004,max_volume_change_fraction=.02):
    """Explicit voxel topology repair with UV/material transfer and rollback.

    Changes the ENTIRE selected object, not just an inferred semantic part.
    Thin features below the voxel scale may disappear. The distance audit is
    bidirectional at vertices, not a complete Hausdorff or accuracy guarantee.
    """
    import json,numpy as np
    from mathutils.bvhtree import BVHTree
    voxel=_number(voxel_m);limit=_number(max_sample_distance_m)
    if not .00005<=voxel<=.001 or not voxel<=limit<=.002 or not 0<max_volume_change_fraction<=.05:
        raise ValueError('Invalid bounded remesh resolution/distance/volume')
    if obj.type!='MESH' or obj.modifiers or obj.vertex_groups or obj.data.shape_keys or len(obj.data.uv_layers)>1:
        raise ValueError('Remeshing requires an applied mesh without groups, shape keys or multiple UV layers')
    allowed={'position','sharp_face','sharp_edge','material_index','custom_normal'}|{u.name for u in obj.data.uv_layers}
    if any(not a.name.startswith('.') and a.name not in allowed for a in obj.data.attributes):
        raise ValueError('Remeshing cannot silently discard custom attributes')
    if not np.allclose(obj.matrix_world.to_scale(),(1,1,1),atol=1e-6):
        raise ValueError('Apply scale before metric voxel remeshing')
    old=obj.data;candidate=obj.copy();candidate.data=old.copy()
    bpy.context.collection.objects.link(candidate);committed=False;old_active=bpy.context.view_layer.objects.active
    def info(mesh):
        mesh.calc_loop_triangles();v=np.array([p.co[:] for p in mesh.vertices]);f=np.array([t.vertices[:] for t in mesh.loop_triangles])
        u,iv=np.unique(v,axis=0,return_inverse=True);ff=iv[f]
        edges=np.sort(np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]),axis=1)
        _,counts=np.unique(edges,axis=0,return_counts=True)
        cross=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
        volume=abs(float(np.einsum('ij,ij->',v[f[:,0]],cross)/6))
        return v,f,volume,{'boundary':int((counts==1).sum()),'nonmanifold':int((counts>2).sum()),'degenerate':int((np.linalg.norm(cross,axis=1)<2e-14).sum())}
    try:
        before,faces,volume,defects=info(old)
        if volume<=1e-12:raise ValueError('Voxel repair requires a nonempty oriented volume')
        if np.prod(np.ceil(np.ptp(before,axis=0)/voxel)+5)>100_000_000:raise ValueError('Voxel repair exceeds the bounded grid budget')
        source_tree=BVHTree.FromPolygons(before.tolist(),faces.tolist(),all_triangles=True)
        bpy.context.view_layer.objects.active=candidate
        mod=candidate.modifiers.new('Bounded topology repair','REMESH');mod.mode='VOXEL';mod.voxel_size=voxel
        mod.use_smooth_shade=True;mod.use_remove_disconnected=False
        bpy.ops.object.modifier_apply(modifier=mod.name)
        # OpenVDB can leave zero-length grid intersections at tangencies.
        # Clean geometry before transferring corner attributes; never weld
        # an already textured UV seam. All bounds are checked afterward.
        bm=bmesh.new()
        try:
            bm.from_mesh(candidate.data);bmesh.ops.dissolve_degenerate(bm,edges=list(bm.edges),dist=1e-7)
            bm.to_mesh(candidate.data);candidate.data.update()
        finally:bm.free()
        after,new_faces,new_volume,new_defects=info(candidate.data)
        if any(new_defects[k]>defects[k] for k in defects):raise ValueError('Remesh introduced numerical surface defects: '+json.dumps({'before':defects,'after':new_defects}))
        if abs(new_volume-volume)/volume>max_volume_change_fraction:raise ValueError('Remesh exceeded volume-change bound')
        candidate_tree=BVHTree.FromPolygons(after.tolist(),new_faces.tolist(),all_triangles=True)
        distances=[]
        for vertices,tree in ((before,candidate_tree),(after,source_tree)):
            maximum=0.
            for point in vertices:
                hit=tree.find_nearest(point)
                if hit[0] is None:raise ValueError('Remesh lost a sampled surface')
                maximum=max(maximum,hit[3])
            distances.append(maximum)
        if max(distances)>limit:raise ValueError('Remesh exceeded sampled surface-distance bound: '+json.dumps({'limit_m':limit,'bidirectional_vertex_max_m':distances}))
        # UVs are corner data. Blender interpolates them on the nearest source
        # polygon, rather than averaging unrelated islands at welded vertices.
        if old.uv_layers:
            for existing in list(candidate.data.uv_layers):candidate.data.uv_layers.remove(existing)
            layer=candidate.data.uv_layers.new(name=old.uv_layers.active.name)
            transfer=candidate.modifiers.new('Transfer original UV','DATA_TRANSFER');transfer.object=obj
            transfer.use_loop_data=True;transfer.data_types_loops={'UV'};transfer.loop_mapping='POLYINTERP_NEAREST'
            bpy.ops.object.modifier_apply(modifier=transfer.name)
        candidate.data.materials.clear()
        for material in old.materials:candidate.data.materials.append(material)
        for polygon in candidate.data.polygons:
            hit=source_tree.find_nearest(polygon.center)
            polygon.material_index=old.polygons[old.loop_triangles[hit[2]].polygon_index].material_index
        report={'voxel_m':voxel,'vertices_before':len(before),'vertices_after':len(after),
                'vertex_distance_max_m_before_to_after':distances[0],'vertex_distance_max_m_after_to_before':distances[1],
                'volume_change_fraction':abs(new_volume-volume)/volume,'defects_before':defects,'defects_after':new_defects,
                'scope':'Whole selected object voxel repair, nearest-surface UV/material transfer. Vertex-distance audit only; not an accuracy or thin-feature preservation certificate.'}
        obj.data=candidate.data;committed=True
        obj['last_remesh_report']=json.dumps(report)
        return report
    finally:
        mesh=candidate.data;bpy.data.objects.remove(candidate,do_unlink=True)
        if not committed and mesh.users==0:bpy.data.meshes.remove(mesh)
        if committed and old.users==0:bpy.data.meshes.remove(old)
        bpy.context.view_layer.objects.active=old_active


def surface_partition_block_reason(obj):
    """Shared eligibility for snapshot planning and the actual edit."""
    import numpy as np
    if obj.type!='MESH' or obj.modifiers or obj.vertex_groups or obj.data.shape_keys:
        return 'Use an applied mesh without modifiers, groups or shape keys for surface partitioning'
    if not np.allclose(np.asarray(obj.matrix_world),np.eye(4),atol=1e-8,rtol=0):
        return 'Apply object transforms and render again before a metric surface plan'
    allowed={'position','sharp_face','sharp_edge','material_index','custom_normal'}|{u.name for u in obj.data.uv_layers}
    if any(not a.name.startswith('.') and a.name not in allowed for a in obj.data.attributes):
        return 'Surface partition cannot discard custom attributes; use edit_surface_part for an existing named patch'
    return None


def editable_geometry_snapshot(meshes):
    """Capture raw per-object geometry BEFORE disposable material/export baking."""
    import numpy as np,sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from geometry.local_surface import surface_signature
    arrays={};rows=[]
    for index,obj in enumerate(sorted(meshes,key=lambda item:item.name)):
        obj.data.calc_loop_triangles();prefix='object_'+str(index)
        xyz=np.array([v.co[:] for v in obj.data.vertices],dtype=np.float64).reshape(-1,3)
        faces=np.array([t.vertices[:] for t in obj.data.loop_triangles],dtype=np.int64).reshape(-1,3)
        arrays[prefix+'_vertices']=xyz;arrays[prefix+'_faces']=faces
        rows.append({'name':obj.name,'array_prefix':prefix,'surface_signature':surface_signature(xyz,faces),
            'vertices':len(xyz),'triangles':len(faces),'matrix_world':[list(r) for r in obj.matrix_world],
            'partition_block_reason':surface_partition_block_reason(obj)})
    return arrays,rows


def split_existing_faces(obj, face_indices, name):
    """Separate exactly these polygon IDs, independent of stale selections."""
    import bmesh
    reason=surface_partition_block_reason(obj)
    if reason:raise ValueError(reason)
    if not isinstance(name,str) or not name or bpy.data.objects.get(name):
        raise ValueError('Use a new unique component name')
    ids=list(face_indices)
    if (not ids or any(type(i) is not int for i in ids) or len(set(ids))!=len(ids)
            or min(ids)<0 or max(ids)>=len(obj.data.polygons) or len(ids)>=len(obj.data.polygons)):
        raise ValueError('Face IDs must select a nonempty proper subset of the current polygons')
    selected=set(ids);total=len(obj.data.polygons);old=obj.data
    meshes=[];part=None;committed=False
    try:
        for take_selected in (False,True):
            mesh=old.copy();meshes.append(mesh);bm=bmesh.new()
            try:
                bm.from_mesh(mesh);bm.faces.ensure_lookup_table()
                unwanted=[f for i,f in enumerate(bm.faces) if (i in selected)!=take_selected]
                bmesh.ops.delete(bm,geom=unwanted,context='FACES')
                bm.to_mesh(mesh);mesh.update()
            finally:bm.free()
        if len(meshes[0].polygons)!=total-len(ids) or len(meshes[1].polygons)!=len(ids):
            raise ValueError('Exact requested face membership was not preserved')
        part=obj.copy();part.data=meshes[1];part.name=name
        for collection in obj.users_collection:collection.objects.link(part)
        part['partition_source']=obj.name
        part['partition_selected_polygon_count']=len(ids)
        part['partition_membership_verified']=False
        obj.data=meshes[0];committed=True
        return part
    finally:
        if not committed:
            if part:bpy.data.objects.remove(part,do_unlink=True)
            for mesh in meshes:
                if mesh.users==0:bpy.data.meshes.remove(mesh)
        elif old.users==0:bpy.data.meshes.remove(old)


def surface_part_from_plan(obj,plan_path,name):
    """Excise a checked disk and create a named, boundary-matched surface part.

    The body and part are open separately; their combined surface is what the
    geometry guard evaluates. Never feed the open body alone into a solid CSG.
    """
    import numpy as np,sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from geometry.local_surface import surface_signature,triangle_keys
    reason=surface_partition_block_reason(obj)
    if reason:raise ValueError(reason)
    if not isinstance(name,str) or not name or bpy.data.objects.get(name):raise ValueError('Use a new unique part name; edit an existing part with edit_surface_part')
    old=obj.data
    with np.load(plan_path,allow_pickle=False) as archive:plan={key:archive[key] for key in archive.files}
    if 'object_name' in plan and str(plan['object_name'])!=obj.name:raise ValueError('Surface plan belongs to a different named object')
    old.calc_loop_triangles()
    xyz=np.array([v.co[:] for v in old.vertices]);faces=np.array([t.vertices[:] for t in old.loop_triangles]);loops=np.array([t.loops[:] for t in old.loop_triangles])
    if surface_signature(xyz,faces)!=str(plan['source_signature']):raise ValueError('Surface plan belongs to a different mesh checkpoint')
    keys=triangle_keys(xyz,faces);removed=plan['removed_triangle_keys'];dtype=np.dtype((np.void,keys.dtype.itemsize*9))
    selected=np.isin(keys.view(dtype).ravel(),removed.view(dtype).ravel())
    if selected.sum()!=len(removed):raise ValueError('Surface plan has ambiguous excision triangles')
    points=np.asarray(plan['rest_vertices'],float);triangles=np.asarray(plan['faces'],int);weights=np.asarray(plan['weights'],float)
    if not np.isfinite(points).all() or weights.shape!=(len(points),) or triangles.min()<0 or triangles.max()>=len(points):raise ValueError('Invalid surface plan arrays')
    body=bpy.data.meshes.new(old.name+'_partition');patch=bpy.data.meshes.new(name+'_surface');part=None;committed=False
    try:
        used,inverse=np.unique(faces[~selected],return_inverse=True)
        body.from_pydata(xyz[used].tolist(),[],inverse.reshape(-1,3).tolist());body.update()
        for material in old.materials:body.materials.append(material)
        slots=np.array([old.polygons[t.polygon_index].material_index for t in old.loop_triangles]);body.polygons.foreach_set('material_index',slots[~selected])
        smooth=np.array([old.polygons[t.polygon_index].use_smooth for t in old.loop_triangles],bool)
        body.polygons.foreach_set('use_smooth',smooth[~selected])
        for layer in old.uv_layers:
            uv=body.uv_layers.new(name=layer.name);values=np.array([p.uv[:] for p in layer.data])[loops[~selected]]
            uv.data.foreach_set('uv',values.astype(np.float32).ravel());uv.active_render=layer.active_render
        normals=np.array([n.vector[:] for n in old.corner_normals])[loops[~selected]]
        body.normals_split_custom_set(normals.reshape(-1,3).tolist())
        patch.from_pydata(points.tolist(),[],triangles.tolist());patch.update()
        patch.polygons.foreach_set('use_smooth',np.ones(len(patch.polygons),bool))
        rest=patch.attributes.new(name='SurfacePartRest',type='FLOAT_VECTOR',domain='POINT');rest.data.foreach_set('vector',points.astype(np.float32).ravel())
        weight=patch.attributes.new(name='SurfacePartWeight',type='FLOAT',domain='POINT');weight.data.foreach_set('value',weights.astype(np.float32))
        part=bpy.data.objects.new(name,patch);bpy.context.collection.objects.link(part)
        part['surface_part_source']=obj.name;part['surface_part_source_signature']=str(plan['source_signature'])
        part['surface_part_boundary_count']=int(plan['boundary_count']);part['surface_part_scope']='Named editable surface with fixed shared boundary; shape controls are inferred.'
        obj.data=body;committed=True
        return part
    finally:
        if not committed:
            if part:bpy.data.objects.remove(part,do_unlink=True)
            bpy.data.meshes.remove(body);bpy.data.meshes.remove(patch)
        elif old.users==0:bpy.data.meshes.remove(old)


def apply_rgb_patch_plan(obj,plan_path):
    """Atomic vertex update for an accepted, current named RGB warp plan."""
    import numpy as np,sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from geometry.local_surface import surface_signature
    reason=surface_partition_block_reason(obj)
    if reason:raise ValueError(reason)
    with np.load(plan_path,allow_pickle=False) as archive:plan={k:archive[k] for k in archive.files}
    if not bool(plan.get('rgb_hypothesis_accepted',False)) or str(plan.get('object_name',''))!=obj.name:
        raise ValueError('RGB patch plan is rejected or belongs to a different object')
    old=obj.data;old.calc_loop_triangles()
    vertices=np.array([v.co[:] for v in old.vertices]);faces=np.array([t.vertices[:] for t in old.loop_triangles])
    if surface_signature(vertices,faces)!=str(plan['source_signature']):raise ValueError('RGB patch plan is stale')
    if 'observation_signature' in plan:
        import json
        from policy.verification_evidence import observation_signature
        calibration_path=Path(str(plan['calibration_path']))
        calibration=json.loads(calibration_path.read_text())
        if observation_signature(calibration_path.parent.parent,calibration)!=str(plan['observation_signature']):
            raise ValueError('RGB patch observations changed after fitting')
    updated=np.asarray(plan['updated_vertices'],float)
    if updated.shape!=vertices.shape or not np.isfinite(updated).all() or np.linalg.norm(updated-vertices,axis=1).max(initial=0)>.008:
        raise ValueError('Invalid bounded RGB vertex update')
    def degenerate(points):
        tri=points[faces];return (np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)<2e-14)
    if np.any(degenerate(updated)&~degenerate(vertices)):raise ValueError('RGB patch introduced collapsed triangles')
    new=old.copy();committed=False
    try:
        new.vertices.foreach_set('co',updated.astype(np.float32).ravel());new.update()
        if new.has_custom_normals:new.normals_split_custom_set(np.zeros((len(new.loops),3)).tolist())
        obj.data=new;committed=True
        obj['last_rgb_patch_scope']='Conditional acquired-RGB surface hypothesis; independent geometry/appearance review required.'
        return obj
    finally:
        if not committed:bpy.data.meshes.remove(new)
        elif old.users==0:bpy.data.meshes.remove(old)


def edit_surface_part(part,controls,max_displacement_m=.004):
    """Update explicit named controls from stored rest coordinates, not cumulatively."""
    import numpy as np,json,sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from geometry.local_surface import part_coordinates
    if part.type!='MESH' or not part.data.attributes.get('SurfacePartRest'):raise ValueError('Object is not a prepared editable surface part')
    mesh=part.data;rest=np.empty((len(mesh.vertices),3),np.float32);weights=np.empty(len(rest),np.float32)
    mesh.attributes['SurfacePartRest'].data.foreach_get('vector',rest.ravel());mesh.attributes['SurfacePartWeight'].data.foreach_get('value',weights)
    result,report=part_coordinates(rest,weights,controls,max_displacement_m);result=result.astype(np.float32)
    mesh.calc_loop_triangles();faces=np.array([t.vertices[:] for t in mesh.loop_triangles])
    def cross(v):return np.cross(v[faces[:,1]]-v[faces[:,0]],v[faces[:,2]]-v[faces[:,0]])
    before=cross(rest);after=cross(result)
    if (np.linalg.norm(after,axis=1)<2e-14).sum()>(np.linalg.norm(before,axis=1)<2e-14).sum():raise ValueError('Surface controls collapse triangles; no edit applied')
    if mesh.users>1:part.data=mesh.copy();mesh=part.data
    mesh.vertices.foreach_set('co',result.ravel());mesh.update()
    part['surface_part_controls']=json.dumps(controls,sort_keys=True)
    report['faces_rotated_over_90_degrees']=int((np.einsum('ij,ij->i',before,after)<0).sum())
    report['self_intersections_certified_absent']=False
    return report


def safe_displace(obj,coordinates,max_displacement_m=.002,preserve_open_boundaries=False):
    """Bound a local edit and retract vertices that collapse or invert faces."""
    import numpy as np
    mesh=obj.data;mesh.calc_loop_triangles()
    before=np.array([v.co[:] for v in mesh.vertices]);after=np.asarray(coordinates,dtype=float).copy()
    if after.shape!=before.shape or not np.isfinite(after).all():raise ValueError('Invalid proposed vertices')
    maximum=_number(max_displacement_m)
    if not 0<maximum<=.02:raise ValueError('Local displacement bound must be in (0, 20 mm]')
    delta=after-before;length=np.linalg.norm(delta,axis=1)
    after=before+delta*np.minimum(1,maximum/np.maximum(length,1e-15))[:,None]
    # Exported UV/normal seams can duplicate a geometric vertex. Independent
    # retraction would tear that seam open even when every face stays oriented.
    # Group only exactly coincident stored positions; never weld nearby surfaces.
    unique,inverse=np.unique(before.astype(np.float32),axis=0,return_inverse=True)
    faces=np.array([t.vertices[:] for t in mesh.loop_triangles],dtype=int)
    locked=np.empty(0,dtype=int)
    if preserve_open_boundaries:
        triangles=inverse[faces]
        edges=np.sort(np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]]]),axis=1)
        edges,counts=np.unique(edges,axis=0,return_counts=True)
        locked=np.flatnonzero(np.isin(inverse,np.unique(edges[counts!=2])))
        after[locked]=before[locked]
    low=np.full((len(unique),3),np.inf);high=np.full((len(unique),3),-np.inf)
    np.minimum.at(low,inverse,after);np.maximum.at(high,inverse,after)
    if np.any(np.linalg.norm(high-low,axis=1)>1e-10):
        raise ValueError('Local displacement separates coincident seam vertices; no edit applied')
    # Check the coordinates Blender will actually store, not only float64 math.
    after=after.astype(np.float32).astype(float)
    def normals(vertices):
        triangles=vertices[faces]
        return np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    old=normals(before);valid=np.linalg.norm(old,axis=1)>=2e-14;retracted=set()
    for _ in range(32):
        new=normals(after)
        bad=valid&((np.linalg.norm(new,axis=1)<2e-14)|((old*new).sum(1)<=0))
        if not bad.any():break
        groups=np.unique(inverse[faces[bad]])
        ids=np.flatnonzero(np.isin(inverse,groups));after[ids]=before[ids];retracted.update(map(int,ids))
    else:raise ValueError('Local surface edit cannot preserve nondegenerate face orientation')
    for vertex,co in zip(mesh.vertices,after):vertex.co=co
    mesh.update()
    return {'retracted_vertices':len(retracted),'maximum_displacement_m':float(np.linalg.norm(after-before,axis=1).max()),
        'open_boundary_vertices_locked':len(locked),
        'GT_read':False,'scope':'Local nondegenerate face orientation guard; not a self-intersection or shape-accuracy certificate'}


def shape_surface_patch(obj,name,center_xyz,normal_xyz,tangent_xyz,radii_uv,depth_interval_m,
                        height_m,max_displacement_m=.002):
    """Replace a local height profile in-place, preserving mesh/UV connectivity.

    Coordinates are object-local metres. This is an explicitly inferred smooth
    cap/dent, not a measured surface, retopology, or a way to open a through-gap.
    The named reference and selection persist so repeated edits do not accumulate.
    """
    import hashlib,json,numpy as np
    if obj.type!='MESH' or obj.modifiers:raise ValueError('Patch editing requires an applied mesh')
    if not isinstance(name,str) or not name or len(name)>32 or not name.replace('_','').isalnum():
        raise ValueError('Use a stable alphanumeric part name, at most 32 characters')
    bpy.context.view_layer.update()
    if not np.allclose(np.linalg.svd(np.asarray(obj.matrix_world)[:3,:3],compute_uv=False),1,atol=1e-8):
        raise ValueError('Apply object/parent scale before metric patch editing')
    center=np.asarray(center_xyz,float);normal=np.asarray(normal_xyz,float);tangent=np.asarray(tangent_xyz,float)
    radii=np.asarray(radii_uv,float);interval=np.asarray(depth_interval_m,float);height=_number(height_m)
    if (any(v.shape!=(3,) for v in (center,normal,tangent)) or radii.shape!=(2,) or interval.shape!=(2,)
            or not all(np.isfinite(v).all() for v in (center,normal,tangent,radii,interval))
            or min(radii)<=1e-6 or interval[1]<=interval[0]):raise ValueError('Invalid metric patch frame/bounds')
    if np.linalg.norm(normal)<1e-8:raise ValueError('Patch normal is zero')
    normal/=np.linalg.norm(normal);tangent-=normal*np.dot(normal,tangent)
    if np.linalg.norm(tangent)<1e-8:raise ValueError('Patch tangent is parallel to normal')
    tangent/=np.linalg.norm(tangent);bitangent=np.cross(normal,tangent)
    mesh=obj.data;mesh.calc_loop_triangles();mesh.update()
    faces=np.array([t.vertices[:] for t in mesh.loop_triangles],dtype='<i8')
    spec={'center':center.tolist(),'normal':normal.tolist(),'tangent':tangent.tolist(),
          'radii':radii.tolist(),'depth_interval':interval.tolist(),'vertices':len(mesh.vertices),
          'topology':hashlib.sha256(faces.tobytes()).hexdigest()}
    key='Patch_'+name;rest=mesh.attributes.get(key+'_reference');selection=mesh.attributes.get(key+'_weight')
    current=np.array([v.co[:] for v in mesh.vertices])
    if rest is not None:
        if selection is None or json.loads(obj.get(key,'null'))!=spec:raise ValueError('Named patch frame or topology changed; inspect before defining a new patch')
        reference=np.array([v.vector[:] for v in rest.data]);weight=np.array([v.value for v in selection.data])
    else:
        reference=current.copy();offset=reference-center
        rho=(offset@tangent/radii[0])**2+(offset@bitangent/radii[1])**2
        axial=offset@normal
        facing=np.array([v.normal[:] for v in mesh.vertices])@normal>.05
        weight=np.clip((1-rho)/.35,0,1);weight=weight*weight*(3-2*weight)
        weight*=facing&(axial>=interval[0])&(axial<=interval[1])
    if (weight>0).sum()<6:raise ValueError('Patch has insufficient front-surface vertices')
    offset=reference-center;rho=(offset@tangent/radii[0])**2+(offset@bitangent/radii[1])**2
    target_height=height*np.sqrt(np.maximum(1-rho,0));delta=weight*(target_height-offset@normal)
    maximum=_number(max_displacement_m)
    target=reference+np.clip(delta,-maximum,maximum)[:,None]*normal
    target[weight==0]=current[weight==0]  # Preserve all unrelated later edits.
    report=safe_displace(obj,target,max_displacement_m=maximum)
    achieved=np.array([v.co[:] for v in mesh.vertices])
    intended=np.linalg.norm(target-current,axis=1)
    required=(weight>.5)&(intended>.0001)
    residual=np.linalg.norm(achieved-target,axis=1)
    attained=(residual<=np.maximum(.0001,intended*.1))
    fraction=float(attained[required].mean()) if required.any() else 1.
    if fraction<.8:
        # A numerically intact mesh can still fail to implement the requested
        # profile when many moves are retracted. Do not silently commit it.
        mesh.vertices.foreach_set('co',current.astype(np.float32).ravel());mesh.update()
        raise ValueError('Local profile could not be applied on this topology; input restored. '+json.dumps({
            'requested_vertices':int(required.sum()),'profile_attained_fraction':fraction,
            'retracted_vertices':report['retracted_vertices'],
            'next_step':'Use a localized topology replacement or revise an unsupported profile; do not repeat smoothing or ignore face checks.'}))
    if rest is None:
        rest=mesh.attributes.new(name=key+'_reference',type='FLOAT_VECTOR',domain='POINT')
        rest.data.foreach_set('vector',reference.astype(np.float32).ravel())
        selection=mesh.attributes.new(name=key+'_weight',type='FLOAT',domain='POINT')
        selection.data.foreach_set('value',weight.astype(np.float32))
        obj[key]=json.dumps(spec,sort_keys=True)
    group=obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
    group.add(np.flatnonzero(weight>0).tolist(),1.,'REPLACE')
    obj[key+'_height_m']=height
    return {**report,'part':name,'selected_vertices':int((weight>0).sum()),'profile_attained_fraction':fraction,
        'outside_selection_unchanged':True,'new_surface_prior':'smooth elliptical height profile; signed height gives cap/dent',
        'scope':'Fixed-topology local profile edit with stored reference; no new measurements, hole creation, or shape-accuracy guarantee.'}


def material_color_patch(obj,name,center_xyz,normal_xyz,depth_interval_m,colors_linear,
                         detail_scale_m=.001,match_color_linear=None,match_tolerance=.01,
                         blend_mode='MIX',feather_m=0.,detail_image=None):
    """Editable, spatially bounded color inference; preserve all other shading.

    Optional color matching limits a patch to a known flat fallback color.
    Noise is an explicit material prior, never a photographed texture claim.
    MULTIPLY preserves existing texture detail and interprets the two palette
    entries as bounded linear RGB gains. Feathering avoids a hard region cut.
    An optional packed image uses object-space box projection: its local
    placement is inferred, even if the supplied image is an acquired RGB crop.
    Geometry and original UVs are not changed. Repeated named edits update the
    same node controls without stacking procedural overlays.
    """
    import numpy as np
    if obj.type!='MESH' or not obj.data.materials:raise ValueError('Color editing needs a material-bearing mesh')
    if not isinstance(name,str) or not name or not name.replace('_','').isalnum():raise ValueError('Invalid material patch name')
    center=np.asarray(center_xyz,float);normal=np.asarray(normal_xyz,float);bounds=np.asarray(depth_interval_m,float)
    colors=np.asarray(colors_linear,float)
    if blend_mode not in ('MIX','MULTIPLY') or not np.isfinite(feather_m) or not 0<=feather_m<=.05:
        raise ValueError('Invalid appearance blend or feather width')
    if center.shape!=(3,) or normal.shape!=(3,) or bounds.shape!=(2,) or colors.shape!=(2,3):raise ValueError('Invalid color region parameters')
    maximum=4 if blend_mode=='MULTIPLY' else 1
    if detail_image is not None:
        from pathlib import Path
        if blend_mode!='MIX' or not Path(detail_image).is_file():raise ValueError('Image material patches require MIX and an existing local image')
    if not all(np.isfinite(a).all() for a in (center,normal,bounds,colors)) or not (0<=colors).all() or not (colors<=maximum).all():raise ValueError('Invalid bounded linear RGB values')
    if np.linalg.norm(normal)<1e-8 or bounds[1]<=bounds[0] or not .0001<=detail_scale_m<=.05:raise ValueError('Invalid metric color region')
    normal/=np.linalg.norm(normal)
    if match_color_linear is not None:
        match=np.asarray(match_color_linear,float)
        if match.shape!=(3,) or not np.isfinite(match).all() or not (0<=match).all() or not (match<=1).all() or not 0<match_tolerance<.2:
            raise ValueError('Invalid fallback-color match')
    # Validate all material roots before changing any slot.
    roots=[]
    for mat in obj.data.materials:
        if mat is None or not mat.use_nodes:raise ValueError('Use an explicit node material before a color patch')
        out=next((n for n in mat.node_tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output),None)
        root=out.inputs['Surface'].links[0].from_node if out and out.inputs['Surface'].is_linked else None
        socket={'EMISSION':'Color','BSDF_PRINCIPLED':'Base Color','BSDF_DIFFUSE':'Color'}.get(root.type if root else '')
        if socket is None:raise ValueError('Color patch requires one explicit base-color shader')
        roots.append((root.name,socket))
    xyz=np.array([v.co[:] for v in obj.data.vertices]);axial=(xyz-center)@normal
    weight=((axial>=bounds[0])&(axial<=bounds[1])).astype(np.float32)
    if feather_m:weight*=np.clip((axial-bounds[0])/feather_m,0,1)*np.clip((bounds[1]-axial)/feather_m,0,1)
    if not weight.any():raise ValueError('Empty material region')
    # Private mesh/material datablocks avoid changing linked sibling objects.
    if obj.data.users>1:obj.data=obj.data.copy()
    key='ColorPatch_'+name
    attribute=obj.data.attributes.get(key) or obj.data.attributes.new(name=key,type='FLOAT',domain='POINT')
    attribute.data.foreach_set('value',weight)
    for slot,(root_name,socket_name) in enumerate(roots):
        mat=obj.data.materials[slot]
        if mat.users>1:mat=mat.copy();obj.data.materials[slot]=mat
        nodes=mat.node_tree.nodes;links=mat.node_tree.links;socket=nodes[root_name].inputs[socket_name]
        def node(kind,suffix):
            result=nodes.get(key+suffix)
            if result is None:result=nodes.new(kind);result.name=key+suffix
            return result
        old=nodes.get(key+'_Mix');mix=node('ShaderNodeMixRGB','_Mix');mix.blend_type=blend_mode
        if old is None:
            if socket.is_linked:links.new(socket.links[0].from_socket,mix.inputs[1])
            else:mix.inputs[1].default_value=socket.default_value
            links.new(mix.outputs[0],socket)
        region=node('ShaderNodeAttribute','_Region');region.attribute_name=key
        coord=node('ShaderNodeTexCoord','_Coords');coord.object=obj
        noise=node('ShaderNodeTexNoise','_Detail');noise.inputs['Scale'].default_value=1/float(detail_scale_m)
        noise.inputs['Detail'].default_value=2.;noise.inputs['Roughness'].default_value=.7
        links.new(coord.outputs['Object'],noise.inputs['Vector'])
        ramp=node('ShaderNodeValToRGB','_Palette')
        ramp.color_ramp.elements[0].color=(*colors[0],1);ramp.color_ramp.elements[1].color=(*colors[1],1)
        links.new(noise.outputs['Fac'],ramp.inputs['Fac'])
        if detail_image is not None:
            scale=node('ShaderNodeVectorMath','_ImageScale');scale.operation='SCALE';scale.inputs['Scale'].default_value=1/float(detail_scale_m)
            links.new(coord.outputs['Object'],scale.inputs[0])
            texture=node('ShaderNodeTexImage','_Image');texture.image=bpy.data.images.load(str(Path(detail_image).resolve()),check_existing=True)
            texture.image.pack();texture.projection='BOX';texture.projection_blend=.25;texture.extension='REPEAT'
            links.new(scale.outputs['Vector'],texture.inputs['Vector']);links.new(texture.outputs['Color'],mix.inputs[2])
        else:links.new(ramp.outputs['Color'],mix.inputs[2])
        if match_color_linear is not None:
            distance=node('ShaderNodeVectorMath','_MatchDistance');distance.operation='DISTANCE'
            previous=mix.inputs[1]
            if previous.is_linked:links.new(previous.links[0].from_socket,distance.inputs[0])
            else:distance.inputs[0].default_value=previous.default_value[:3]
            distance.inputs[1].default_value=match
            match_node=node('ShaderNodeMath','_Match');match_node.operation='LESS_THAN';match_node.inputs[1].default_value=float(match_tolerance)
            links.new(distance.outputs['Value'],match_node.inputs[0])
            factor=node('ShaderNodeMath','_Factor');factor.operation='MULTIPLY'
            links.new(match_node.outputs[0],factor.inputs[0]);links.new(region.outputs['Fac'],factor.inputs[1])
            links.new(factor.outputs[0],mix.inputs[0])
        else:links.new(region.outputs['Fac'],mix.inputs[0])
    obj[key+'_provenance']=('Inferred box-projected material detail from a supplied RGB crop; not corresponding measured rear texels' if detail_image is not None else
        'Inferred bounded exposure/color gain on existing texture; not intrinsic albedo recovery' if blend_mode=='MULTIPLY'
        else 'Inferred procedural color, optionally restricted to known fallback pixels; not newly acquired RGB')
    return {'part':name,'region_vertices':int(np.count_nonzero(weight)),'effective_vertex_weight':float(weight.sum()),'geometry_changed':False,'UV_changed':False,
        'blend_mode':blend_mode,'feather_m':feather_m,'inferred_image_placement':detail_image is not None,
        'matching_prior_color_only':match_color_linear is not None,'GT_read':False,
        'scope':'Editable local appearance prior; texture fidelity and region correctness require independent review.'}


TOOLS={name:globals()[name] for name in ('solid_prism','solid_box','solid_cylinder','solid_shading','solid_boolean','solid_boolean_manifold','solid_replace_region','cap_surface_boundaries','remesh_surface','split_existing_faces','surface_part_from_plan','edit_surface_part','apply_rgb_patch_plan','safe_displace','shape_surface_patch','material_color_patch')}
