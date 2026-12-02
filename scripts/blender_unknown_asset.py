"""Blender measurement checkpoint, named-part construction and bounded edits."""
import argparse,json,sys
from pathlib import Path
import bpy

p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True)
p.add_argument('--previous',type=Path);p.add_argument('--code',type=Path)
p.add_argument('--partition',action='store_true')
p.add_argument('--author-parts',action='store_true',help='Execute construction code with previous geometry as temporary measurement references')
p.add_argument('--empty-scene',action='store_true',help='Author geometry directly from photographs; no imported reference mesh')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);out=a.directory
if a.empty_scene and (a.previous or not a.author_parts or not a.code):raise ValueError('Empty-scene construction needs code and cannot import a previous mesh')
if a.empty_scene:bpy.ops.wm.read_factory_settings(use_empty=True)
elif a.previous:bpy.ops.wm.open_mainfile(filepath=str(a.previous/'scene.blend'))
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.ply_import(filepath=str(out/'candidate.ply'))
    for obj in bpy.context.scene.objects:
        if obj.type=='MESH':obj.name='observed_surface';obj['evidence_status']='observed';obj['source_component_id']='unresolved_surface'
if a.partition:
    import numpy as np
    labels=np.load(out/'surface_labels.npz');vertices=labels['vertices'];faces=labels['faces'];groups=labels['labels']
    original=next(o for o in bpy.context.scene.objects if o.type=='MESH')
    if len(original.data.vertices)!=len(vertices):raise ValueError('Partition changed vertex identity')
    coordinates=np.array([v.co[:] for v in original.data.vertices])
    if not np.allclose(coordinates,vertices,rtol=0,atol=1e-7):raise ValueError('Partition changed measured vertices')
    attr=original.data.color_attributes.active_color
    colors=np.array([c.color[:] for c in attr.data]) if attr and attr.domain=='POINT' else None
    report=json.loads((out/'partition.json').read_text());declarations={}
    for row in report['parts']:
        index=-1 if row['name']=='UnresolvedSurface' else int(row['name'].split('_')[1]);declarations[index]=row
    for label in np.unique(groups):
        ids,remap=np.unique(faces[groups==label],return_inverse=True);center=vertices[ids].mean(0);row=declarations[int(label)]
        data=bpy.data.meshes.new(row['name']);data.from_pydata((vertices[ids]-center).tolist(),[],remap.reshape(-1,3).tolist());data.update()
        obj=bpy.data.objects.new(row['name'],data);bpy.context.collection.objects.link(obj);obj.location=center
        obj['source_component_id']=row['name'];obj['evidence_status']=row['semantic_status'];obj['physical_identity_verified']=False
        if colors is not None:
            target=data.color_attributes.new(name='Col',type='FLOAT_COLOR',domain='POINT')
            target.data.foreach_set('color',colors[ids].ravel());data.color_attributes.active_color=target
    bpy.data.objects.remove(original,do_unlink=True)
def material_color(material):
    if material is None:return (.55,.55,.55,1.)
    if material.use_nodes:
        node=next((n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
        if node and not node.inputs['Base Color'].is_linked:return tuple(node.inputs['Base Color'].default_value)
        return None
    return tuple(material.diffuse_color)

def refresh_material_cache(obj,palette):
    attr=obj.data.color_attributes.get('ExportBaseColor') or obj.data.color_attributes.new(name='ExportBaseColor',type='FLOAT_COLOR',domain='CORNER')
    for face in obj.data.polygons:
        color=palette[face.material_index] if palette else (.55,.55,.55,1.)
        for loop in face.loop_indices:attr.data[loop].color=color
    obj.data.color_attributes.active_color=attr

before_materials={o.name:[material_color(m) for m in o.data.materials] for o in bpy.context.scene.objects if o.type=='MESH'}
measurement_objects=[o for o in bpy.context.scene.objects if o.type=='MESH'] if a.author_parts else []
measurement_ids={o.as_pointer() for o in measurement_objects}
if a.author_parts and (not a.code or not (a.previous or a.empty_scene)):raise ValueError('Part construction needs code and an explicit empty scene or measurement reference')
if a.author_parts:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from blender_surface_retention import snapshot_surfaces,surface_retention
    bpy.context.view_layer.update()
    reference_surfaces=snapshot_surfaces(measurement_objects,bpy.context.evaluated_depsgraph_get())
if a.code:exec(compile(a.code.read_text(),str(a.code),'exec'),{'bpy':bpy,'measurement_objects':measurement_objects,'__name__':'__main__'})
compiled_native=[o for o in bpy.context.scene.objects if o.type in ('CURVE','SURFACE','FONT','META')]
if compiled_native:
    bpy.ops.object.select_all(action='DESELECT')
    for obj in compiled_native:obj.select_set(True)
    bpy.context.view_layer.objects.active=compiled_native[0]
    bpy.ops.object.convert(target='MESH')
if a.author_parts:
    authored=[o for o in bpy.context.scene.objects if o.type=='MESH' and o.as_pointer() not in measurement_ids]
    if not authored:raise ValueError('Construction created no new mesh objects; measurement references cannot be the output')
    bpy.context.view_layer.update()
    retention=surface_retention(reference_surfaces,snapshot_surfaces(authored,bpy.context.evaluated_depsgraph_get())) if reference_surfaces else None
    # References are available for fitting only; do not leak them into the
    # exported scene, component inventory, or later part evaluation.
    for obj in list(bpy.data.objects):
        if obj.as_pointer() in measurement_ids:bpy.data.objects.remove(obj,do_unlink=True)
    for obj in authored:
        obj['source_component_id']=obj.get('source_component_id',obj.name)
        obj['evidence_status']=obj.get('evidence_status','inferred_from_observations')
    import hashlib
    (out/'construction.json').write_text(json.dumps(dict(kind='agent_authored_parts',
        code_sha256=hashlib.sha256(a.code.read_bytes()).hexdigest(),
        measurement_mesh_sha256=hashlib.sha256((a.previous/'candidate.ply').read_bytes()).hexdigest() if a.previous else None,
        mesh_origin='agent_program_from_photos' if a.empty_scene else 'agent_program_with_measured_reference',
        measurement_references_exported=False,authored_object_names=[o.name for o in authored],
        surface_retention=retention,
        semantic_correctness_verified=False),indent=2))
objects=[obj for obj in bpy.context.scene.objects if obj.type=='MESH']
if not objects:raise ValueError('Edit left no mesh objects')
empty_parts=[o.name for o in objects if not len(o.data.polygons)]
if empty_parts:raise ValueError('Operation left these mesh parts with no faces: '+', '.join(empty_parts)+'. Undo or repair the operation on these specific parts; other parts may still exist.')
appearance=[]
for obj in objects:
    palette=[material_color(m) for m in obj.data.materials]
    changed=palette!=before_materials.get(obj.name,palette)
    active=obj.data.color_attributes.active_color
    # This reserved layer is our material-color export cache, not observed or
    # artist-painted vertex data. Boolean edits create new corners whose
    # inherited cache values can be white even when the material is unchanged.
    # Recompute the cache from the current face/material assignment every time.
    refresh_cache=bool(active and active.name=='ExportBaseColor' and
                       all(color is not None for color in palette))
    if not obj.data.color_attributes or changed or refresh_cache:
        if any(color is None for color in palette):
            raise ValueError('Linked shader color needs an explicit vertex-color bake before PLY inspection/export')
        refresh_material_cache(obj,palette)
        appearance.append(dict(object=obj.name,source='authored unlinked material base color',
            material_changed=changed,generated_cache_refreshed=refresh_cache))
(out/'appearance_export.json').write_text(json.dumps(dict(objects=appearance,
    scope='Material base color exported for inspection; this is not a BRDF or relighting bake.'),indent=2))
bpy.ops.object.select_all(action='DESELECT')
for obj in objects:obj.select_set(True)
bpy.context.view_layer.objects.active=objects[0]
# Inspection uses baked vertex colors. Mixed generated meshes may have no UV
# layer; Blender can otherwise export uninitialized s/t values for those faces.
# Keep actual texture UVs in the OBJ/Blend exports, not this inspection PLY.
# An unapplied modifier can also create fresh corners during export. Bake the
# generated cache on evaluated *copies*, leaving native editable modifier stacks,
# materials and artist-painted color layers unchanged in the Blend/OBJ assets.
staged=[]
try:
    bpy.context.view_layer.update();depsgraph=bpy.context.evaluated_depsgraph_get()
    for obj in objects:
        mesh=bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph),preserve_all_data_layers=True,depsgraph=depsgraph)
        # Bake the full affine transform into the copy. Assigning it to an
        # unparented Object can lose shear from a scaled parent + rotated child.
        mesh.transform(obj.matrix_world);mesh.update()
        copy=bpy.data.objects.new('_InspectionExport_'+obj.name,mesh)
        staged.append(copy)
        active=mesh.color_attributes.active_color;palette=[material_color(m) for m in mesh.materials]
        if active and active.name=='ExportBaseColor' and all(color is not None for color in palette):
            refresh_material_cache(copy,palette)
    bpy.ops.object.select_all(action='DESELECT')
    for copy in staged:bpy.context.scene.collection.objects.link(copy);copy.select_set(True)
    bpy.context.view_layer.objects.active=staged[0]
    bpy.ops.wm.ply_export(filepath=str(out/'candidate.ply'),export_selected_objects=True,
        forward_axis='Y',up_axis='Z',export_normals=True,export_colors='SRGB',apply_modifiers=False,
        export_uv=False,export_triangulated_mesh=True)
finally:
    for copy in staged:
        mesh=copy.data;bpy.data.objects.remove(copy,do_unlink=True);bpy.data.meshes.remove(mesh)
    for obj in objects:obj.select_set(True)
    bpy.context.view_layer.objects.active=objects[0]
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out/'scene.blend'))
bpy.ops.wm.obj_export(filepath=str(out/'mesh.obj'),export_selected_objects=True,forward_axis='Y',up_axis='Z',export_materials=True)
from mathutils import Vector
import numpy as np
components=[]
bpy.context.view_layer.update()
depsgraph=bpy.context.evaluated_depsgraph_get()
for o in objects:
    evaluated=o.evaluated_get(depsgraph);evaluated_mesh=evaluated.to_mesh()
    evaluated_mesh.calc_loop_triangles()
    points=np.array([tuple(o.matrix_world@v.co) for v in evaluated_mesh.vertices])
    triangle_count=len(evaluated_mesh.loop_triangles)
    if len(points)<3 or not triangle_count:
        evaluated.to_mesh_clear()
        raise ValueError('Modifiers leave no evaluated surface for named part: '+o.name)
    low=points.min(0).tolist();high=points.max(0).tolist();center=points.mean(0)
    _,values,axes=np.linalg.svd(points-center,full_matrices=False)
    projected=(points-center)@axes.T
    components.append(dict(name=o.name,source_component_id=o.get('source_component_id',o.name),
        evidence_status=o.get('evidence_status','inferred_after_edit'),triangles=triangle_count,
        bounds_in_estimated_reference_m=[low,high],dimensions_m=[b-a for a,b in zip(low,high)],
        vertex_centroid_m=center.tolist(),principal_axes_reference=axes.tolist(),
        principal_extents_m=np.ptp(projected,axis=0).tolist(),
        coordinate_source='evaluated world-space generated mesh including modifiers, not target ground truth or camera calibration',
        modifiers_evaluated=True))
    evaluated.to_mesh_clear()
(out/'components.json').write_text(json.dumps(components,indent=2))
if a.author_parts:
    (out/'partition.json').write_text(json.dumps(dict(parts=[dict(name=c['name'],description=c['name'],
        faces=c['triangles'],semantic_status=c['evidence_status']) for c in components],
        construction='agent-authored Blender objects; not image-mask triangle assignment',GT_read=False),indent=2))
