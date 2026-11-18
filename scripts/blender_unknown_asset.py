"""Editable measured mesh checkpoint; optional bounded agent-authored edit."""
import argparse,json,sys
from pathlib import Path
import bpy

p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True)
p.add_argument('--previous',type=Path);p.add_argument('--code',type=Path)
p.add_argument('--partition',action='store_true')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);out=a.directory
if a.previous:bpy.ops.wm.open_mainfile(filepath=str(a.previous/'scene.blend'))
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

before_materials={o.name:[material_color(m) for m in o.data.materials] for o in bpy.context.scene.objects if o.type=='MESH'}
if a.code:exec(compile(a.code.read_text(),str(a.code),'exec'),{'bpy':bpy,'__name__':'__main__'})
objects=[obj for obj in bpy.context.scene.objects if obj.type=='MESH']
if not objects or any(not len(o.data.polygons) for o in objects):raise ValueError('Edit removed all usable surface geometry')
appearance=[]
for obj in objects:
    palette=[material_color(m) for m in obj.data.materials]
    changed=palette!=before_materials.get(obj.name,palette)
    if not obj.data.color_attributes or changed:
        if any(color is None for color in palette):
            raise ValueError('Linked shader color needs an explicit vertex-color bake before PLY inspection/export')
        attr=obj.data.color_attributes.get('ExportBaseColor') or obj.data.color_attributes.new(name='ExportBaseColor',type='FLOAT_COLOR',domain='CORNER')
        for face in obj.data.polygons:
            color=palette[face.material_index] if palette else (.55,.55,.55,1.)
            for loop in face.loop_indices:attr.data[loop].color=color
        obj.data.color_attributes.active_color=attr
        appearance.append(dict(object=obj.name,source='authored unlinked material base color',material_changed=changed))
(out/'appearance_export.json').write_text(json.dumps(dict(objects=appearance,
    scope='Material base color exported for inspection; this is not a BRDF or relighting bake.'),indent=2))
bpy.ops.object.select_all(action='DESELECT')
for obj in objects:obj.select_set(True)
bpy.context.view_layer.objects.active=objects[0]
bpy.ops.wm.ply_export(filepath=str(out/'candidate.ply'),export_selected_objects=True,
    forward_axis='Y',up_axis='Z',export_normals=True,export_colors='SRGB',apply_modifiers=True,
    export_triangulated_mesh=True)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out/'scene.blend'))
bpy.ops.wm.obj_export(filepath=str(out/'mesh.obj'),export_selected_objects=True,forward_axis='Y',up_axis='Z',export_materials=True)
from mathutils import Vector
import numpy as np
components=[]
for o in objects:
    corners=[o.matrix_world@Vector(v) for v in o.bound_box]
    low=[min(v[i] for v in corners) for i in range(3)];high=[max(v[i] for v in corners) for i in range(3)]
    points=np.array([tuple(o.matrix_world@v.co) for v in o.data.vertices]);center=points.mean(0)
    _,values,axes=np.linalg.svd(points-center,full_matrices=False)
    projected=(points-center)@axes.T
    components.append(dict(name=o.name,source_component_id=o.get('source_component_id',o.name),
        evidence_status=o.get('evidence_status','inferred_after_edit'),triangles=len(o.data.polygons),
        bounds_in_estimated_reference_m=[low,high],dimensions_m=[b-a for a,b in zip(low,high)],
        vertex_centroid_m=center.tolist(),principal_axes_reference=axes.tolist(),
        principal_extents_m=np.ptp(projected,axis=0).tolist(),
        coordinate_source='current generated mesh, not target ground truth or camera calibration'))
(out/'components.json').write_text(json.dumps(components,indent=2))
