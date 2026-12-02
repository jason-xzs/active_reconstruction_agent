"""Export frozen native baseline geometry; preserve its original blend/shaders."""
import bpy,json,sys
from pathlib import Path

out=Path(sys.argv[sys.argv.index('--')+1])
objects=[o for o in bpy.context.scene.objects if o.type in ('MESH','CURVE','SURFACE','FONT','META')]
if not objects:raise ValueError('No native geometry to export')
converted=[dict(name=o.name,type=o.type) for o in objects if o.type!='MESH']
if converted:
    bpy.ops.object.select_all(action='DESELECT')
    for item in converted:bpy.data.objects[item['name']].select_set(True)
    bpy.context.view_layer.objects.active=bpy.data.objects[converted[0]['name']]
    bpy.ops.object.convert(target='MESH')
objects=[o for o in bpy.context.scene.objects if o.type=='MESH']
bpy.ops.object.select_all(action='DESELECT')
for obj in objects:obj.select_set(True)
bpy.context.view_layer.objects.active=objects[0]
bpy.ops.wm.ply_export(filepath=str(out/'mesh.ply'),export_selected_objects=True,apply_modifiers=True,
    export_triangulated_mesh=True,export_colors='SRGB')
bpy.ops.wm.obj_export(filepath=str(out/'mesh.obj'),export_selected_objects=True,apply_modifiers=True,
    forward_axis='Y',up_axis='Z',export_materials=True)
(out/'native_export.json').write_text(json.dumps(dict(object_names=[o.name for o in objects],
    source_scene_preserved=True,geometry_rescaled=False,material_bake=False,ply_faces_triangulated=True,
    compiled_native_surface_objects=converted,
    note='Native blend retains shaders; PLY is for geometry evaluation, not a claim of faithful material baking.'),indent=2))
