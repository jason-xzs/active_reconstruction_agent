"""Apply an accepted observation-fitted global transform, preserving part IDs."""
import argparse,json,sys
from pathlib import Path
import bpy
from mathutils import Matrix

p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);r=json.loads(a.report.read_text())
if not r['repair_accepted']:raise ValueError('Observation-space repair did not pass validation')
bpy.ops.wm.open_mainfile(filepath=r['source_scene']);bpy.context.preferences.filepaths.save_version=0
objects=[o for o in bpy.context.scene.objects if o.type=='MESH'];old={o.name:o.matrix_world.copy() for o in objects}
T=Matrix(r['transform'])
for obj in objects:obj.parent=None;obj.matrix_world=T@old[obj.name]
bpy.context.view_layer.update();out=Path(r['output'])
bpy.ops.object.select_all(action='DESELECT')
for obj in objects:obj.select_set(True)
bpy.context.view_layer.objects.active=objects[0]
bpy.ops.wm.save_as_mainfile(filepath=str(out/'scene.blend'))
bpy.ops.wm.obj_export(filepath=str(out/'mesh.obj'),export_selected_objects=True,export_materials=True,forward_axis='Y',up_axis='Z',apply_modifiers=True)
bpy.ops.wm.ply_export(filepath=str(out/'mesh.ply'),export_selected_objects=True,forward_axis='Y',up_axis='Z',apply_modifiers=True,
    export_triangulated_mesh=True,export_attributes=False,export_uv=False,export_normals=False,export_colors='NONE')
