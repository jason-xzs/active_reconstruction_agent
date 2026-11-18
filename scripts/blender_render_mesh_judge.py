"""Fixed gray-clay view set for blinded evaluation, not generation input."""
import argparse,math,sys
from pathlib import Path
import bpy
from mathutils import Vector

p=argparse.ArgumentParser();p.add_argument('--mesh',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);a.output.mkdir(parents=True,exist_ok=False)
bpy.ops.wm.read_factory_settings(use_empty=True)
if a.mesh.suffix.lower()=='.ply':bpy.ops.wm.ply_import(filepath=str(a.mesh))
else:bpy.ops.wm.obj_import(filepath=str(a.mesh),forward_axis='Y',up_axis='Z')
objects=[o for o in bpy.context.selected_objects if o.type=='MESH']
coords=[o.matrix_world@Vector(c) for o in objects for c in o.bound_box]
lo=Vector([min(v[i] for v in coords) for i in range(3)]);hi=Vector([max(v[i] for v in coords) for i in range(3)])
center=(lo+hi)/2;extent=max(hi-lo)
if extent<=0:raise ValueError('Empty or degenerate mesh')
material=bpy.data.materials.new('gray');material.use_nodes=True
node=material.node_tree.nodes.get('Principled BSDF');node.inputs['Base Color'].default_value=(.55,.55,.55,1);node.inputs['Roughness'].default_value=.7
for obj in objects:
    transform=obj.matrix_world.copy()
    for vertex in obj.data.vertices:vertex.co=(transform@vertex.co-center)/extent
    obj.matrix_world.identity();obj.data.materials.clear();obj.data.materials.append(material)
scene=bpy.context.scene;scene.render.engine='BLENDER_EEVEE_NEXT';scene.eevee.taa_render_samples=32
scene.render.resolution_x=512;scene.render.resolution_y=512;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG';scene.render.film_transparent=False
scene.view_settings.view_transform='Standard';scene.view_settings.look='None'
scene.world=bpy.data.worlds.new('World');scene.world.use_nodes=True
scene.world.node_tree.nodes['Background'].inputs[0].default_value=(1,1,1,1)
scene.world.node_tree.nodes['Background'].inputs[1].default_value=.8
for position,power in [((2,-3,4),180),((-3,1,2),100)]:
    bpy.ops.object.light_add(type='AREA',location=position);light=bpy.context.object;light.data.energy=power;light.data.size=4
    light.rotation_euler=(-light.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add();camera=bpy.context.object;camera.data.type='ORTHO';camera.data.ortho_scale=1.65;scene.camera=camera
for i,(az,el) in enumerate([(45,25),(135,25),(225,25),(315,25),(0,80),(0,-60)]):
    az,el=math.radians(az),math.radians(el)
    camera.location=Vector((math.cos(el)*math.cos(az),math.cos(el)*math.sin(az),math.sin(el)))*3
    camera.rotation_euler=(-camera.location).to_track_quat('-Z','Y').to_euler()
    scene.render.filepath=str(a.output/f'view_{i}.png');bpy.ops.render.render(write_still=True)
