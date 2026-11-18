"""Blender-only frozen gray review of strict single-camera outputs."""
import argparse, json, math, sys, hashlib
from pathlib import Path
import bpy
from mathutils import Vector, Matrix

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--runs',type=Path,nargs='+',required=True)
p.add_argument('--meshes',type=Path,nargs='+',required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
if len(a.runs)!=len(a.meshes):raise ValueError('One mesh per run')
out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
frozen=[dict(mesh=str(mesh.resolve()),sha256=hashlib.sha256(mesh.read_bytes()).hexdigest()) for mesh in a.meshes]
(out/'frozen_predictions.json').write_text(json.dumps(frozen,indent=2))
reference=Path(json.loads((a.runs[0]/'metadata.json').read_text())['asset']['reference_mesh'])
bpy.ops.wm.read_factory_settings(use_empty=True)
groups=[]
for i,path in enumerate([reference,*a.meshes]):
    bpy.ops.object.select_all(action='DESELECT')
    if path.suffix=='.obj':bpy.ops.wm.obj_import(filepath=str(path.resolve()),forward_axis='Y',up_axis='Z')
    else:bpy.ops.wm.ply_import(filepath=str(path.resolve()))
    objects=[o for o in bpy.context.selected_objects if o.type=='MESH']
    if i:
        frame=json.loads((a.runs[i-1]/'evaluation/reference_frame.json').read_text())
        conversion=Matrix(frame['reference_to_reconstruction']).inverted()
        for obj in objects:obj.matrix_world=conversion@obj.matrix_world
    groups.append(objects)
bpy.context.view_layer.update()
vertices=[obj.matrix_world@Vector(v) for obj in groups[0] for v in obj.bound_box]
low=Vector([min(v[i] for v in vertices) for i in range(3)])
high=Vector([max(v[i] for v in vertices) for i in range(3)])
center=(low+high)/2;extent=max(high-low)
scene=bpy.context.scene;scene.render.engine='BLENDER_WORKBENCH'
scene.render.resolution_x=384;scene.render.resolution_y=384;scene.render.resolution_percentage=100
scene.render.film_transparent=True;scene.render.image_settings.file_format='PNG'
scene.display.shading.light='STUDIO';scene.display.shading.color_type='SINGLE'
scene.display.shading.single_color=(.6,.6,.6)
scene.display.shading.show_cavity=True;scene.display.shading.cavity_type='BOTH'
bpy.ops.object.camera_add();camera=bpy.context.object;scene.camera=camera
camera.data.type='ORTHO';camera.data.ortho_scale=extent*1.35;camera.data.clip_start=.001
views=[('side',0,20),('opposite',180,20),('underside',0,-90)]
for tag,azimuth,elevation in views:
    az,el=math.radians(azimuth),math.radians(elevation)
    offset=Vector((math.cos(az)*math.cos(el),math.sin(az)*math.cos(el),math.sin(el)))*extent*4
    camera.location=center+offset;camera.rotation_euler=(-offset).to_track_quat('-Z','Y').to_euler()
    for i in range(len(groups)):
        for j,objects in enumerate(groups):
            for obj in objects:obj.hide_render=i!=j
        scene.render.filepath=str(out/f'{i}_{tag}.png');bpy.ops.render.render(write_still=True)
(out/'protocol.json').write_text(json.dumps(dict(GT_evaluation_only=True,reference=str(reference),
    predictions=frozen,views=views,fixed_camera_from_reference=True,ICP=False,per_method_rescale=False,
    ortho_scale=camera.data.ortho_scale,center=list(center),appearance_evaluated=False),indent=2))
