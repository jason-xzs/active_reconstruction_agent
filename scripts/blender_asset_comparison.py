"""Offline GT/prediction appearance comparison. Never called by the agent."""
import argparse,json,math,sys
from pathlib import Path
import bpy
from mathutils import Vector, Matrix


def appearance_materials(objects):
    for obj in objects:
        for material in obj.data.materials:
            if material is None:continue
            material.use_nodes=True
            nodes=material.node_tree.nodes
            texture=next((n for n in nodes if n.type=='TEX_IMAGE' and n.image),None)
            if texture:
                image=texture.image
                nodes.clear();texture=nodes.new('ShaderNodeTexImage');texture.image=image
            else:nodes.clear()
            emission=nodes.new('ShaderNodeEmission');emission.inputs['Color'].default_value=material.diffuse_color
            output=nodes.new('ShaderNodeOutputMaterial')
            if texture:material.node_tree.links.new(texture.outputs['Color'],emission.inputs['Color'])
            material.node_tree.links.new(emission.outputs[0],output.inputs['Surface'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--scale',type=float,default=1.0);parser.add_argument('--geometry-only',action='store_true');a=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    folder=a.run/'comparison_frames';folder.mkdir(exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    groups=[]
    reference_frame=a.run/'evaluation/reference_frame.json'
    reference_transform=Matrix(json.loads(reference_frame.read_text())['reference_to_reconstruction']) if reference_frame.exists() else Matrix.Identity(4)
    for path,scale in [(a.reference,a.scale),(a.run/'mesh.obj',1.)]:
        bpy.ops.wm.obj_import(filepath=str(path),forward_axis='Y',up_axis='Z')
        objects=[o for o in bpy.context.selected_objects if o.type=='MESH']
        for obj in objects:
            obj.matrix_world=Matrix.Diagonal((scale,scale,scale,1.))@obj.matrix_world
            if len(groups)==0:obj.matrix_world=reference_transform@obj.matrix_world
        appearance_materials(objects);groups.append(objects)
    bpy.context.view_layer.update()
    # Freeze the evaluation camera from the reference alone. Using the union
    # with each prediction silently changes magnification between methods and
    # rewards oversized failed meshes with a larger white canvas.
    coordinates=[o.matrix_world@Vector(v) for o in groups[0] for v in o.bound_box]
    low=Vector([min(v[i] for v in coordinates) for i in range(3)])
    high=Vector([max(v[i] for v in coordinates) for i in range(3)])
    center=(low+high)*.5;extent=max(high-low)
    scene=bpy.context.scene;scene.render.engine='BLENDER_EEVEE_NEXT'
    scene.eevee.taa_render_samples=16
    scene.render.resolution_x=512;scene.render.resolution_y=512;scene.render.resolution_percentage=100
    scene.render.film_transparent=True;scene.render.image_settings.file_format='PNG'
    scene.view_settings.view_transform='Standard';scene.view_settings.look='None'
    bpy.ops.object.camera_add();camera=bpy.context.object;scene.camera=camera
    camera.data.type='ORTHO';camera.data.ortho_scale=extent*1.5;camera.data.clip_start=.001
    # Top, underside and a complete oblique turntable; unknown sides remain visible.
    views=[('top',0,90),('underside',0,-90)]+[(f'{i:03d}',float(i)*10,30.) for i in range(36)]
    for tag,azimuth,elevation in ([] if a.geometry_only else views):
        az,el=math.radians(azimuth),math.radians(elevation)
        offset=Vector((math.cos(el)*math.cos(az),math.cos(el)*math.sin(az),math.sin(el)))*extent*4
        camera.location=center+offset;camera.rotation_euler=(-offset).to_track_quat('-Z','Y').to_euler()
        for selected,label in enumerate(('original','reconstructed')):
            for index,objects in enumerate(groups):
                for obj in objects:obj.hide_render=index!=selected
            scene.render.filepath=str(folder/f'{label}_{tag}.png');bpy.ops.render.render(write_still=True)
    (folder/'protocol.json').write_text(json.dumps({'appearance':'Unlit source texture versus observed-RGB reconstruction texture; no colour correction or GT transfer',
        'shared_camera':True,'unknown_surfaces_shown':True,'camera_fit':'reference_only_fixed_across_methods',
        'center':list(center),'ortho_scale':camera.data.ortho_scale,
        'clipping_policy':'Oversized or displaced predictions may leave the fixed canvas; geometric metrics retain the full mesh.'},indent=2))
    # A texture can make an unmeasured slab look like a reconstructed surface.
    # Always provide geometry-only views with the SAME fixed evaluation camera.
    geometry_folder=a.run/'geometry_frames';geometry_folder.mkdir(exist_ok=True)
    scene.render.engine='BLENDER_WORKBENCH'
    scene.display.shading.light='STUDIO';scene.display.shading.color_type='SINGLE'
    scene.display.shading.single_color=(.65,.65,.65)
    scene.display.shading.show_shadows=True;scene.display.shading.show_cavity=True
    scene.display.shading.cavity_type='BOTH'
    for tag,azimuth,elevation in [('top',0,90),('003',30,30),('underside',0,-90)]:
        az,el=math.radians(azimuth),math.radians(elevation)
        offset=Vector((math.cos(el)*math.cos(az),math.cos(el)*math.sin(az),math.sin(el)))*extent*4
        camera.location=center+offset;camera.rotation_euler=(-offset).to_track_quat('-Z','Y').to_euler()
        for selected,label in enumerate(('original','reconstructed')):
            for index,objects in enumerate(groups):
                for obj in objects:obj.hide_render=index!=selected
            scene.render.filepath=str(geometry_folder/f'{label}_{tag}.png');bpy.ops.render.render(write_still=True)
    (geometry_folder/'protocol.json').write_text(json.dumps({'purpose':'Offline geometry inspection without texture; never reconstruction input',
        'camera_fit':'same reference-only camera as appearance evaluation','uniform_material':True,'studio_lighting':True,'center':list(center),'ortho_scale':camera.data.ortho_scale},indent=2))


if __name__=='__main__':main()
