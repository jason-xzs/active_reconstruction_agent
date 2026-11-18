"""Read-only native-resolution render at an already acquired camera pose."""
import argparse,json,sys
from pathlib import Path
import bpy
from mathutils import Matrix,Vector


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True);p.add_argument('--camera',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--portable-obj',type=Path,help='Offline export check: replace scene meshes with the exported OBJ in the same object frame')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);view=json.loads(a.camera.read_text())
    bpy.ops.wm.open_mainfile(filepath=str(a.scene))
    # PLY-backed checkpoints store measured appearance in a vertex attribute,
    # without a lighting material. Render that stored color directly; do not
    # transfer source pixels, recolor vertices, or save the opened checkpoint.
    for obj in (o for o in bpy.context.scene.objects if o.type=='MESH'):
        attr=obj.data.color_attributes.active_color
        if attr is not None and not obj.data.materials:
            material=bpy.data.materials.new('Stored measured vertex colors');material.use_nodes=True
            nodes=material.node_tree.nodes;nodes.clear()
            color=nodes.new('ShaderNodeVertexColor');color.layer_name=attr.name
            emission=nodes.new('ShaderNodeEmission');output=nodes.new('ShaderNodeOutputMaterial')
            material.node_tree.links.new(color.outputs['Color'],emission.inputs['Color'])
            material.node_tree.links.new(emission.outputs[0],output.inputs['Surface'])
            obj.data.materials.append(material)
    if a.portable_obj:
        for obj in list(bpy.data.objects):
            if obj.type=='MESH':bpy.data.objects.remove(obj,do_unlink=True)
        bpy.ops.wm.obj_import(filepath=str(a.portable_obj),forward_axis='Y',up_axis='Z')
        for obj in (o for o in bpy.context.scene.objects if o.type=='MESH'):
            for material in obj.data.materials:
                material.use_nodes=True;nodes=material.node_tree.nodes;links=material.node_tree.links
                source=next((n for n in nodes if n.type=='BSDF_PRINCIPLED'),None)
                if source is None:raise ValueError('Portable OBJ lacks expected base-color material')
                base=source.inputs['Base Color'];emission=nodes.new('ShaderNodeEmission')
                if base.is_linked:links.new(base.links[0].from_socket,emission.inputs['Color'])
                else:emission.inputs['Color'].default_value=base.default_value
                output=next(n for n in nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output)
                links.new(emission.outputs[0],output.inputs['Surface'])
    scene=bpy.context.scene;camera=scene.camera
    if camera is None:
        # Unknown-extrinsic exports intentionally contain meshes only. A saved
        # camera is unnecessary: the explicit observation defines this render.
        camera=bpy.data.objects.new('Read-only observation camera',bpy.data.cameras.new('Read-only observation camera'))
        scene.collection.objects.link(camera);scene.camera=camera
    width,height=view['width'],view['height'];fx,fy,cx,cy=view['intrinsics']
    scene.render.engine='BLENDER_EEVEE_NEXT';scene.eevee.taa_render_samples=32
    scene.render.resolution_x=width;scene.render.resolution_y=height;scene.render.resolution_percentage=100
    scene.render.pixel_aspect_x=max(1.,fy/fx);scene.render.pixel_aspect_y=max(1.,fx/fy)
    camera.data.type='PERSP';camera.data.sensor_fit='HORIZONTAL';camera.data.sensor_width=36
    camera.data.lens=fx*36/width
    camera.data.shift_x=(width/2-(cx+.5))/width
    camera.data.shift_y=(cy+.5-height/2)*(fx/fy)/width
    camera.data.clip_start=.005;camera.data.clip_end=10
    rotation=Matrix(view['camera_rotation_ros_to_object'])@Matrix.Diagonal((1,-1,-1))
    camera.matrix_world=rotation.to_4x4();camera.location=Vector(view['camera_position_object'])
    # Match the ordinary calibrated renderer's rotating-world-light rule.
    if view.get('object_rotation_to_world') and view.get('initial_object_rotation_to_world'):
        for light in (o for o in scene.objects if o.type=='LIGHT'):
            light.location=(Matrix(view['object_rotation_to_world']).transposed()
                @Matrix(view['initial_object_rotation_to_world'])@Vector((.3,-.3,.6)))
            light.rotation_euler=(-light.location).to_track_quat('-Z','Y').to_euler()
            break
    scene.view_settings.view_transform='Standard';scene.view_settings.look='None'
    scene.render.film_transparent=True;scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGBA';scene.render.filepath=str(a.output)
    bpy.ops.render.render(write_still=True)
    # Intentionally never save the opened scene or write mesh/texture exports.


if __name__=='__main__':main()
