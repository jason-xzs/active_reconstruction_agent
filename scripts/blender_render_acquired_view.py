"""Read-only native-resolution render at an already acquired camera pose."""
import argparse,json,sys
from pathlib import Path
import bpy
from mathutils import Matrix,Vector


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True);p.add_argument('--camera',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);view=json.loads(a.camera.read_text())
    bpy.ops.wm.open_mainfile(filepath=str(a.scene))
    scene=bpy.context.scene;camera=scene.camera
    if camera is None:raise ValueError('Retained scene has no review camera')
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
