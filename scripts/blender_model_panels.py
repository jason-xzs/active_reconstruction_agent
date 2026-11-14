"""Render each causal checkpoint in isolation; no original asset is loaded."""
import argparse,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bpy
from mathutils import Vector
from blender_asset_comparison import appearance_materials


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    history=json.loads((args.run/'online_history.json').read_text())
    for cycle in history:
        folder=args.run/cycle['model_dir'];dest=folder/'model_panel';dest.mkdir(exist_ok=True)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.obj_import(filepath=str(folder/'mesh.obj'),forward_axis='Y',up_axis='Z')
        objects=[o for o in bpy.context.selected_objects if o.type=='MESH']
        appearance_materials(objects);bpy.context.view_layer.update()
        coords=[o.matrix_world@Vector(v) for o in objects for v in o.bound_box]
        low=Vector([min(v[i] for v in coords) for i in range(3)])
        high=Vector([max(v[i] for v in coords) for i in range(3)])
        center=(low+high)*.5;extent=max(high-low)
        scene=bpy.context.scene;scene.render.engine='BLENDER_EEVEE_NEXT'
        scene.eevee.taa_render_samples=16
        scene.render.resolution_x=480;scene.render.resolution_y=360;scene.render.resolution_percentage=100
        scene.render.film_transparent=True;scene.render.image_settings.file_format='PNG'
        scene.view_settings.view_transform='Standard';scene.view_settings.look='None'
        bpy.ops.object.camera_add();camera=bpy.context.object;scene.camera=camera
        camera.data.type='ORTHO';camera.data.ortho_scale=extent*1.45;camera.data.clip_start=.001
        for name,azimuth,elevation in [('front',-90,70),('side',0,20),('back',90,-70)]:
            az,el=math.radians(azimuth),math.radians(elevation)
            offset=Vector((math.cos(el)*math.cos(az),math.cos(el)*math.sin(az),math.sin(el)))*extent*4
            camera.location=center+offset;camera.rotation_euler=(-offset).to_track_quat('-Z','Y').to_euler()
            scene.render.filepath=str(dest/f'{name}.png');bpy.ops.render.render(write_still=True)


if __name__=='__main__':main()
