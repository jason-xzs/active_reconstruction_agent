"""Blender: render frozen assets in one reference frame for offline review.

Each prediction is mapped by its saved evaluation calibration, never fitted by
ICP, recentered or rescaled. Reference geometry is used only by this evaluator.
"""
import argparse,json,math,sys,hashlib
from pathlib import Path
import bpy
from mathutils import Matrix,Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blender_asset_comparison import appearance_materials


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--only')
    p.add_argument('--upright-turns',action='store_true',help='Orbit the teddy longitudinal Y axis with stable +Y screen up')
    p.add_argument('--turns-only',action='store_true',help='Keep existing fixed-view renders; regenerate only the orbit')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);cfg=json.loads(a.config.read_text())
    out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene;scene.render.engine='BLENDER_EEVEE_NEXT'
    scene.eevee.taa_render_samples=16;scene.render.resolution_percentage=100
    scene.render.film_transparent=True;scene.render.image_settings.file_format='PNG'
    scene.view_settings.view_transform='Standard';scene.view_settings.look='None'
    bpy.ops.wm.obj_import(filepath=cfg['reference'],forward_axis='Y',up_axis='Z')
    ref=[o for o in bpy.context.selected_objects if o.type=='MESH']
    bpy.context.view_layer.update()
    coords=[o.matrix_world@Vector(v) for o in ref for v in o.bound_box]
    low=Vector([min(v[i] for v in coords) for i in range(3)])
    high=Vector([max(v[i] for v in coords) for i in range(3)])
    center=(low+high)/2;extent=max(high-low)
    for obj in ref:bpy.data.objects.remove(obj,do_unlink=True)
    bpy.ops.object.camera_add();camera=bpy.context.object;scene.camera=camera
    camera.data.type='ORTHO';camera.data.ortho_scale=extent*1.5;camera.data.clip_start=.001
    views=[('front',0,90,1536),('back',0,-90,1536),('side',0,0,1536)]
    views += [(f'turn_{i:02}',i*10,30,512) for i in range(36)]
    views += [('gray_front',0,90,768),('gray_side',0,0,768),('gray_back',0,-90,768)]
    if a.turns_only:views=[v for v in views if v[0].startswith('turn_')]
    hashes={}
    for entry in cfg['assets']:
        if a.only and entry['id'] not in a.only.split(','):continue
        path=Path(entry['mesh']);hashes[entry['id']]=hashlib.sha256(path.read_bytes()).hexdigest()
        bpy.ops.wm.obj_import(filepath=str(path),forward_axis='Y',up_axis='Z')
        objects=[o for o in bpy.context.selected_objects if o.type=='MESH']
        T=Matrix.Identity(4)
        if entry.get('frame'):
            T=Matrix(json.loads(Path(entry['frame']).read_text())['reference_to_reconstruction']).inverted()
        for obj in objects:obj.matrix_world=T@obj.matrix_world
        appearance_materials(objects)
        if entry.get('part_colors'):
            for obj in objects:obj.color=entry['part_colors'].get(obj.name,[.25,.25,.25,1])
        folder=out/entry['id'];folder.mkdir(exist_ok=True)
        for tag,az,el,size in views:
            if tag.startswith('gray') or entry.get('part_colors'):
                scene.render.engine='BLENDER_WORKBENCH';sh=scene.display.shading
                sh.light='STUDIO';sh.color_type='OBJECT' if entry.get('part_colors') and not tag.startswith('gray') else 'SINGLE';sh.single_color=(.65,.65,.65)
                sh.show_shadows=True;sh.show_cavity=True;sh.cavity_type='BOTH'
            else:scene.render.engine='BLENDER_EEVEE_NEXT'
            az,el=math.radians(az),math.radians(el)
            offset=Vector((math.cos(el)*math.cos(az),math.cos(el)*math.sin(az),math.sin(el)))*extent*4
            camera.location=center+offset;camera.rotation_euler=(-offset).to_track_quat('-Z','Y').to_euler()
            if a.upright_turns and tag.startswith('turn_'):
                offset=Vector((math.sin(az),0,math.cos(az)))*extent*4
                forward=(-offset).normalized();right=forward.cross(Vector((0,1,0))).normalized()
                up=right.cross(forward).normalized()
                camera.location=center+offset
                camera.rotation_euler=Matrix((right,up,-forward)).transposed().to_euler()
            scene.render.resolution_x=size;scene.render.resolution_y=size
            scene.render.filepath=str(folder/f'{tag}.png');bpy.ops.render.render(write_still=True)
        for obj in objects:bpy.data.objects.remove(obj,do_unlink=True)
    suffix='_upright_turns' if a.upright_turns else ''
    (out/f'protocol_{a.only or "all"}{suffix}.json').write_text(json.dumps(dict(
        shared_camera=True,reference_only_camera_bounds=True,canonical_reference_coordinates=True,
        prediction_transform='inverse(saved reference_to_reconstruction); no ICP/rescaling/recentering',
        appearance=('Explicit per-object diagnostic colors from review config; not recovered material'
                    if any(e.get('part_colors') for e in cfg['assets']) else
                    'stored texture emission, no colour correction or GT texture transfer'),
        geometry='uniform gray studio shading',GT_evaluation_only=True,
        orbit_axis='reference longitudinal Y; up=+Y' if a.upright_turns else 'reference +Z',
        rendered_tags=[v[0] for v in views],
        center=list(center),ortho_scale=extent*1.5,mesh_sha256=hashes),indent=2))


if __name__=='__main__':main()
