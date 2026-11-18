"""Blender experiment: isolate atlas filtering from pose and shape errors.

An acquired crop is projected onto an exact subdivided plane. Compare its
direct continuous UV image with our ordinary triangle-tile baker. This is a
synthetic renderer diagnostic, never a reconstruction or Agent success.
"""
import argparse,json,sys,hashlib
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix

sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'src')]
from blender_observed_texture import bake_observed_texture


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--image',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--prior-only',action='store_true')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    image=bpy.data.images.load(str(a.image.resolve()));w,h=image.size
    scene=bpy.context.scene;scene.render.engine='BLENDER_EEVEE_NEXT';scene.eevee.taa_render_samples=32
    scene.view_settings.view_transform='Standard';scene.view_settings.look='None';scene.render.film_transparent=True
    scene.render.resolution_percentage=100
    bpy.ops.object.camera_add(location=(0,0,.1));camera=bpy.context.object
    camera.rotation_euler=(0,0,0);camera.data.type='ORTHO';camera.data.ortho_scale=.04;camera.data.clip_start=.001;scene.camera=camera
    axis=np.linspace(-.019,.019,65);x,y=np.meshgrid(axis,axis);vertices=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    faces=[]
    for j in range(64):
        for i in range(64):
            t=j*65+i;faces.extend([[t,t+1,t+66],[t,t+66,t+65]])
    mesh=bpy.data.meshes.new('exact_plane');mesh.from_pydata(vertices.tolist(),[],faces);mesh.update()
    obj=bpy.data.objects.new('Plane',mesh);bpy.context.collection.objects.link(obj)
    uv=mesh.uv_layers.new(name='Continuous')
    for face in mesh.polygons:
        for li in face.loop_indices:
            v=mesh.vertices[mesh.loops[li].vertex_index].co
            uv.data[li].uv=(.5+v.x/.04,.5+v.y/.04)
    mat=bpy.data.materials.new('source');mat.use_nodes=True;nt=mat.node_tree;nt.nodes.clear()
    tex=nt.nodes.new('ShaderNodeTexImage');tex.image=image
    emit=nt.nodes.new('ShaderNodeEmission');output=nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(tex.outputs['Color'],emit.inputs['Color']);nt.links.new(emit.outputs[0],output.inputs['Surface']);mesh.materials.append(mat)
    def render(name):
        for size in (256,512,1024):
            scene.render.resolution_x=size;scene.render.resolution_y=round(size*h/w)
            scene.render.filepath=str(out/(name+'_'+str(size)+'.png'));bpy.ops.render.render(write_still=True)
    render('continuous')
    np.save(out/'depth.npy',np.full((h,w),.1));np.save(out/'mask.npy',np.ones((h,w),bool))
    record=dict(rgb=str(a.image.resolve()),depth_npy=str(out/'depth.npy'),mask_npy=str(out/'mask.npy'),
        intrinsics=[w*.1/.04,w*.1/.04,w/2,h/2],camera_pos_xyz=[0,0,.1],camera_quat_wxyz=[0,1,0,0],
        object_pos_xyz=[0,0,0],object_quat_wxyz=[1,0,0,0],phase='pregrasp',registration_valid=True,tracking_confidence=1.)
    # Rectangular source image and orthographic render share the same physical
    # pixel scale in X/Y. Keep only the common interior in later comparisons.
    report=bake_observed_texture([obj],[] if a.prior_only else [record],out,quality='coherent_clean',prior_only=a.prior_only)
    render('triangle_tiles')
    (out/'protocol.json').write_text(json.dumps(dict(source_image_sha256=hashlib.sha256(a.image.read_bytes()).hexdigest(),
        source_size=[w,h],plane_triangles=len(faces),identity_pose_and_exact_plane=True,prior_only=a.prior_only,
        GT_asset_read=False,API_calls=0,source_rgb_is_acquired_crop=True,
        atlas=report,scope=__doc__),indent=2))


if __name__=='__main__':main()
