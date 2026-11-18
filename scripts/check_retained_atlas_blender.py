"""Real Blender regression for an authored thin line in a retained UV atlas."""
import json,sys
from pathlib import Path
import bpy
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from blender_observed_texture import portable_authored_metric_atlas,portable_constant_materials,linear_to_srgb


def main():
    out=Path(sys.argv[sys.argv.index('--')+1]);out.mkdir(parents=True,exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh=bpy.data.meshes.new('triangle');mesh.from_pydata([(0,0,0),(1,0,0),(0,1,0)],[],[(0,1,2)])
    obj=bpy.data.objects.new('triangle',mesh);bpy.context.collection.objects.link(obj)
    layer=mesh.uv_layers.new(name='ObservedRGB');layer.active_render=True
    uv=np.array([[8.5,8.5],[119.5,8.5],[8.5,119.5]])/128
    for item,coord in zip(layer.data,uv):item.uv=coord
    mat=bpy.data.materials.new('authored');mat.use_nodes=True;mesh.materials.append(mat)
    nodes=mat.node_tree.nodes;nodes.clear();links=mat.node_tree.links
    image=bpy.data.images.new('source',width=128,height=128,alpha=True)
    image.colorspace_settings.name='sRGB';pixels=np.full((128,128,4),.8,np.float32);pixels[:,:,3]=1
    pixels[15:65,45:47,:3]=.08;image.pixels.foreach_set(pixels.ravel())
    tex=nodes.new('ShaderNodeTexImage');tex.image=image
    mult=nodes.new('ShaderNodeMixRGB');mult.blend_type='MULTIPLY'
    mult.inputs[0].default_value=1;mult.inputs[2].default_value=(.7,.7,.7,1)
    links.new(tex.outputs['Color'],mult.inputs[1])
    emission=nodes.new('ShaderNodeEmission');links.new(mult.outputs[0],emission.inputs['Color'])
    output=nodes.new('ShaderNodeOutputMaterial');links.new(emission.outputs[0],output.inputs['Surface'])
    before=np.array([v.co[:] for v in mesh.vertices]);before_uv=np.array([v.uv[:] for v in layer.data])
    assert not portable_constant_materials([obj],out,allow_uv_image=True)
    assert portable_authored_metric_atlas([obj],out)
    assert np.array_equal(before,np.array([v.co[:] for v in mesh.vertices]))
    assert np.array_equal(before_uv,np.array([v.uv[:] for v in layer.data]))
    atlas=next(n.image for n in obj.data.materials[0].node_tree.nodes if n.type=='TEX_IMAGE')
    values=np.empty(128*128*4,np.float32);atlas.pixels.foreach_get(values);values=values.reshape(128,128,4)
    # A two-pixel marking must survive the nontrivial shader bake. A constant
    # material fallback or tiny eight-pixel triangle atlas would erase it.
    dark=float(values[20:55,45:47,:3].mean());light=float(values[20:55,40:42,:3].mean())
    assert light-dark>.4,(light,dark)
    assert list(atlas.size)==[128,128]
    report=dict(real_Blender=True,API_calls=0,geometry_unchanged=True,UV_unchanged=True,
        texture_size=[128,128],thin_line_contrast=light-dark,quality_acceptance=False)
    (out/'regression.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
