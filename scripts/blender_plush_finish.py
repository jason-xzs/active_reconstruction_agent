"""Transfer the supplied web asset's surface recipe to an RGB-only agent model.

Trusted offline Blender entry. Uses the input scene's shapes, an acquired RGB
swatch, volume union and area-sampled polygon pile. No web geometry/texture or
target asset enters this operation. The recipe is an explicit plush prior.
"""
import argparse,hashlib,json,math,sys
from pathlib import Path
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--spec',type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);spec=json.loads(a.spec.read_text())
    source=a.source.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    inputs=out/'inputs';inputs.mkdir(exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(source/'scene.blend'))
    bpy.context.preferences.filepaths.save_version=0
    numerical_repairs=[]
    for obj in bpy.data.objects:
        if obj.type!='MESH':continue
        obj.data.calc_loop_triangles()
        degenerate=sum(t.area<1e-20 for t in obj.data.loop_triangles)
        if not degenerate:continue
        # Lat-long pads can contain a duplicate vertex ring at each pole.
        # Weld numerical duplicates only; no smoothing, hole fill or scale fit.
        bm=bmesh.new()
        try:
            bm.from_mesh(obj.data);bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1e-10)
            bmesh.ops.dissolve_degenerate(bm,edges=list(bm.edges),dist=1e-10)
            bm.normal_update();bm.to_mesh(obj.data);obj.data.update()
        finally:bm.free()
        obj.data.calc_loop_triangles()
        remaining=sum(t.area<1e-20 for t in obj.data.loop_triangles)
        if remaining:raise ValueError('Unresolved zero-area faces in '+obj.name)
        numerical_repairs.append({'object':obj.name,'zero_area_triangles_before':degenerate,'after':remaining,'weld_tolerance_m':1e-10})
    requested=spec['body_objects'];body_parts=[bpy.data.objects[n] for n in requested]
    if len(body_parts)<2 or any(o.type!='MESH' for o in body_parts):raise ValueError('Explicit mesh part list required')
    for name in spec['replace_objects']:
        bpy.data.objects.remove(bpy.data.objects[name],do_unlink=True)
    def active(obj):
        bpy.ops.object.select_all(action='DESELECT');obj.select_set(True);bpy.context.view_layer.objects.active=obj
    def apply(obj,modifier):
        active(obj);bpy.ops.object.modifier_apply(modifier=modifier.name)
    # Preserve source parameters externally; evaluate a continuous render shell.
    # The original agent scene is untouched and remains the parametric checkpoint.
    bpy.ops.object.select_all(action='DESELECT')
    for obj in body_parts:
        world=obj.matrix_world.copy();obj.parent=None;obj.matrix_world=world;obj.select_set(True)
    bpy.context.view_layer.objects.active=body_parts[0];bpy.ops.object.join()
    body=bpy.context.object;body.name='Continuous plush shell from fitted agent parts'
    bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
    voxel=float(spec.get('voxel_m',.00055))
    if not .0002<=voxel<=.002:raise ValueError('Invalid plush remesh resolution')
    rem=body.modifiers.new('Union of fitted construction volumes','REMESH');rem.mode='VOXEL';rem.voxel_size=voxel;rem.use_smooth_shade=True;apply(body,rem)
    sm=body.modifiers.new('Soft construction junctions','SMOOTH');sm.factor=.45;sm.iterations=3;apply(body,sm)
    sub=body.modifiers.new('Continuous stuffed surface','SUBSURF');sub.levels=1;apply(body,sub)
    for polygon in body.data.polygons:polygon.use_smooth=True
    # One actual RGB swatch, repeated as a material PRIOR. It is not a recovered
    # spatial back texture, and its photographed illumination is not removed.
    swatch=Path(spec['swatch'])
    swatch=(source/swatch).resolve() if not swatch.is_absolute() else swatch.resolve()
    if not swatch.is_relative_to(source/'inputs'):raise ValueError('Swatch must be a declared acquired-RGB input')
    im=bpy.data.images.load(str(swatch));im.name='Acquired RGB plush swatch, inferred repetition';im.pack()
    material=bpy.data.materials.new('RGB sampled continuous plush material');material.use_nodes=True
    nt=material.node_tree;bs=nt.nodes.get('Principled BSDF');bs.inputs['Roughness'].default_value=.94;bs.inputs['Sheen Weight'].default_value=.12
    tex=nt.nodes.new('ShaderNodeTexImage');tex.image=im;tex.extension='REPEAT';nt.links.new(tex.outputs['Color'],bs.inputs['Base Color'])
    bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.20;bump.inputs['Distance'].default_value=.0004
    nt.links.new(tex.outputs['Color'],bump.inputs['Height']);nt.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    body.data.materials.clear();body.data.materials.append(material)
    active(body);bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=1.1519,island_margin=.012);bpy.ops.object.mode_set(mode='OBJECT')
    for loop in body.data.uv_layers.active.data:loop.uv*=7
    # Surface-area sampling of the UNION avoids buried independent shell pile.
    body.data.calc_loop_triangles();v=np.array([v.co[:] for v in body.data.vertices]);normals=np.array([v.normal[:] for v in body.data.vertices])
    tri=np.array([t.vertices[:] for t in body.data.loop_triangles]);tv=v[tri]
    area=np.linalg.norm(np.cross(tv[:,1]-tv[:,0],tv[:,2]-tv[:,0]),axis=1)*.5
    count=int(spec.get('curl_count',22000))
    if not 1000<=count<=30000:raise ValueError('Invalid pile count')
    rng=np.random.default_rng(34);ids=rng.choice(len(tri),count,p=area/area.sum())
    b=rng.random((count,2));flip=b.sum(1)>1;b[flip]=1-b[flip];weights=np.c_[1-b.sum(1),b]
    points=(tv[ids]*weights[:,:,None]).sum(1);ns=(normals[tri[ids]]*weights[:,:,None]).sum(1);ns/=np.linalg.norm(ns,axis=1)[:,None]
    # Exclusions use current detail meshes, not hand-written teddy coordinates.
    exclusion=[]
    for name in spec['detail_objects']:
        obj=bpy.data.objects[name];obj.data.calc_loop_triangles()
        verts=[obj.matrix_world@v.co for v in obj.data.vertices]
        exclusion.append(BVHTree.FromPolygons(verts,[t.vertices[:] for t in obj.data.loop_triangles],all_triangles=True))
    palette=[];median=np.array(spec['swatch_median_srgb'])
    for i in range(9):
        color=np.clip(median*(.76+i*.055),0,1);linear=np.where(color<=.04045,color/12.92,((color+.055)/1.055)**2.4)
        mat=bpy.data.materials.new('Sampled plush strand '+str(i));mat.use_nodes=True;mat.diffuse_color=(*linear,1)
        node=mat.node_tree.nodes.get('Principled BSDF');node.inputs['Base Color'].default_value=(*linear,1);node.inputs['Roughness'].default_value=.91
        palette.append(mat)
    vertices=[];faces=[];materials=[];skipped=0
    for point,normal in zip(points,ns):
        point=Vector(point);normal=Vector(normal)
        if any((hit:=tree.find_nearest(point)) is not None and hit[0] is not None and hit[3]<.0012 for tree in exclusion):skipped+=1;continue
        ref=Vector((0,0,1)) if abs(normal.z)<.9 else Vector((1,0,0));u=normal.cross(ref).normalized();v=normal.cross(u)
        angle=float(rng.random()*math.tau);u,v=u*math.cos(angle)+v*math.sin(angle),-u*math.sin(angle)+v*math.cos(angle)
        length=float(rng.uniform(.0007,.0015));curl=float(rng.uniform(.00023,.00055));radius=float(rng.uniform(.00010,.00018))
        phase=float(rng.uniform(-.5,.5));cycles=float(rng.uniform(.75,1.35));points=[];segments=8;sides=3
        for k in range(segments):
            t=k/(segments-1);angle=t*cycles*math.tau+phase
            bend=(u*(math.sin(angle)-math.sin(phase))+v*(math.cos(angle)-math.cos(phase)))*curl
            points.append(point+normal*(-.0002+length*(.85*t+.25*math.sin(t*math.pi)))+bend*(.35+.65*math.sin(t*math.pi/2)))
        offset=len(vertices);mi=int(rng.choice(9,p=[.025,.045,.075,.13,.21,.23,.16,.09,.035]))
        for k,pt in enumerate(points):
            tangent=(points[min(k+1,segments-1)]-points[max(k-1,0)]).normalized();tu=tangent.cross(normal)
            if tu.length<.0001:tu=u.copy()
            tu.normalize();tv=tangent.cross(tu);r=radius*(1-.58*(k/(segments-1))**2)
            for j in range(sides):
                a0=j*math.tau/sides;vertices.append(pt+(tu*math.cos(a0)+tv*math.sin(a0))*r)
        for k in range(segments-1):
            for j in range(sides):faces.append((offset+k*sides+j,offset+k*sides+(j+1)%sides,offset+(k+1)*sides+(j+1)%sides,offset+(k+1)*sides+j));materials.append(mi)
        faces.extend([(offset+2,offset+1,offset),(offset+21,offset+22,offset+23)]);materials.extend([mi,mi])
    mesh=bpy.data.meshes.new('Area sampled closed polygon curls');mesh.from_pydata(vertices,[],faces);mesh.update()
    fur=bpy.data.objects.new('Plush surface detail',mesh);bpy.context.collection.objects.link(fur)
    for mat in palette:mesh.materials.append(mat)
    for face,mi in zip(mesh.polygons,materials):face.material_index=mi;face.use_smooth=True
    body['source']='RGB-fitted Astra part construction, continuous render shell'
    body['appearance_inferred']='Photographed swatch repeated on inferred regions, not recovered exact back pattern'
    bpy.ops.wm.save_as_mainfile(filepath=str(inputs/'prior_scene.blend'))
    import shutil
    for file in (source/'inputs').iterdir():
        if file.is_file() and file.name!='prior_scene.blend':shutil.copy2(file,inputs/file.name)
    calibration=json.loads((inputs/'cameras.json').read_text());calibration.update(appearance_mode='authored',constant_color_fastpath=True,
        retained_scene={'filename':'prior_scene.blend','sha256':hashlib.sha256((inputs/'prior_scene.blend').read_bytes()).hexdigest()})
    calibration.pop('edit_contract',None);calibration.pop('measurement_mesh',None)
    (inputs/'cameras.json').write_text(json.dumps(calibration,indent=2));(out/'code.py').write_text('# Retain the completed RGB-only procedural surface.\n')
    (out/'finish_report.json').write_text(json.dumps({'GT_used_for_generation':False,'web_geometry_or_texture_used':False,
        'recipe_source':'User-supplied web/rebuild_teddy.py: union, surface-area pile sampling, observed material swatch',
        'source_scene_sha256':hashlib.sha256((source/'scene.blend').read_bytes()).hexdigest(),'swatch_sha256':hashlib.sha256(swatch.read_bytes()).hexdigest(),
        'spec':spec,'curl_strands':count-skipped,'body_vertices':len(body.data.vertices),'numerical_topology_repairs':numerical_repairs,
        'inferred_regions':'Material repetition and fine fur everywhere; exact unseen back pattern is not measured'},indent=2))
    # Reuse calibrated executor/export instead of introducing a second renderer.
    wrapper=Path(__file__).with_name('blender_viga_render.py')
    sys.argv=['blender','--',str(out/'code.py'),str(out/'renders'),str(out/'scene.blend'),str(inputs/'cameras.json')]
    exec(compile(wrapper.read_text(),str(wrapper),'exec'),{'__name__':'__main__','__file__':str(wrapper)})


if __name__=='__main__':main()
