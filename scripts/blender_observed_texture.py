"""Bake only acquired RGB onto agent geometry, with mask/depth visibility checks.

Run inside Blender. Produces a view-conditioned appearance texture (not intrinsic
albedo); unknown texels keep the agent's material. Never reads the source asset.
"""
import json,math,sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def linear_to_srgb(rgb):
    rgb=np.clip(rgb,0,1)
    return np.where(rgb<=.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055)


def quat_matrix(q):
    from mathutils import Quaternion
    return np.asarray(Quaternion(q).to_matrix())


def normalize_surface_colour(points,normals,colours,field,payload):
    """Use exactly the same supported irradiance in label costs and the atlas."""
    if not len(points):return colours.copy()
    distance=np.empty((len(points),4));near=np.empty((len(points),4),dtype=np.int64)
    for start in range(0,len(points),16384):
        stop=min(start+16384,len(points))
        neighbors=[payload['tree'].find_n(point,4) for point in points[start:stop]]
        distance[start:stop]=[[item[2] for item in row] for row in neighbors]
        near[start:stop]=[[item[1] for item in row] for row in neighbors]
    facing=(payload['normals'][near]*normals[:,None]).sum(axis=2)>.5
    weights=np.where((distance<.003)&facing,1/np.maximum(distance,.0001),0)
    total=weights.sum(axis=1);supported=total>0
    irradiance=payload['irradiance'][field['view_index']][near]
    if irradiance.ndim==3:
        shade=(irradiance*weights[:,:,None]).sum(axis=1)/np.maximum(total[:,None],1e-9)
    else:shade=((irradiance*weights).sum(axis=1)/np.maximum(total,1e-9))[:,None]
    result=colours.copy();gain=np.clip(1/np.maximum(shade[supported],1e-6),.4,2.5)
    rgb=result[supported]
    linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    result[supported]=linear_to_srgb(linear*gain)
    return result


def portable_constant_materials(meshes, output, *, allow_uv_image=False):
    """Exact constants or one existing UV image, without a triangle bake atlas.

    Preflight EVERY used material before mutation. Linked colors other than an
    explicitly enabled direct UV image, alpha, mixed/unsupported shaders fall
    back to the existing baker.
    Like the normal portable export this represents base color, not full BRDF.
    The caller saves the editable native scene before calling this function.
    """
    colors={};textures={};images=set();uv_names={};object_uvs={}
    slots=[(obj,list(obj.data.materials),[p.material_index for p in obj.data.polygons]) for obj in meshes]
    for obj,materials,_ in slots:
        if not materials or any(m is None for m in materials):return False
        for material in materials:
            if material in textures and not obj.data.uv_layers.active:return False
            if material in colors:continue
            color=list(material.diffuse_color)
            if material.use_nodes:
                out=next((n for n in material.node_tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output),None)
                if out is None or len(out.inputs['Surface'].links)!=1:return False
                node=out.inputs['Surface'].links[0].from_node
                if node.type=='BSDF_PRINCIPLED':
                    base=node.inputs['Base Color'];alpha=node.inputs['Alpha']
                    if alpha.is_linked or alpha.default_value!=1:return False
                elif node.type=='EMISSION':
                    if node.inputs['Strength'].is_linked or abs(node.inputs['Strength'].default_value-1.)>1e-8:return False
                    base=node.inputs['Color']
                else:return False
                if base.is_linked:
                    if not allow_uv_image or len(base.links)!=1:return False
                    tex=base.links[0].from_node
                    if tex.type!='TEX_IMAGE' or tex.image is None or not obj.data.uv_layers.active:return False
                    if base.links[0].from_socket.name!='Color' or tex.projection!='FLAT' or tex.extension!='REPEAT':return False
                    uv_name=None
                    if tex.inputs['Vector'].is_linked:
                        link=tex.inputs['Vector'].links[0];uv_node=link.from_node
                        if len(tex.inputs['Vector'].links)!=1 or uv_node.type!='UVMAP' or uv_node.from_instancer:return False
                        uv_name=uv_node.uv_map
                    if tex.image.source not in ('FILE','GENERATED') or tex.image.colorspace_settings.name!='sRGB':return False
                    if tex.interpolation!='Linear' or tex.image.is_float:return False
                    textures[material]=tex;images.add(tex.image);uv_names[material]=uv_name
                color=list(base.default_value)
            if len(color)!=4 or not np.isfinite(color).all() or color[3]!=1:return False
            colors[material]=color
    for obj,materials,_ in slots:
        required=set()
        for material in materials:
            if material not in textures:continue
            name=uv_names[material]
            layer=obj.data.uv_layers.get(name) if name else next((u for u in obj.data.uv_layers if u.active_render),None)
            if layer is None:return False
            required.add(layer.name)
        # OBJ has one UV per exported corner. Mixed named mappings require a
        # real bake; do not silently reinterpret them using the active layer.
        if len(required)>1:return False
        if required:object_uvs[obj]=next(iter(required))
    # One shared texture.png keeps the existing atomic checkpoint file contract.
    if len(images)>1:return False
    output=Path(output)
    if images:
        source=next(iter(images));source.filepath_raw=str(output/'texture.png');source.file_format='PNG';source.save()
    replacements={}
    portable=[]
    for index,(material,color) in enumerate(colors.items()):
        m=bpy.data.materials.new('PortableBaseColor_'+str(index));m.use_nodes=True;m.diffuse_color=color
        nodes=m.node_tree.nodes;nodes.clear()
        emit=nodes.new('ShaderNodeEmission');emit.inputs['Color'].default_value=color
        if material in textures:
            src=textures[material];tex=nodes.new('ShaderNodeTexImage');tex.image=src.image
            tex.interpolation=src.interpolation;tex.extension=src.extension;tex.projection=src.projection
            m.node_tree.links.new(tex.outputs['Color'],emit.inputs['Color'])
        out=nodes.new('ShaderNodeOutputMaterial');m.node_tree.links.new(emit.outputs[0],out.inputs['Surface'])
        replacements[material]=m
        portable.append({'name':m.name,'source_name':material.name,'base_color_linear':color,'image':'texture.png' if material in textures else None})
    for obj,materials,indices in slots:
        if obj in object_uvs:
            name=object_uvs[obj]
            obj.data.uv_layers.active_index=list(obj.data.uv_layers.keys()).index(name)
            obj.data.uv_layers[name].active_render=True
        obj.data.materials.clear()
        for material in materials:obj.data.materials.append(replacements[material])
        for polygon,index in zip(obj.data.polygons,indices):polygon.material_index=index
    if not images:(output/'texture.png').unlink(missing_ok=True)
    (output/'texture_report.json').write_text(json.dumps({'mode':'authored_UV_and_constant_base_color_without_atlas' if images else 'authored_constant_base_color_without_atlas',
        'RGB_reprojected':False,'constant_materials':len(colors)-len(textures),'UV_image_materials':len(textures),'atlas_pixels':0,'portable_materials':portable,
        'existing_image_size_wh':list(next(iter(images)).size) if images else None,'existing_image_resampled':False,
        'scope':'Exact existing UV image and constant base colors retained for portable export; native scene retains original shaders. No BRDF or observed coverage inferred.'},indent=2))
    return True


def portable_authored_metric_atlas(meshes, output):
    """Bake shader edits in the verified existing atlas, keeping UV and size.

    Direct image materials use portable_constant_materials first. This handles
    authored color-node edits without shrinking their source atlas to 8 pixels
    per triangle. Unsupported UV layouts fall back without changing the scene.
    The native checkpoint has already been saved by the caller.
    """
    from geometry.retained_texture_atlas import retained_metric_layout,retained_mixed_layout
    from geometry.metric_texture_atlas import fill_metric_gutters
    uv_names=set();triangles=[];sizes=set()
    for obj in meshes:
        if obj.modifiers or not obj.data.uv_layers.active:return False
        layer=obj.data.uv_layers.active;uv_names.add(layer.name)
        if not layer.active_render:return False
        for poly in obj.data.polygons:
            if len(poly.loop_indices)!=3:return False
            triangles.append([layer.data[i].uv[:] for i in poly.loop_indices])
        for mat in obj.data.materials:
            if mat is None or not mat.use_nodes:return False
            for node in mat.node_tree.nodes:
                if node.type=='TEX_IMAGE' and node.image is not None:
                    w,h=node.image.size
                    if w!=h:return False
                    sizes.add(w)
    if len(uv_names)!=1 or not sizes:return False
    size=max(sizes);layout=retained_metric_layout(triangles,size);mixed=None
    if layout is None:
        mixed=retained_mixed_layout(triangles,size,isolate_overlaps=True)
        if mixed is None:return False
        layout=mixed['origins'],mixed['tiles']
    uv_name=next(iter(uv_names));origins,tiles=layout
    if mixed and 'destination_uvs' in mixed:
        uv_name='RetainedPhotoBake'
        while any(obj.data.uv_layers.get(uv_name) for obj in meshes):uv_name+='_Next'
        offset=0
        for obj in meshes:
            source_layer=obj.data.uv_layers.active
            layer=obj.data.uv_layers.new(name=uv_name)
            for poly in obj.data.polygons:
                for loop,coord in zip(poly.loop_indices,mixed['destination_uvs'][offset]):layer.data[loop].uv=coord
                offset+=1
            source_layer.active_render=True
    rgb,prior_report=bake_material_prior(meshes,uv_name,size)
    atlas=np.ones((size,size,4),np.float32);atlas[...,:3]=rgb
    del rgb
    fill_metric_gutters(atlas,origins,tiles)
    image=bpy.data.images.new('AuthoredMetricAtlas',width=size,height=size,alpha=True)
    image.colorspace_settings.name='sRGB';image.pixels.foreach_set(atlas.reshape(-1))
    image.filepath_raw=str(Path(output)/'texture.png');image.file_format='PNG';image.save();image.pack()
    material=bpy.data.materials.new('AuthoredMetricAtlas_Unlit');material.use_nodes=True
    nodes=material.node_tree.nodes;nodes.clear()
    tex=nodes.new('ShaderNodeTexImage');tex.image=image
    emission=nodes.new('ShaderNodeEmission');out=nodes.new('ShaderNodeOutputMaterial')
    material.node_tree.links.new(tex.outputs['Color'],emission.inputs['Color'])
    material.node_tree.links.new(emission.outputs[0],out.inputs['Surface'])
    for obj in meshes:
        obj.data.uv_layers.active=obj.data.uv_layers[uv_name]
        obj.data.uv_layers[uv_name].active_render=True
        obj.data.materials.clear();obj.data.materials.append(material)
        for poly in obj.data.polygons:poly.material_index=0
    (Path(output)/'texture_report.json').write_text(json.dumps(dict(
        mode='authored_color_baked_in_retained_mixed_atlas' if mixed else 'authored_color_baked_in_retained_metric_atlas',RGB_reprojected=False,
        texture_size=size,existing_image_size_wh=[size,size],existing_UV_preserved=not bool(mixed and 'destination_uvs' in mixed),
        isolated_overlap_faces=mixed.get('isolated_overlap_faces',0) if mixed else 0,
        existing_image_resampled=True,geometry_modified=False,GT_read=False,
        atlas_triangles=len(triangles),tile_counts={str(t):int((tiles==t).sum()) for t in np.unique(tiles)},
        native_photo_triangles=mixed['photo_triangles'] if mixed else 0,
        UV_validation='Nonoverlapping photo interiors and separated metric gutters' if mixed else 'Disjoint metric tiles',
        material_prior=prior_report,
        scope='Authored shader colors baked at retained atlas size and UV coordinates with disjoint gutters. '
              'Baking still samples the shader; this is not byte-exact texture preservation, a new photograph, '
              'BRDF recovery, or appearance acceptance.'),indent=2))
    return True


def sample_simple_image_prior(meshes,faces,sample_faces,sample_bary):
    """Resample a plain packed emission image without a full Cycles UV bake.

    Return None for arbitrary shader graphs. No material, UV or geometry is
    changed here. Only this explicitly supported graph has identical meaning.
    """
    from geometry.rgb_texture_selection import sample_repeat_image
    mapping={};images={};uvs=[];owners=[]
    for obj in meshes:
        for material in obj.data.materials:
            if material in mapping:continue
            if material is None or not material.use_nodes:return None
            root=next((n for n in material.node_tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output),None)
            if root is None or len(root.inputs['Surface'].links)!=1:return None
            shader=root.inputs['Surface'].links[0].from_node
            if (shader.type!='EMISSION' or shader.inputs['Strength'].is_linked
                    or abs(shader.inputs['Strength'].default_value-1.)>1e-8 or len(shader.inputs['Color'].links)!=1):return None
            link=shader.inputs['Color'].links[0];texture=link.from_node
            if (texture.type!='TEX_IMAGE' or link.from_socket.name!='Color' or texture.image is None
                    or texture.projection!='FLAT' or texture.extension!='REPEAT' or texture.interpolation!='Linear'
                    or texture.image.colorspace_settings.name!='sRGB' or texture.image.is_float):return None
            vector=texture.inputs['Vector'];uv_name=None
            if vector.is_linked:
                node=vector.links[0].from_node
                if node.type!='UVMAP' or node.from_instancer:return None
                uv_name=node.uv_map
            mapping[material]=(texture.image,uv_name)
    for obj,poly,vertices,color in faces:
        if not obj.data.materials:return None
        image,name=mapping[obj.data.materials[poly.material_index]]
        layer=obj.data.uv_layers.get(name) if name else next((u for u in obj.data.uv_layers if u.active_render),None)
        if layer is None:return None
        uvs.append([layer.data[i].uv[:] for i in poly.loop_indices])
        if image not in images:
            w,h=image.size;pixels=np.empty(w*h*4,np.float32);image.pixels.foreach_get(pixels)
            images[image]=(len(images),pixels.reshape(h,w,4)[:,:,:3].copy())
        owners.append(images[image][0])
    uvs=np.asarray(uvs);owners=np.asarray(owners)
    rgb=np.empty((len(sample_faces),3),np.float32)
    for start in range(0,len(sample_faces),65536):
        end=min(start+65536,len(sample_faces));ids=sample_faces[start:end]
        uv=np.einsum('ni,nij->nj',sample_bary[start:end],uvs[ids])
        for image_id,pixels in images.values():
            use=owners[ids]==image_id
            rgb[start:end][use]=sample_repeat_image(pixels,uv[use])
    return rgb,dict(mode='plain_emission_image_prior_bilinear_resampling',
        original_UV_preserved_during_sampling=True,images=len(images),surface_samples=len(rgb),
        full_Cycles_bake_avoided=True,scope='Existing sRGB emission image only; no correction, new photography or quality verdict.')


def bake_material_prior(meshes,uv_name,size):
    """Resample authored base color before replacing UVs/materials with RGB.

    The original render UV stays active for texture evaluation; bake uv_layer
    names the destination explicitly. Unsupported shader compositions fail
    instead of silently replacing a procedural/UV texture with diffuse_color.
    """
    scene=bpy.context.scene;engine=scene.render.engine
    samples=scene.cycles.samples;device=scene.cycles.device
    slots=[(obj,list(obj.data.materials),[p.material_index for p in obj.data.polygons]) for obj in meshes];temporary=[]
    selected=list(bpy.context.selected_objects);active=bpy.context.view_layer.objects.active
    image=bpy.data.images.new('AgentPriorBake',width=size,height=size,alpha=True,float_buffer=True)
    kinds=set()
    try:
        for obj,materials,indices in slots:
            obj.data.materials.clear()
            for source in materials or [None]:
                material=source.copy() if source else bpy.data.materials.new('AgentPriorDefault')
                temporary.append(material);material.use_nodes=True;nodes=material.node_tree.nodes;links=material.node_tree.links
                out=next((n for n in nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output),None)
                if out is None:raise ValueError('Agent material has no active shader output')
                root=out.inputs['Surface'].links[0].from_node if out.inputs['Surface'].is_linked else None
                emission=nodes.new('ShaderNodeEmission')
                if source is None or not source.use_nodes:
                    emission.inputs['Color'].default_value=source.diffuse_color if source else (.4,.25,.15,1)
                    kinds.add('diffuse_color')
                else:
                    def color_shader(node):
                        if node is None:raise ValueError('Unconnected authored surface shader')
                        kinds.add(node.type)
                        if node.type in ('MIX_SHADER','ADD_SHADER'):
                            combined=nodes.new('ShaderNodeMixShader' if node.type=='MIX_SHADER' else 'ShaderNodeAddShader')
                            start=1 if node.type=='MIX_SHADER' else 0
                            if start:
                                factor=node.inputs[0]
                                if factor.is_linked:links.new(factor.links[0].from_socket,combined.inputs[0])
                                else:combined.inputs[0].default_value=factor.default_value
                            for index in (start,start+1):
                                branch=node.inputs[index]
                                if not branch.is_linked:raise ValueError('Unconnected authored shader branch')
                                links.new(color_shader(branch.links[0].from_node),combined.inputs[index])
                            return combined.outputs[0]
                        socket={'BSDF_PRINCIPLED':'Base Color','BSDF_DIFFUSE':'Color','EMISSION':'Color'}.get(node.type)
                        if socket is None:raise ValueError('Unsupported agent prior shader; explicitly bake its base color before RGB projection')
                        color=node.inputs[socket];converted=nodes.new('ShaderNodeEmission')
                        if color.is_linked:links.new(color.links[0].from_socket,converted.inputs['Color'])
                        else:converted.inputs['Color'].default_value=color.default_value
                        if node.type=='EMISSION':
                            strength=node.inputs['Strength']
                            if strength.is_linked:links.new(strength.links[0].from_socket,converted.inputs['Strength'])
                            else:converted.inputs['Strength'].default_value=strength.default_value
                        return converted.outputs[0]
                    links.new(color_shader(root),out.inputs['Surface'])
                if source is None or not source.use_nodes:links.new(emission.outputs[0],out.inputs['Surface'])
                destination=nodes.new('ShaderNodeTexImage');destination.image=image;nodes.active=destination
                obj.data.materials.append(material)
            for poly,index in zip(obj.data.polygons,indices):poly.material_index=index
        scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=1
        bpy.ops.object.select_all(action='DESELECT')
        for obj in meshes:obj.select_set(True)
        bpy.context.view_layer.objects.active=meshes[0]
        # UV vertices lie on texel centers. Rasterization excludes some exact
        # triangle-edge centers; without dilation these remain black, then the
        # atlas gutter step spreads them into visible cracks on every face.
        bpy.ops.object.bake(type='EMIT',uv_layer=uv_name,use_clear=True,margin=2,margin_type='EXTEND')
        values=np.empty(size*size*4,np.float32);image.pixels.foreach_get(values)
        rgb=linear_to_srgb(values.reshape(size,size,4)[...,:3])
        return rgb,{'mode':'authored_base_color_baked_before_RGB','shader_types':sorted(kinds),
            'original_UV_preserved_during_bake':True,'lighting_or_BRDF_preserved':False}
    finally:
        for obj,materials,indices in slots:
            obj.data.materials.clear()
            for material in materials:obj.data.materials.append(material)
            for poly,index in zip(obj.data.polygons,indices):poly.material_index=index
        for material in temporary:bpy.data.materials.remove(material)
        bpy.data.images.remove(image)
        scene.render.engine=engine;scene.cycles.samples=samples;scene.cycles.device=device
        bpy.ops.object.select_all(action='DESELECT')
        for obj in selected:obj.select_set(True)
        bpy.context.view_layer.objects.active=active


def transfer_surface_appearance(meshes, specification, output):
    """Transfer a frozen generated atlas onto an edited surface, without retexturing.

    Both surfaces must share metric coordinates. Correspondence is local and
    orientation gated; new/unsupported patches keep their current material.
    This preserves appearance, not material truth or measured surface coverage.
    """
    import hashlib
    import sys
    from mathutils.bvhtree import BVHTree
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from geometry.rgb_texture_selection import transfer_correspondence_weights,rasterize_uv_triangle
    path=Path(specification['scene'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=specification['sha256']:
        raise ValueError('Appearance donor changed')
    radius=float(specification.get('max_distance_m',.0015))
    angle=float(specification.get('max_normal_angle_deg',60.))
    if not 0<radius<=.01 or not 0<angle<90:raise ValueError('Invalid local transfer bounds')

    def extract(objects):
        vertices=[];uvs=[];normals=[];image=None
        for obj in objects:
            if obj.modifiers:raise ValueError('Transfer requires frozen evaluated meshes')
            mesh=obj.data;mesh.calc_loop_triangles()
            if not mesh.uv_layers.active:raise ValueError('Transfer requires an existing UV atlas')
            for material in mesh.materials:
                if material is None or not material.use_nodes:raise ValueError('Expected baked image material')
                images=[n.image for n in material.node_tree.nodes if n.type=='TEX_IMAGE' and n.image]
                if len(images)!=1:raise ValueError('Expected exactly one baked image per material')
                if image is not None and image!=images[0]:raise ValueError('Transfer currently requires one shared atlas')
                image=images[0]
            matrix=np.array(obj.matrix_world)
            xyz=np.array([v.co[:] for v in mesh.vertices])@matrix[:3,:3].T+matrix[:3,3]
            ids=np.array([t.vertices[:] for t in mesh.loop_triangles]);tri=xyz[ids]
            uv=np.array([x.uv[:] for x in mesh.uv_layers.active.data])
            loops=np.array([t.loops[:] for t in mesh.loop_triangles])
            normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-20)
            vertices.append(tri);uvs.append(uv[loops]);normals.append(normal)
        if image is None:raise ValueError('No material image')
        if image.colorspace_settings.name!='sRGB' or image.is_float:raise ValueError('Expected encoded sRGB byte atlas')
        w,h=image.size;pixels=np.empty(w*h*4,np.float32);image.pixels.foreach_get(pixels)
        return np.concatenate(vertices),np.concatenate(uvs),np.concatenate(normals),image,pixels.reshape(h,w,4)

    target_tri,target_uv,target_norm,image,atlas=extract(meshes)
    with bpy.data.libraries.load(str(path),link=False) as (available,loaded):loaded.objects=available.objects
    donor=[obj for obj in loaded.objects if obj is not None and obj.type=='MESH']
    try:source_tri,source_uv,source_norm,_,source_pixels=extract(donor)
    finally:
        for obj in loaded.objects:
            if obj is not None:bpy.data.objects.remove(obj,do_unlink=True)
    tree=BVHTree.FromPolygons(source_tri.reshape(-1,3).tolist(),np.arange(len(source_tri)*3).reshape(-1,3).tolist(),all_triangles=True)
    height,width=atlas.shape[:2];source_h,source_w=source_pixels.shape[:2]
    counts={'evaluated_texels':0,'fully_transferred_texels':0,'transition_texels':0,'retained_candidate_texels':0}
    distance_samples=[];source_rgb_sum=0.;source_rgb_count=0
    # Rasterize the CURRENT UVs, keeping geometry, topology and UV layout intact.
    # Chunk queries to bound memory; donor UV seams remain per-loop attributes.
    pending=[];covered=np.zeros((height,width),bool)
    def flush():
        nonlocal source_rgb_sum,source_rgb_count
        if not pending:return
        xy=np.concatenate([r[0] for r in pending]);points=np.concatenate([r[1] for r in pending]);normal=np.concatenate([r[2] for r in pending]);pending.clear()
        hits=[tree.find_nearest(tuple(p),radius) for p in points]
        ids=np.array([h[2] if h[2] is not None else -1 for h in hits]);valid=ids>=0
        distance=np.array([h[3] if h[3] is not None else np.inf for h in hits])
        dot=np.zeros(len(points));dot[valid]=np.einsum('ij,ij->i',normal[valid],source_norm[ids[valid]])
        weights=transfer_correspondence_weights(distance,dot,radius,angle)
        counts['evaluated_texels']+=len(points);counts['fully_transferred_texels']+=int((weights>=1-1e-7).sum())
        counts['transition_texels']+=int(((weights>0)&(weights<1-1e-7)).sum());counts['retained_candidate_texels']+=int((weights==0).sum())
        use=np.flatnonzero(weights>0)
        if not len(use):return
        closest=np.array([hits[i][0][:] for i in use]);tri=source_tri[ids[use]]
        e0=tri[:,1]-tri[:,0];e1=tri[:,2]-tri[:,0];q=closest-tri[:,0]
        d00=np.einsum('ij,ij->i',e0,e0);d01=np.einsum('ij,ij->i',e0,e1);d11=np.einsum('ij,ij->i',e1,e1)
        d20=np.einsum('ij,ij->i',q,e0);d21=np.einsum('ij,ij->i',q,e1);den=np.maximum(d00*d11-d01*d01,1e-30)
        b1=(d11*d20-d01*d21)/den;b2=(d00*d21-d01*d20)/den;bary=np.stack((1-b1-b2,b1,b2),axis=1)
        uv=np.einsum('ni,nij->nj',bary,source_uv[ids[use]])
        pixel=uv*np.array([source_w,source_h])-.5
        pixel=np.clip(pixel,[0,0],[source_w-1.00001,source_h-1.00001]);ij=np.floor(pixel).astype(int);dx,dy=(pixel-ij).T;x,y=ij.T
        rgb=(source_pixels[y,x,:3]*(1-dx[:,None])*(1-dy[:,None])+source_pixels[y,x+1,:3]*dx[:,None]*(1-dy[:,None])+
            source_pixels[y+1,x,:3]*(1-dx[:,None])*dy[:,None]+source_pixels[y+1,x+1,:3]*dx[:,None]*dy[:,None])
        x,y=xy[use].T;before=atlas[y,x,:3].copy();weight=weights[use,None]
        atlas[y,x,:3]=before*(1-weight)+rgb*weight
        full=weights[use]>=1-1e-7
        source_rgb_sum+=float(np.abs(atlas[y[full],x[full],:3]-rgb[full]).sum());source_rgb_count+=int(full.sum())*3
        distance_samples.extend(distance[use][::max(1,len(use)//100)].tolist())
    for tri,uv,normal in zip(target_tri,target_uv,target_norm):
        xy,bary=rasterize_uv_triangle(uv,width,height);x,y=xy.T
        if not len(x):continue
        if covered[y,x].any():raise ValueError('Overlapping target UVs cannot retain unique surface provenance')
        covered[y,x]=True;points=bary@tri
        pending.append((xy,points,np.broadcast_to(normal,points.shape)))
        if len(pending)>=1024:flush()
    flush()
    from blender_surface_atlas import dilate_uv_gutters
    dilate_uv_gutters(atlas,covered,width=2)
    image.pixels.foreach_set(atlas.reshape(-1));image.filepath_raw=str(Path(output)/'texture.png');image.file_format='PNG';image.save();image.pack()
    report={'mode':'local_correspondence_appearance_transfer','source':specification,**counts,
        'fully_transferred_fraction':counts['fully_transferred_texels']/max(1,counts['evaluated_texels']),
        'retained_candidate_fraction':counts['retained_candidate_texels']/max(1,counts['evaluated_texels']),
        'source_sample_MAE_before_image_quantization':source_rgb_sum/max(1,source_rgb_count),
        'transferred_distance_p95_m':float(np.quantile(distance_samples,.95)) if distance_samples else None,
        'geometry_modified':False,'UV_modified':False,'API_calls':0,'gt_asset_read':False,
        'rasterization':'Texel centers with float32 UV boundary tolerance in pixel units',
        'scope':'Appearance inheritance from a generated asset, not new observations or intrinsic albedo. Unsupported patches retain candidate appearance; donor errors also persist.'}
    (Path(output)/'texture_report.json').write_text(json.dumps(report,indent=2))
    return report


def bake_observed_texture(meshes, observations, output, quality='legacy',prior_only=False,inferred_material=None,seam_leveling=False,atlas_texel_m=None,source_anchor_plan=None,label_optimizer=None):
    if quality not in ('legacy','gutters','calibrated_rgb','protected_clean','ray_visible_clean','adaptive_clean','surface_uv_clean','coherent_clean'):raise ValueError('Unknown texture quality mode')
    if inferred_material is not None and (quality!='coherent_clean' or prior_only):raise ValueError('Explicit material extension requires coherent RGB sources')
    if seam_leveling and (quality!='coherent_clean' or prior_only):raise ValueError('Seam leveling requires coherent observed RGB')
    if atlas_texel_m is not None and quality!='coherent_clean':raise ValueError('Metric triangle tiles require coherent_clean')
    if source_anchor_plan and quality!='coherent_clean':raise ValueError('Source patches require coherent_clean')
    if label_optimizer not in (None,'alpha_expansion') or (label_optimizer and quality!='coherent_clean'):
        raise ValueError('Global labels require coherent measured sources')
    if not observations and not prior_only:return {}
    data=[];appearance_gains=[];spatial_gains=[];robot_visibility=[];illumination=[];surface_illumination=[];surface_fields={}
    for rec in observations:
        field=rec.get('surface_illumination')
        if field:
            import hashlib
            from mathutils.kdtree import KDTree
            path=field['field']
            if field.get('heldout_pass') is not True:raise ValueError('Shadow lighting was not validated')
            if path not in surface_fields:
                if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=field['sha256']:raise ValueError('Shadow lighting field changed')
                with np.load(path) as saved:payload={k:saved[k] for k in saved.files}
                tree=KDTree(len(payload['points']))
                for sample_index,point in enumerate(payload['points']):tree.insert(point,sample_index)
                tree.balance();payload['tree']=tree;surface_fields[path]=payload
        surface_illumination.append(field)
        coef=rec.get('world_log_illumination')
        if coef is not None:
            import hashlib
            coef=np.asarray(coef,float);audit=rec.get('illumination_audit',{})
            if coef.shape!=(3,3) or not np.isfinite(coef).all() or np.max(np.linalg.norm(coef,axis=0))>1.000001:
                raise ValueError('Invalid bounded rotation illumination')
            if audit.get('heldout_pass') is not True or audit.get('rgb_sha256')!=hashlib.sha256(Path(rec['rgb']).read_bytes()).hexdigest() or audit.get('coefficient_sha256')!=hashlib.sha256(coef.astype('<f8').tobytes()).hexdigest():
                raise ValueError('Rotation illumination does not match validated RGB/model')
        illumination.append(coef)
        robot=None
        if rec.get('robot_grippers'):
            import sys
            sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
            from geometry.robot_visibility import GripperVisibility
            robot=GripperVisibility(rec)
        robot_visibility.append(robot)
        im=bpy.data.images.load(rec['rgb'],check_existing=False)
        width,height=im.size
        values=np.empty(width*height*4,dtype=np.float32);im.pixels.foreach_get(values)
        # Byte PNG buffers expose encoded RGB in bpy.Image.pixels (verified
        # with a known 128/64/32 fixture). Rows are bottom-up. No second gamma.
        rgb=values.reshape(height,width,4)[::-1,:,:3]
        gain=float(rec.get('observed_linear_gain',1.))
        if not math.isfinite(gain) or not .5<=gain<=2.500001:raise ValueError('Invalid bounded RGB appearance gain')
        if abs(gain-1)>1e-9:
            linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
            rgb=linear_to_srgb(linear*gain)
        if rec.get('observed_log_gain_grid') is not None:
            import hashlib
            grid=np.asarray(rec['observed_log_gain_grid'],float);audit=rec.get('observed_gain_audit',{})
            if grid.ndim!=2 or grid.shape[0]!=grid.shape[1] or grid.shape[0] not in (3,4,5) or not np.isfinite(grid).all() or grid.min()<math.log(.5)-1e-8 or grid.max()>math.log(2.5)+1e-8:
                raise ValueError('Invalid bounded spatial exposure field')
            if audit.get('heldout_pass') is not True or audit.get('rgb_sha256')!=hashlib.sha256(Path(rec['rgb']).read_bytes()).hexdigest() or audit.get('grid_sha256')!=hashlib.sha256(grid.astype('<f8').tobytes()).hexdigest():
                raise ValueError('Spatial gain does not match its held-out evidence/source image')
            size=len(grid);xx=np.linspace(0,size-1,width);yy=np.linspace(0,size-1,height)
            ix=np.minimum(xx.astype(int),size-2);iy=np.minimum(yy.astype(int),size-2);dx=xx-ix;dy=yy-iy
            field=(grid[iy[:,None],ix[None,:]]*(1-dx)[None,:]*(1-dy)[:,None]+
                   grid[iy[:,None],ix[None,:]+1]*dx[None,:]*(1-dy)[:,None]+
                   grid[iy[:,None]+1,ix[None,:]]*(1-dx)[None,:]*dy[:,None]+
                   grid[iy[:,None]+1,ix[None,:]+1]*dx[None,:]*dy[:,None])
            linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
            rgb=linear_to_srgb(linear*np.exp(field)[...,None])
        appearance_gains.append(gain)
        spatial_gains.append({'grid':rec.get('observed_log_gain_grid'),'audit':rec.get('observed_gain_audit')} if rec.get('observed_log_gain_grid') is not None else None)
        depth=np.load(rec['depth_npy']) if rec.get('depth_npy') else None
        mask=np.load(rec['mask_npy']).astype(bool)
        from geometry.rgb_texture_selection import texture_observation_allowed
        if not texture_observation_allowed(rec):mask[:]=False
        if quality!='legacy':
            # Avoid interpolating background/robot pixels at uncertain borders.
            interior=mask.copy()
            interior[1:] &= mask[:-1];interior[:-1] &= mask[1:]
            interior[:,1:] &= mask[:,:-1];interior[:,:-1] &= mask[:,1:]
            mask=interior
        data.append((rgb,depth,mask,np.asarray(rec['intrinsics']),np.asarray(rec['camera_pos_xyz']),quat_matrix(rec['camera_quat_wxyz']),
                     np.asarray(rec['object_pos_xyz']),quat_matrix(rec['object_quat_wxyz']),
                     (2. if rec.get('phase')=='pregrasp' else 1.)*float(rec.get('tracking_confidence',.55)),
                     rec.get('clean_geometry_reference',rec.get('phase')=='pregrasp')))
        bpy.data.images.remove(im)
    # Apply modifiers before parameterizing final triangle surfaces.
    for obj in meshes:
        bpy.context.view_layer.objects.active=obj;obj.select_set(True)
        for mod in list(obj.modifiers):
            try:bpy.ops.object.modifier_apply(modifier=mod.name)
            except RuntimeError:pass
        triang=obj.modifiers.new('Atlas triangulation','TRIANGULATE');bpy.ops.object.modifier_apply(modifier=triang.name)
        obj.select_set(False)
    faces=[]
    for obj in meshes:
        for poly in obj.data.polygons:
            vertices=np.array([obj.matrix_world@obj.data.vertices[i].co for i in poly.vertices])
            material=obj.data.materials[poly.material_index] if obj.data.materials else None
            color=np.array(material.diffuse_color[:3] if material else [.4,.25,.15])
            faces.append((obj,poly,vertices,linear_to_srgb(color)))
    grid=int(math.ceil(math.sqrt(len(faces))))
    # Raise the budget for coarse planar meshes; dense meshes retain exactly
    # the legacy sampling density, avoiding a detail regression on fine fur.
    tile=max(8,min(512,2048//max(grid,1))) if quality=='adaptive_clean' else max(8,min(22,2048//max(grid,1)))
    size=grid*tile
    atlas=np.ones((size,size,4),dtype=np.float32)
    # Per-vertex UVs are per-loop, so colour seams do not change mesh geometry.
    uv_name='ObservedRGB'
    while any(obj.data.uv_layers.get(uv_name) for obj in meshes):uv_name+='_Next'
    for obj in meshes:
        prior_render=next((layer for layer in obj.data.uv_layers if layer.active_render),None)
        layer=obj.data.uv_layers.new(name=uv_name);obj.data.uv_layers.active=layer
        if prior_render:prior_render.active_render=True
    metric_layout_report=None
    if atlas_texel_m is not None:
        from geometry.metric_texture_atlas import metric_triangle_layout,metric_triangle_samples,triangle_tile_padding
        vertices_all=np.stack([face[2] for face in faces])
        tile_origins,face_tiles,size,metric_layout_report=metric_triangle_layout(vertices_all,atlas_texel_m)
        atlas=np.ones((size,size,4),dtype=np.float32)
        points,normals,pixels,sample_faces,sample_bary=metric_triangle_samples(vertices_all,tile_origins,face_tiles)
        pixel_x,pixel_y=pixels.T;tile=None
        face_normals=np.cross(vertices_all[:,1]-vertices_all[:,0],vertices_all[:,2]-vertices_all[:,0])
        face_normals/=np.maximum(np.linalg.norm(face_normals,axis=1,keepdims=True),1e-12)
        for index,(obj,poly,vertices,color) in enumerate(faces):
            x0,y0=tile_origins[index];t=int(face_tiles[index]);atlas[y0:y0+t,x0:x0+t,:3]=color
            pad=triangle_tile_padding(t);lo=pad+.5;hi=t-pad-.5
            uv=((x0+lo,y0+lo),(x0+hi,y0+lo),(x0+lo,y0+hi))
            for li,(x,y) in zip(poly.loop_indices,uv):obj.data.uv_layers.active.data[li].uv=(x/size,y/size)
    elif quality=='surface_uv_clean':
        from blender_surface_atlas import surface_atlas
        atlas,points,normals,pixel_y,pixel_x,covered=surface_atlas(meshes,faces,2048)
        size=2048;tile=None
    else:
        # Vectorize atlas surface sampling. A 0.5 M-triangle model previously
        # allocated millions of small Python arrays in this inner loop.
        local_pixels=np.array([(yy,xx) for yy in range(1,tile-1) for xx in range(1,tile-1)
            if (xx+yy-2)/max(1,tile-3)<=1.001],dtype=np.int32)
        u=(local_pixels[:,1]-1)/max(1,tile-3);v=(local_pixels[:,0]-1)/max(1,tile-3)
        vertices_all=np.stack([face[2] for face in faces])
        points=(vertices_all[:,None,0,:]*(1-u-v)[None,:,None]+
                vertices_all[:,None,1,:]*u[None,:,None]+
                vertices_all[:,None,2,:]*v[None,:,None]).reshape(-1,3)
        face_normals=np.cross(vertices_all[:,1]-vertices_all[:,0],vertices_all[:,2]-vertices_all[:,0])
        face_normals/=np.maximum(np.linalg.norm(face_normals,axis=1,keepdims=True),1e-12)
        normals=np.repeat(face_normals,len(local_pixels),axis=0)
        face_grid_y,face_grid_x=np.divmod(np.arange(len(faces)),grid)
        pixel_y=(face_grid_y[:,None]*tile+local_pixels[None,:,0]).ravel()
        pixel_x=(face_grid_x[:,None]*tile+local_pixels[None,:,1]).ravel()
        sample_faces=np.repeat(np.arange(len(faces),dtype=np.int32),len(local_pixels))
        sample_bary=np.tile(np.c_[1-u-v,u,v].astype(np.float32),(len(faces),1))
        for index,(obj,poly,vertices,color) in enumerate(faces):
            gy,gx=divmod(index,grid);y0,x0=gy*tile,gx*tile
            atlas[y0:y0+tile,x0:x0+tile,:3]=color
            uv=((x0+1.5,y0+1.5),(x0+tile-1.5,y0+1.5),(x0+1.5,y0+tile-1.5))
            for li,(x,y) in zip(poly.loop_indices,uv):obj.data.uv_layers.active.data[li].uv=(x/size,y/size)
    # Resample image/procedural materials while their old UVs still exist.
    if any(material and material.use_nodes for obj in meshes for material in obj.data.materials):
        simple_prior=(sample_simple_image_prior(meshes,faces,sample_faces,sample_bary)
                      if quality!='surface_uv_clean' else None)
        if simple_prior is not None:
            prior_rgb,prior_report=simple_prior
            atlas[np.asarray(pixel_y),np.asarray(pixel_x),:3]=prior_rgb
        else:
            prior_rgb,prior_report=bake_material_prior(meshes,uv_name,size)
            atlas[...,:3]=prior_rgb
    else:
        prior_report={'mode':'constant_diffuse_color','shader_types':[],
            'original_UV_preserved_during_bake':True,'lighting_or_BRDF_preserved':False}
    best=np.zeros(len(points));colors=np.zeros((len(points),3))
    selected_source=np.full(len(points),-1,dtype=np.int16)
    # Atlas resolution and visibility are independent. The adaptive/surface UV
    # modes previously reverted to a sampled z-buffer, allowing another face
    # less than 2 mm behind the first surface to receive the same photograph.
    ray_visibility=bool(data) and quality in ('ray_visible_clean','adaptive_clean','surface_uv_clean','coherent_clean')
    ray_counts={'tested':0,'occluded_or_missed':0}
    mask_support_report=None
    if ray_visibility:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
        from geometry.model_ray_visibility import ModelRayVisibility
        triangle_vertices=np.concatenate([face[2] for face in faces])
        triangles=np.arange(len(triangle_vertices)).reshape(-1,3)
        surface_visibility=ModelRayVisibility(triangle_vertices,triangles)
        ray_counts['engine']=surface_visibility.engine
        import os
        # Full-image expansion is experimental: generated-surface agreement
        # alone can repeat tracking/shape errors at silhouettes. Explicit
        # Agent-selected native photo patches retain their separate local gate.
        if os.getenv('TEXTURE_MEASURED_MASK_REPAIR','0')=='1':
            from geometry.texture_mask_support import repair_texture_masks
            data,mask_support_report=repair_texture_masks(data,observations,surface_visibility,robot_visibility,output)
    normalized=False
    surface_labels=None;selection_report=None;inference_report=None;inferred_samples=None;inferred_colors=None
    seam_offsets=None;seam_report=None;texel_sources=None;texel_anchor_report=None;reference_correspondences={}
    if quality=='coherent_clean' and data:
        from geometry.rgb_texture_selection import select_surface_views
        optimize=None
        if label_optimizer=='alpha_expansion':
            from geometry.texture_graphcut import run_external
            optimize=lambda unary,pairs,initial,penalty:run_external(unary,pairs,initial,penalty,output)
        normalized=any(field is not None for field in surface_illumination)
        def correct_selection(view,xyz,normal,rgb):
            field=surface_illumination[view]
            return normalize_surface_colour(xyz,normal,rgb,field,surface_fields[field['field']]) if field else rgb
        selection=select_surface_views(np.stack([f[2] for f in faces]),data,surface_visibility,robot_visibility,
            return_evidence=inferred_material is not None,
            colour_transform=correct_selection if normalized else None,
            photometric_anchors=[r.get('photometric_anchor') is True for r in observations] if normalized else None,
            source_anchors=source_anchor_plan.get('anchors') if source_anchor_plan else None,label_optimizer=optimize)
        surface_labels,selection_report=selection[:2]
        if seam_leveling:
            from geometry.rgb_texture_selection import level_surface_seams
            offsets,seam_report=level_surface_seams(vertices_all,surface_labels,data,surface_visibility,robot_visibility,
                colour_transform=correct_selection if normalized else None)
            seam_offsets=np.einsum('ni,nic->nc',sample_bary,offsets[sample_faces])
        if inferred_material is not None:
            from geometry.rgb_texture_selection import extend_surface_colours
            plan=inferred_material;axis=np.asarray(plan['normal_object'],float);threshold=float(plan['min_normal_dot'])
            if plan.get('declared_inference') is not True or axis.shape!=(3,) or not np.isfinite(axis).all() or not .99<np.linalg.norm(axis)<1.01 or not 0<=threshold<=1:
                raise ValueError('Material inference requires an explicit bounded normal sector')
            axis/=np.linalg.norm(axis);eligible=face_normals@axis>=threshold
            base,active,inference_report=extend_surface_colours(surface_labels,selection[2]['colours'],selection[2]['neighbors'],eligible)
            # Shared corner colours avoid one flat colour per triangle. Observed
            # texels remain untouched even at the inferred-region boundary.
            _,inverse=np.unique(vertices_all.reshape(-1,3),axis=0,return_inverse=True)
            use=active|(surface_labels>=0);vertex_color=np.zeros((inverse.max()+1,3));counts=np.zeros(len(vertex_color))
            np.add.at(vertex_color,inverse.reshape(-1,3)[use].ravel(),np.repeat(base[use],3,axis=0))
            np.add.at(counts,inverse.reshape(-1,3)[use].ravel(),1)
            vertex_color/=np.maximum(counts[:,None],1);corner=vertex_color[inverse.reshape(-1,3)]
            inferred_colors=np.einsum('ni,nic->nc',sample_bary,corner[sample_faces])
            inferred_samples=active[sample_faces].copy()
            if plan.get('detail'):
                detail=plan['detail'];source=int(detail['source_index']);box=np.asarray(detail['crop_xyxy'],int)
                period=float(detail['period_m']);strength=float(detail['strength'])
                if not 0<=source<len(data) or box.shape!=(4,) or not .001<=period<=.05 or not 0<=strength<=.5:raise ValueError('Invalid inferred detail specification')
                rgb,_,mask,*_=data[source];x0,y0,x1,y1=box;h,w=mask.shape
                if not 0<=x0<x1<=w or not 0<=y0<y1<=h or min(x1-x0,y1-y0)<8 or not mask[y0:y1,x0:x1].all():raise ValueError('Detail exemplar must lie wholly inside an acquired target mask')
                patch=rgb[y0:y1,x0:x1];mean=patch.mean(axis=(0,1));ids=np.flatnonzero(inferred_samples);xyz=points[ids]/period
                weights=np.abs(normals[ids])**4;weights/=np.maximum(weights.sum(axis=1,keepdims=True),1e-12);detail_rgb=np.zeros((len(ids),3))
                for axis_id,axes in enumerate(((1,2),(0,2),(0,1))):
                    # Mirrored repeat has no tile-edge value discontinuity.
                    uv=1-np.abs(np.mod(xyz[:,axes],2)-1);uv*=np.array([patch.shape[1]-1.001,patch.shape[0]-1.001])
                    ij=np.floor(uv).astype(int);dx,dy=(uv-ij).T;xx,yy=ij.T
                    sample=patch[yy,xx]*(1-dx[:,None])*(1-dy[:,None])+patch[yy,xx+1]*dx[:,None]*(1-dy[:,None])+patch[yy+1,xx]*(1-dx[:,None])*dy[:,None]+patch[yy+1,xx+1]*dx[:,None]*dy[:,None]
                    detail_rgb+=(sample-mean)*weights[:,axis_id,None]
                inferred_colors[ids]=np.clip(inferred_colors[ids]+strength*detail_rgb,0,1)
            inference_report.update(plan=plan,known_geometry_only=True,photographed_correspondence=False)
        surface_labels=surface_labels[sample_faces]
        if source_anchor_plan and any(a.get('texel_priority') for a in source_anchor_plan['anchors']):
            from geometry.rgb_texture_selection import anchor_texel_sources,measured_reference_correspondence
            for anchor in source_anchor_plan['anchors']:
                if anchor.get('reference_geometry'):
                    view=anchor['source_index'];reference=anchor['reference_geometry']['source_index']
                    mapped,supported=measured_reference_correspondence(points,data[reference])
                    reference_eye=(data[reference][4]-data[reference][6])@data[reference][7]
                    ids=np.flatnonzero(supported);supported[ids]&=surface_visibility.visible(reference_eye,points[ids])
                    reference_correspondences[view]=(mapped,supported)
            texel_sources,texel_anchor_report=anchor_texel_sources(points,normals,data,surface_visibility,source_anchor_plan['anchors'],robot_visibility,reference_correspondences)
    projection_candidates=0
    for source_index,(rgb,depth,mask,k,t_c,r_c,t_o,r_o,confidence,clean) in enumerate(data):
        from geometry.rgb_texture_selection import texture_source_indices
        source_ids=texture_source_indices(len(points),source_index,surface_labels,texel_sources,has_depth=depth is not None)
        projection_candidates+=len(source_ids)
        if not len(source_ids):continue
        world=points[source_ids]@r_o.T+t_o
        pc=(world-t_c)@r_c
        if source_index in reference_correspondences:
            # Use a bounded measured correspondence only inside an accepted
            # photo patch. Ordinary UV projection elsewhere stays unchanged.
            ids=np.flatnonzero(texel_sources[source_ids]==source_index);mapped=reference_correspondences[source_index][0][source_ids[ids]]
            pc[ids]=(mapped@r_o.T+t_o-t_c)@r_c
        valid=pc[:,2]>.01
        uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:]
        xy=np.round(uv).astype(np.int64);h,w=mask.shape
        valid &= (xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        idx=np.where(valid)[0];global_ids=source_ids[idx];x,y=xy[idx,0],xy[idx,1]
        if depth is not None:
            residual=np.abs(depth[y,x]-pc[idx,2]);valid_local=mask[y,x] & np.isfinite(residual) & (residual<.008)
            if quality=='coherent_clean':
                from geometry.rgb_texture_selection import measured_texture_support
                valid_local=measured_texture_support(depth,mask,uv[idx],pc[idx,2])
        elif not ray_visibility:
            # RGB wrists provide no measured depth. Approximate self-occlusion
            # with the current model's densely sampled surface z-buffer. This
            # is explicitly weaker evidence, not a fabricated depth image.
            front_depth=np.full(h*w,np.inf)
            flat=y*w+x;np.minimum.at(front_depth,flat,pc[idx,2])
            residual=np.abs(pc[idx,2]-front_depth[flat])
            valid_local=mask[y,x] & (residual<.002)
        else:
            residual=np.zeros(len(idx));valid_local=mask[y,x]
        toward=t_c-world[idx];toward/=np.maximum(np.linalg.norm(toward,axis=1,keepdims=True),1e-9)
        facing=np.einsum('ij,ij->i',normals[global_ids]@r_o.T,toward)
        weight=np.maximum(facing,0)*np.exp(-residual/.004)*valid_local
        if quality=='calibrated_rgb':
            weight*=np.maximum(facing,0)*(k[0]/np.maximum(pc[idx,2],.03)/2000.)**2*confidence
            weight[facing<.15]=0
        if quality in ('protected_clean','ray_visible_clean','adaptive_clean','surface_uv_clean','coherent_clean'):
            weight[facing<.15]=0
            # Preserve unobstructed identity colours when they are geometrically
            # visible; held views fill newly exposed regions. A clean label is
            # an explicit published reference, not merely a pregrasp timestamp.
            if clean and not (quality=='coherent_clean' and normalized):weight*=100
        # The exact original label gate already selected source_ids; all
        # geometric, depth, robot, facing and current-best vetoes still apply.
        if robot_visibility[source_index] is not None:
            candidate=np.where(weight>best[global_ids])[0]
            clear=robot_visibility[source_index].unoccluded(t_c,world[idx[candidate]])
            weight[candidate[~clear]]=0
        if ray_visibility:
            # Geometric self-visibility against the GENERATED mesh, never
            # sensor/GT depth. Test only candidates that can replace a texel.
            camera_object=(t_c-t_o)@r_o
            candidate=np.where(weight>best[global_ids])[0]
            visible=surface_visibility.visible(camera_object,points[global_ids[candidate]])
            ray_counts['tested']+=len(candidate)
            ray_counts['occluded_or_missed']+=int((~visible).sum())
            weight[candidate[~visible]]=0
        use=weight>best[global_ids];selected=global_ids[use]
        if quality!='legacy':
            uv_sample=np.clip(uv[idx[use]],[0,0],[w-1.001,h-1.001])
            xy0=np.floor(uv_sample).astype(int);fraction=uv_sample-xy0
            x0,y0=xy0.T;dx,dy=fraction.T
            colors[selected]=(rgb[y0,x0]*(1-dx)[:,None]*(1-dy)[:,None]+
                rgb[y0,x0+1]*dx[:,None]*(1-dy)[:,None]+
                rgb[y0+1,x0]*(1-dx)[:,None]*dy[:,None]+
                rgb[y0+1,x0+1]*dx[:,None]*dy[:,None])
        else:colors[selected]=rgb[y[use],x[use]]
        if illumination[source_index] is not None:
            linear=np.where(colors[selected]<=.04045,colors[selected]/12.92,((colors[selected]+.055)/1.055)**2.4)
            colors[selected]=linear_to_srgb(linear*np.exp(-(normals[selected]@r_o.T)@illumination[source_index]))
        if surface_illumination[source_index] and len(selected):
            field=surface_illumination[source_index]
            colors[selected]=normalize_surface_colour(points[selected],normals[selected],colors[selected],field,surface_fields[field['field']])
        best[selected]=weight[use]
        selected_source[selected]=source_index
    observed=best>.02
    if seam_offsets is not None:
        # Unassigned/individually rescued texels have no solved source label.
        apply=observed&(surface_labels>=0)&(selected_source==surface_labels)
        # A continuous photo patch already has one source on both sides of
        # interior triangle edges. Face-specific offsets would reintroduce
        # discontinuities and wash out its high-contrast markings.
        if texel_sources is not None:apply&=texel_sources<0
        proposed=colors[apply]+seam_offsets[apply]
        seam_report['clipped_channel_fraction']=float(((proposed<0)|(proposed>1)).mean()) if len(proposed) else 0.
        colors[apply]=np.clip(proposed,0,1)
        seam_report['corrected_texels']=int(apply.sum()) if seam_report['accepted'] else 0
    if inferred_samples is not None:
        inferred_samples &= ~observed
        atlas[np.asarray(pixel_y)[inferred_samples],np.asarray(pixel_x)[inferred_samples],:3]=inferred_colors[inferred_samples]
        inference_report.update(inferred_texels=int(inferred_samples.sum()),inferred_texel_fraction=float(inferred_samples.mean()),
            observed_texels_overwritten=0,remaining_prior_texels=int((~observed&~inferred_samples).sum()))
    atlas[np.asarray(pixel_y)[observed],np.asarray(pixel_x)[observed],:3]=colors[observed]
    if atlas_texel_m is not None:
        from geometry.metric_texture_atlas import fill_metric_gutters
        fill_metric_gutters(atlas,tile_origins,face_tiles)
    elif quality=='surface_uv_clean':
        from blender_surface_atlas import dilate_uv_gutters
        dilate_uv_gutters(atlas,covered)
    elif quality!='legacy':
        # Triangle UVs need colour gutters. Leaving surrounding pixels as the
        # material prior creates a gold grid when the atlas is filtered.
        yy,xx=np.indices((tile,tile));sy=yy.clip(1,tile-2);sx=xx.clip(1,tile-2)
        outside=sx+sy>tile-1
        # Euclidean projection onto the discrete right-triangle boundary.
        # Ceil preserves the prior row-major argmin tie break (smaller y).
        sx[outside]=np.ceil((xx[outside]-yy[outside]+tile-1)/2).astype(int).clip(1,tile-2)
        sy[outside]=tile-1-sx[outside]
        patches=atlas.reshape(grid,tile,grid,tile,4).swapaxes(1,2)
        atlas[:]=patches[:,:,sy,sx,:].swapaxes(1,2).reshape(size,size,4)
    # Keep encoded RGB for this non-float image; the sRGB image node performs
    # the conversion to scene-linear exactly once at render time.
    image=bpy.data.images.new('ObservedRGBAtlas',width=size,height=size,alpha=True)
    image.colorspace_settings.name='sRGB';image.pixels.foreach_set(atlas.reshape(-1));image.filepath_raw=str(Path(output)/'texture.png');image.file_format='PNG';image.save();image.pack()
    material=bpy.data.materials.new('ObservedRGB_Unlit');material.use_nodes=True
    nodes=material.node_tree.nodes;nodes.clear();texture=nodes.new('ShaderNodeTexImage');texture.image=image
    emit=nodes.new('ShaderNodeEmission');emit.inputs['Strength'].default_value=1
    out=nodes.new('ShaderNodeOutputMaterial');material.node_tree.links.new(texture.outputs['Color'],emit.inputs['Color']);material.node_tree.links.new(emit.outputs[0],out.inputs['Surface'])
    for obj in meshes:
        obj.data.materials.clear();obj.data.materials.append(material)
        for poly in obj.data.polygons:poly.material_index=0
        obj.data.uv_layers[uv_name].active_render=True
        for name in [layer.name for layer in obj.data.uv_layers if layer.name!=uv_name]:
            obj.data.uv_layers.remove(obj.data.uv_layers[name])
    # A painted texel is not necessarily correct evidence. Preserve which
    # RGB/estimated pose won, separately for the generated rear-facing surface.
    # These are sampled atlas texels, NOT GT surface-area coverage.
    rear=normals[:,2]<-.5
    from geometry.rgb_texture_selection import independent_pose_validation
    assignments=[]
    for i,rec in enumerate(observations):
        selected=observed&(selected_source==i)
        assignments.append({'step':rec.get('step'),'camera':rec.get('camera'),'RGB':rec['rgb'],
            'phase':rec.get('phase'),'object_pose_source':rec.get('object_pose_source','unknown'),
            'RGB_pose_validation':rec.get('RGB_pose_validation',{'status':'undeclared','independent_holdout_pass':False}),
            'pose_validation':independent_pose_validation(rec),
            'clean_geometry_reference':bool(data[i][-1]),
            'selected_texels':int(selected.sum()),'selected_rear_texels':int((selected&rear).sum()),
            'all_texel_fraction':float(selected.mean()),
            'rear_texel_fraction':float((selected&rear).sum()/max(1,rear.sum()))})
    unverified=[r for r in assignments if r['phase']=='held' and r['pose_validation'].get('independent_holdout_pass') is not True]
    report={'mode':('rotation_normalized_relative_diffuse_not_absolute_albedo' if any(c is not None for c in illumination+surface_illumination) else 'observed_RGB_baked_appearance_not_albedo'),'quality':quality,'observations':len(data),'texture_size':size,
            'visibility_lighting':{'applied':any(c is not None for c in surface_illumination),'scope':'Bounded measured-surface diffuse shadow normalization; unknown absolute radiometric gauge, no full PBR or unseen texture.'},
            'rotation_lighting':{'applied':any(c is not None for c in illumination),
                'scope':'Bounded rotation-identified relative diffuse reflectance; ambient gauge fixed, not absolute albedo or full PBR.'},
            'inferred_material':inference_report,
            'measured_mask_support':mask_support_report,
            'surface_coherent_selection':selection_report,
            'projection_workload':{'unculled_source_texel_pairs':len(data)*len(points),
                'projected_source_texel_pairs':projection_candidates,
                'source_label_gate_applied_before_projection':True,
                'scope':'Only identically zero label-weight pairs skipped; every measured and visibility veto is retained.'},
            'seam_leveling':seam_report,
            'depth_verified_unlabelled_texels':int((observed&(surface_labels<0)).sum()) if surface_labels is not None else 0,
            'robot_occlusion':[r.report() if r is not None else {'available':False,'reason':'No synchronized gripper state supplied'} for r in robot_visibility],
            'source_weighting':('four-sample face visibility, projected resolution/confidence, corrected-colour outliers and adjacent-face labels; only explicit photometric anchors protected' if quality=='coherent_clean' and normalized else 'four-sample face visibility, projected resolution/confidence, conditional colour outliers and adjacent-face labels; clean references protected' if quality=='coherent_clean' else 'visible clean-reference preference, held RGB for newly exposed regions' if quality in ('protected_clean','ray_visible_clean','adaptive_clean','surface_uv_clean') else 'pixel resolution, squared facing, measured pose confidence and clean-reference priority' if quality=='calibrated_rgb' else 'facing and visibility'),
            'atlas_tile_pixels':tile,'atlas_triangles':len(faces),
            'atlas_parameterization':metric_layout_report['parameterization'] if metric_layout_report else 'Blender smart UV planar islands; per-pixel barycentric sampling' if quality=='surface_uv_clean' else 'equal per-triangle tiles',
            'metric_atlas':metric_layout_report,
            'explicitly_rejected_pose_sources':[i for i,r in enumerate(observations) if not texture_observation_allowed(r)],
            'source_anchor_plan':source_anchor_plan,
            'measured_texel_source_patches':texel_anchor_report,
            'measured_reference_correspondence':{'sources':list(reference_correspondences),'maximum_displacement_m':.002,'geometry_modified':False} if reference_correspondences else None,
            'observed_linear_gain_by_view':appearance_gains,
            'observed_spatial_gain_by_view':spatial_gains,
            'measured_depth_views':sum(d[1] is not None for d in data),
            'rgb_only_views':sum(d[1] is None for d in data),
            'rgb_only_visibility':('Target mask and first-hit ray visibility on GENERATED triangles, 0.1 mm agreement. This is a geometric visibility prediction, not sensor/GT depth; pose errors remain.' if ray_visibility else 'Target mask and sampled MODEL-surface z-buffer; no measured depth gate. Geometry/alignment errors may cause incorrect projection.'),
            'model_ray_visibility':ray_counts if ray_visibility else None,
            'evaluated_surface_texels':len(points),'observed_texel_fraction':float(observed.mean()),
            'source_assignments':assignments,'rear_evaluated_texels':int(rear.sum()),
            'rear_unknown_texel_fraction':float((rear&~observed).sum()/max(1,rear.sum())),
            'held_without_independent_pose_validation_texel_fraction':sum(r['all_texel_fraction'] for r in unverified),
            'rear_held_without_independent_pose_validation_texel_fraction':sum(r['rear_texel_fraction'] for r in unverified),
            'provenance_scope':'Assignments to sampled generated-surface texels; initial object-frame normal -Z defines rear. Paint assignment does not validate pose, color, lighting or true coverage.',
            'depth_consistency_threshold_m':.002 if quality=='coherent_clean' else .008,'unknown_texels':('Explicit inferred material in the declared anchored sector; other texels retain agent base color' if inference_report else 'baked agent base color, including UV/procedural color'),
            'material_prior':prior_report,'gt_asset_read':False}
    (Path(output)/'texture_report.json').write_text(json.dumps(report,indent=2))
    return report
