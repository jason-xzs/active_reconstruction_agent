"""Blender-side wrapper: run generated code, render fixed measured views, export.

Invoked by the upstream VIGA Executor adapter, never by importing into Isaac Sim.
"""
import json
import sys
from pathlib import Path
import bpy
from mathutils import Matrix, Vector


def material_response(meshes):
    """Read the actual connected shaders, without generator claims or GT."""
    groups={}
    for obj in meshes:
        for material in obj.data.materials:
            name=material.name if material else '<none>'
            if name in groups:
                groups[name]['objects'].append(obj.name)
                continue
            types=set()
            if material and material.use_nodes:
                root=next((n for n in material.node_tree.nodes
                    if n.type=='OUTPUT_MATERIAL' and n.is_active_output),None)
                def visit(node,seen):
                    if node in seen:return
                    seen.add(node);types.add(node.type)
                    for socket in node.inputs:
                        if socket.type=='SHADER':
                            for link in socket.links:visit(link.from_node,seen)
                if root:
                    for link in root.inputs['Surface'].links:visit(link.from_node,set())
            shaders=types-{'MIX_SHADER','ADD_SHADER'}
            response=('unlit_emission' if shaders=={'EMISSION'} else
                'lit_or_mixed' if any(t.startswith('BSDF_') for t in shaders) else 'unknown')
            groups[name]=dict(material=name,objects=[obj.name],connected_surface_nodes=sorted(types),
                lighting_response=response)
    return dict(materials=list(groups.values()),
        scope='Actual current shader graph. Unlit emission does not produce new specular highlights: glossy-looking streaks can be baked into its pixels or distorted by mapping. Judge the visible defect, but do not assume changing roughness will repair an unlit texture. No quality verdict is implied.')


def run():
    code_path, render_path, save_path, calibration_path = sys.argv[sys.argv.index('--') + 1:]
    code_path, render_path, save_path = Path(code_path), Path(render_path), Path(save_path)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version=0
    calibration=json.loads(Path(calibration_path).read_text())
    measurement=calibration.get('measurement_mesh')
    retained=calibration.get('retained_scene')
    if retained:
        import hashlib
        if retained['filename'] not in ('prior_scene.blend','working_scene.blend'):raise ValueError('Unexpected retained-scene filename')
        seed=Path(calibration_path).parent/retained['filename']
        if hashlib.sha256(seed.read_bytes()).hexdigest()!=retained['sha256']:
            raise ValueError('Retained Blender scene integrity mismatch')
        # Append asset objects and dependencies; keep current calibrated camera,
        # world and rendering configuration owned by this trusted wrapper.
        with bpy.data.libraries.load(str(seed),link=False) as (available,loaded):
            loaded.objects=available.objects
        meshes=[obj for obj in loaded.objects if obj is not None and obj.type=='MESH']
        if not meshes:raise ValueError('Retained scene contains no mesh')
        objects=set(meshes)
        for obj in meshes:
            parent=obj.parent
            while parent is not None:objects.add(parent);parent=parent.parent
        for obj in objects:bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.update()
        (save_path.parent/'state_import.json').write_text(json.dumps({
            'source_sha256':retained['sha256'],'GT_read':False,
            'objects':[{'name':obj.name,'type':obj.type,'matrix_world':[list(row) for row in obj.matrix_world],
                'UV_layers':[layer.name for layer in obj.data.uv_layers] if obj.type=='MESH' else [],
                'materials':[m.name if m else None for m in obj.data.materials] if obj.type=='MESH' else []}
                for obj in sorted(objects,key=lambda x:x.name)]},indent=2))
    elif measurement:
        import hashlib
        if measurement['filename']!='measurement_mesh.ply':raise ValueError('Unexpected measurement seed filename')
        seed=Path(calibration_path).parent/measurement['filename']
        if hashlib.sha256(seed.read_bytes()).hexdigest()!=measurement['sha256']:raise ValueError('Measurement seed integrity mismatch')
        bpy.ops.wm.ply_import(filepath=str(seed))
        measured=bpy.context.object;measured.name='MeasuredObject'
        # PLY export may split every triangle at normal/color seams. An edit
        # needs connected geometry, otherwise smoothing acts per triangle and
        # exact Boolean sees an open triangle soup. The 0.1 micrometre weld is
        # numerical cleanup only; it must not fill holes or invent a surface.
        import bmesh
        bm=bmesh.new()
        try:
            bm.from_mesh(measured.data)
            def topology():
                return {'vertices':len(bm.verts),'faces':len(bm.faces),
                    'boundary_edges':sum(e.is_boundary for e in bm.edges),
                    'nonmanifold_edges':sum(not e.is_manifold for e in bm.edges)}
            before=topology()
            if measurement.get('preserve_indexed_topology'):
                if any(not e.is_manifold for e in bm.edges):raise ValueError('Declared closed completion is not manifold')
            else:
                bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1e-7)
                bmesh.ops.dissolve_degenerate(bm,edges=list(bm.edges),dist=1e-9)
            after=topology();bm.to_mesh(measured.data);measured.data.update()
            (save_path.parent/'seed_import.json').write_text(json.dumps({
                'before':before,'after':after,'weld_distance_m':0 if measurement.get('preserve_indexed_topology') else 1e-7,
                'degenerate_distance_m':0 if measurement.get('preserve_indexed_topology') else 1e-9,
                'preserve_indexed_topology':bool(measurement.get('preserve_indexed_topology')),'seed_sha256':measurement['sha256'],
                'GT_read':False,'hole_filling':False},indent=2))
        finally:bm.free()
    namespace = {'__name__': '__generated_scene__', 'bpy': bpy}
    proposal=calibration.get('completion_proposal')
    if proposal:
        def adopt_measured_completion():
            import hashlib
            if calibration.get('edit_contract',{}).get('stage')!='geometry':
                raise ValueError('Completion adoption requires a geometry edit contract')
            if not retained or retained['sha256']!=proposal['source_scene_sha256']:
                raise ValueError('Completion was proposed for a different accepted scene')
            if hashlib.sha256((save_path.parent/'mesh.ply').read_bytes()).hexdigest()!=proposal['source_mesh_sha256']:
                raise ValueError('Completion source geometry changed')
            path=Path(proposal['scene']).resolve()
            path.relative_to((save_path.parent/'depth_completion_proposals').resolve())
            if hashlib.sha256(path.read_bytes()).hexdigest()!=proposal['scene_sha256']:
                raise ValueError('Completion proposal integrity mismatch')
            current=[o for o in bpy.context.scene.objects if o.type=='MESH']
            if len(current)!=1 or not proposal['completion'].get('candidate_accepted'):
                raise ValueError('Completion cannot replace an assembly or rejected candidate')
            with bpy.data.libraries.load(str(path),link=False) as (available,loaded):loaded.objects=available.objects
            candidates=[o for o in loaded.objects if o is not None and o.type=='MESH']
            if len(candidates)!=1:raise ValueError('Expected one completed mesh')
            name=current[0].name;bpy.data.objects.remove(current[0],do_unlink=True)
            obj=candidates[0];world=obj.matrix_world.copy();obj.parent=None;obj.matrix_world=world
            obj.name=name;bpy.context.collection.objects.link(obj)
            obj['completion_is_inferred']=True
            obj['inferred_surface_sample_fraction']=proposal['completion']['inferred_surface_fraction']
            for other in loaded.objects:
                if other is not None and other!=obj:bpy.data.objects.remove(other,do_unlink=True)
            bpy.context.view_layer.update()
            (save_path.parent/'completion_adoption.json').write_text(json.dumps({
                'proposal_scene_sha256':proposal['scene_sha256'],
                'source_mesh_sha256':proposal['source_mesh_sha256'],
                'source_scene_sha256':proposal['source_scene_sha256'],
                'inferred_surface_sample_fraction':proposal['completion']['inferred_surface_fraction'],
                'explicit_generated_code_adoption':True,'GT_read':False,
                'scope':'Executed candidate adoption; later regression guards and independent review still apply.'},indent=2))
            return obj
        namespace['adopt_measured_completion']=adopt_measured_completion
    candidate=calibration.get('fresh_measurement_candidate')
    if candidate:
        # Lazy import keeps an unselected candidate out of the accepted scene,
        # render, export and geometry signature.
        def load_measurement_candidate():
            import hashlib
            if candidate['filename']!='measurement_candidate.ply':raise ValueError('Unexpected candidate filename')
            path=Path(calibration_path).parent/candidate['filename']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=candidate['sha256']:
                raise ValueError('Measurement candidate integrity mismatch')
            bpy.ops.wm.ply_import(filepath=str(path))
            obj=bpy.context.object;obj.name='ObservedSurfaceCandidate'
            return obj
        namespace['load_measurement_candidate']=load_measurement_candidate
    if calibration.get('solid_tools'):
        sys.path.insert(0,str(Path(__file__).parent))
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
        from blender_solid_tools import TOOLS
        namespace.update(TOOLS)
    sys.path.insert(0,str(Path(__file__).parent))
    from blender_solid_tools import scene_geometry_signature
    contract=calibration.get('edit_contract',{'stage':'inspection'})
    if calibration.get('observed_component_groups'):
        def apply_observed_component_groups():
            if contract.get('stage')!='grouping':raise ValueError('Component assignment requires grouping contract')
            from blender_observed_groups import apply_groups
            return apply_groups(calibration['observed_component_groups'],Path(calibration_path).parent,save_path.parent)
        namespace['apply_observed_component_groups']=apply_observed_component_groups
    if calibration.get('measured_planar_edits'):
        def apply_measured_planar_edit(plan_id):
            import hashlib
            import numpy as np
            if contract.get('stage')!='geometry':raise ValueError('Planar edit requires geometry contract')
            plan=calibration['measured_planar_edits'].get(plan_id)
            if not plan or plan['source_scene_sha256']!=(retained or {}).get('sha256'):
                raise ValueError('Planar plan belongs to a different accepted scene')
            path=Path(plan['path'])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=plan['sha256']:raise ValueError('Planar plan changed')
            obj=bpy.data.objects.get(plan['object_name'])
            if obj is None or obj.type!='MESH' or obj.modifiers:raise ValueError('Planar target is no longer directly editable')
            with np.load(path,allow_pickle=False) as data:
                current=np.array([v.co[:] for v in obj.data.vertices]);faces=np.array([p.vertices[:] for p in obj.data.polygons])
                if (not np.array_equal(current,data['source_vertices']) or not np.array_equal(faces,data['faces'])
                        or not np.allclose(np.asarray(obj.matrix_world),data['matrix_world'],rtol=0,atol=1e-9)):
                    raise ValueError('Planar target geometry or transform changed after proposal')
                for vertex,xyz in zip(obj.data.vertices,data['vertices']):vertex.co=xyz
            obj.data.update();obj['measured_planar_edit']=plan_id
            (save_path.parent/'measured_planar_adoption.json').write_text(json.dumps(dict(plan_id=plan_id,
                plan_sha256=plan['sha256'],object_name=obj.name,explicit_agent_execution=True,GT_read=False,
                quality_accepted=False,scope='Executed bounded candidate; numerical and visual acceptance remain separate.'),indent=2))
            return obj
        namespace['apply_measured_planar_edit']=apply_measured_planar_edit
    if calibration.get('local_depth_edits'):
        def apply_local_depth_edit(plan_id):
            import hashlib
            import numpy as np
            if contract.get('stage')!='geometry':raise ValueError('Local depth edit requires geometry contract')
            plan=calibration['local_depth_edits'].get(plan_id)
            if not plan or not plan.get('ready') or plan.get('action')!='edit_then_verify':
                raise ValueError('Local hypothesis is not sufficiently supported for execution')
            if plan['source_scene_sha256']!=(retained or {}).get('sha256'):
                raise ValueError('Local hypothesis belongs to a different accepted scene')
            path=Path(plan['path'])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=plan['sha256']:raise ValueError('Local hypothesis changed')
            obj=bpy.data.objects.get(plan['object_name'])
            if obj is None or obj.type!='MESH' or obj.modifiers:raise ValueError('Local target is no longer directly editable')
            with np.load(path,allow_pickle=False) as data:
                current=np.array([v.co[:] for v in obj.data.vertices]);faces=np.array([p.vertices[:] for p in obj.data.polygons])
                if (not np.array_equal(current,data['source_vertices']) or not np.array_equal(faces,data['faces'])
                        or not np.allclose(np.asarray(obj.matrix_world),data['matrix_world'],rtol=0,atol=1e-9)):
                    raise ValueError('Local target changed after the hypothesis was measured')
                for vertex,xyz in zip(obj.data.vertices,data['vertices']):vertex.co=xyz
            obj.data.update();obj['local_depth_edit']=plan_id
            (save_path.parent/'local_depth_adoption.json').write_text(json.dumps(dict(plan_id=plan_id,
                plan_sha256=plan['sha256'],object_name=obj.name,explicit_agent_execution=True,GT_read=False,
                quality_accepted=False),indent=2))
            return obj
        namespace['apply_local_depth_edit']=apply_local_depth_edit
    records=calibration.get('measured_completion_observations')
    if records and not calibration.get('measured_partition_requested'):
        def refresh_observed_texture(object_names, selection='coherent', source_patches=None, atlas_texel_m=None, seam_leveling=False):
            """Explicit Agent operation; never overwrite materials implicitly."""
            import hashlib
            import numpy as np
            from blender_observed_texture import bake_observed_texture
            from sensing.measurement_validity import depth_pose_rejected
            if contract.get('stage')!='appearance':
                raise ValueError('Observed texture refresh requires an appearance-only edit contract')
            if selection not in ('coherent','projected_resolution','global_coherent','depth_coherent','native_photo_patch'):
                raise ValueError('Unknown observed texture selection')
            if type(seam_leveling) is not bool or (seam_leveling and (selection not in ('coherent','global_coherent','depth_coherent') or source_patches)):
                raise ValueError('Seam leveling requires a global coherent source assignment')
            if not isinstance(object_names,(list,tuple)) or not object_names or len(set(object_names))!=len(object_names):
                raise ValueError('Specify nonempty unique existing mesh object names')
            objects=[bpy.data.objects.get(name) for name in object_names]
            if any(o is None or o.type!='MESH' or o.modifiers or any(len(f.vertices)!=3 for f in o.data.polygons) for o in objects):
                raise ValueError('Refresh requires existing triangulated meshes without unapplied modifiers')
            original=scene_geometry_signature()
            directory=save_path.parent/'observed_texture_refresh';directory.mkdir(exist_ok=True)
            texture_records=records
            if source_patches is not None:
                if selection not in ('coherent','native_photo_patch') or not isinstance(source_patches,(list,tuple)) or not 1<=len(source_patches)<=4:
                    raise ValueError('Local source patches require coherent selection and one to four acquired rectangles')
                texture_records=[]
                for n,patch in enumerate(source_patches):
                    if set(patch)!={'observation_index','roi_xyxy_1000'}:raise ValueError('Specify acquired observation_index and full-raw normalized ROI')
                    index=patch['observation_index'];roi=np.asarray(patch['roi_xyxy_1000'],float)
                    if type(index) is not int or not 0<=index<len(records) or roi.shape!=(4,) or not np.isfinite(roi).all() or np.any(roi<0) or np.any(roi>1000) or np.any(roi[2:]<=roi[:2]):
                        raise ValueError('Invalid acquired source patch')
                    row=dict(records[index])
                    if depth_pose_rejected(row) or not row.get('depth_npy'):raise ValueError('Local photo paint requires registered depth')
                    mask=np.load(row['mask_npy']).astype(bool);h,w=mask.shape
                    xy=roi*np.array([w,h,w,h])/1000
                    x0,y0=np.floor(xy[:2]).astype(int);x1,y1=np.ceil(xy[2:]).astype(int)
                    allowed=np.zeros_like(mask);allowed[y0:y1,x0:x1]=True;mask &= allowed
                    if not mask.any():raise ValueError('Source rectangle contains no measured target pixels')
                    path=directory/f'patch_{n}_mask.npy';np.save(path,mask)
                    row.update(mask_npy=str(path.resolve()),texture_roi_xyxy=[int(x0),int(y0),int(x1),int(y1)],
                        mask_source='Agent-selected acquired RGB patch intersected with original target mask')
                    texture_records.append(row)
            if selection=='depth_coherent':
                from geometry.rgb_texture_selection import depth_coherent_records
                texture_records=depth_coherent_records(texture_records)
            anchors=None
            if selection=='projected_resolution':
                entries=[]
                for i,row in enumerate(records):
                    if depth_pose_rejected(row) or not row.get('depth_npy'):continue
                    h,w=np.load(row['mask_npy'],mmap_mode='r').shape
                    entries.append(dict(source_index=i,box_xyxy=[0,0,w,h],minimum_facing=.6,
                        selection_policy='projected_resolution',texel_priority=True))
                anchors=dict(anchors=entries,manual_pixel_regions=False,GT_read=False,
                    scope='Full acquired image sources; existing measured-depth, first-hit and robot vetoes retained.')
            if selection=='native_photo_patch':
                from blender_native_photo_patch import apply_native_photo_patches
                report=apply_native_photo_patches(objects,records,source_patches,directory)
                density=dict(source='native_source_pixels_no_metric_rebake',atlas_texel_m=None)
            else:
                from geometry.texture_sampling import resolve_texture_spacing
                density=resolve_texture_spacing(texture_records,atlas_texel_m)
                atlas_texel_m=density['atlas_texel_m']
                report=bake_observed_texture(objects,texture_records,directory,quality='coherent_clean',source_anchor_plan=anchors,atlas_texel_m=atlas_texel_m,
                    label_optimizer='alpha_expansion' if selection in ('global_coherent','depth_coherent') else None,
                    seam_leveling=seam_leveling)
            if scene_geometry_signature()!=original:raise ValueError('Texture refresh changed geometry')
            audit=dict(explicit_generated_code_call=True,selection=selection,object_names=list(object_names),
                acquired_records=len(records),texture_records_used=len(texture_records),source_patches=source_patches,atlas_texel_m=atlas_texel_m,
                texture_spacing_resolution=density,seam_leveling_requested=seam_leveling,
                source_priority_policy=('registered_RGBD_soft_confidence_without_hard_pregrasp_priority'
                    if selection=='depth_coherent' else 'explicit_source_rectangles' if selection=='native_photo_patch'
                    else 'per_texel_projected_resolution_with_legacy_fallback' if selection=='projected_resolution'
                    else 'existing_clean_source_priority'),
                source_RGB_sha256=[hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest() for r in texture_records],
                geometry_unchanged=True,GT_read=False,API_calls=0,texture_report=report,
                scope='Agent-requested measured RGB projection. Existing illumination remains in RGB; no intrinsic albedo or independent quality claim. Unassigned pixels retain prior appearance.')
            (save_path.parent/'observed_texture_refresh.json').write_text(json.dumps(audit,indent=2))
            return report
        namespace['refresh_observed_texture']=refresh_observed_texture
    before=scene_geometry_signature()
    reference=before or contract.get('reference_signature')
    exec(compile(code_path.read_text(), str(code_path), 'exec'), namespace)
    after=scene_geometry_signature()
    violation=None
    if contract.get('require_geometry_change') and reference and after==reference:
        violation='geometry_stage_unchanged_surface'
    if contract.get('preserve_geometry') and (reference is None or after!=reference):
        violation=contract.get('stage','appearance')+'_stage_changed_geometry'
    if contract.get('stage')=='grouping':
        empty=[o.name for o in bpy.context.scene.objects if o.type=='MESH' and (not o.data.vertices or not o.data.polygons)]
        if empty:violation='grouping_empty_objects_remove_bookkeeping_meshes: '+', '.join(empty)
    (save_path.parent/'edit_contract.json').write_text(json.dumps({
        'stage':contract.get('stage'),'before_signature':before,'reference_signature':reference,
        'after_signature':after,'accepted':violation is None,'violation':violation,
        'scope':'Evaluated world-space triangles at 1 micrometre quantization; includes transforms/modifiers, ignores materials/names. Edit scope, not shape accuracy.'},indent=2))
    if violation:raise ValueError('Edit contract rejected: '+violation)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    if not meshes:
        raise RuntimeError('Generated code created no mesh objects')
    # Cameras/lights are controlled by the calibrated renderer, not optimized
    # independently by the generator to conceal shape errors.
    for obj in list(bpy.context.scene.objects):
        if obj.type in ('CAMERA','LIGHT'):
            bpy.data.objects.remove(obj, do_unlink=True)
    bake_authored=calibration.get('appearance_mode')=='authored'
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_EEVEE_NEXT'
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.film_transparent = True
    scene.world = bpy.data.worlds.new('World')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs['Color'].default_value = (1,1,1,1)
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.8
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    bpy.ops.object.light_add(type='AREA', location=(0.3, -0.3, 0.6))
    light = bpy.context.object; light.data.energy = 20; light.data.shape = 'DISK'; light.data.size = 0.6
    light.rotation_euler = (-light.location).to_track_quat('-Z','Y').to_euler()
    if calibration.get('capture_lighting'):
        import math
        config=calibration['capture_lighting']
        if config.get('schema')!='calibrated_static_area_v1':raise ValueError('Unsupported capture lighting')
        if any(v.get('object_pose_source')!='known_static_fixture_calibration' for v in calibration['views']):
            raise ValueError('Static capture lighting cannot be applied to a moving robot episode')
        values=[*config['position'],*config['target'],*config['world_color'],config['energy'],config['size']]
        if len(values)!=11 or not all(math.isfinite(v) for v in values) or not 0<config['energy']<=1000 or not 0<config['size']<=10:
            raise ValueError('Invalid calibrated lighting')
        scene.render.engine='CYCLES';scene.cycles.samples=32;scene.cycles.seed=0
        scene.world.color=config['world_color'];scene.world.use_nodes=config.get('world_use_nodes',False)
        if scene.world.use_nodes:
            bg=scene.world.node_tree.nodes['Background']
            bg.inputs['Color'].default_value=(*config['background_color'],1)
            bg.inputs['Strength'].default_value=config['background_strength']
        scene.view_settings.exposure=float(config.get('exposure_ev',0));scene.view_settings.gamma=1
        light.location=config['position'];light.data.energy=config['energy'];light.data.size=config['size']
        light.rotation_euler=(Vector(config['target'])-light.location).to_track_quat('-Z','Y').to_euler()
    bpy.ops.object.camera_add()
    camera = bpy.context.object; scene.camera = camera
    def set_view(view):
        if calibration.get('lighting_frame')=='initial_world_direction':
            # Re-resolve after opening the retained checkpoint for native audit.
            current_light=next(o for o in scene.objects if o.type=='LIGHT')
            current_light.location=(Matrix(view['object_rotation_to_world']).transposed()
                @ Matrix(calibration['views'][0]['object_rotation_to_world']) @ Vector((.3,-.3,.6)))
            current_light.rotation_euler=(-current_light.location).to_track_quat('-Z','Y').to_euler()
        width,height=view['width'],view['height'];fx,fy,cx,cy=view['intrinsics']
        scene.render.resolution_x=width;scene.render.resolution_y=height
        # Blender clamps each pixel-aspect component to >= 1. Preserve their
        # ratio for either fx > fy or fy > fx, instead of silently clamping fy.
        scene.render.pixel_aspect_x=max(1.,fy/fx);scene.render.pixel_aspect_y=max(1.,fx/fy)
        camera.data.type='PERSP';camera.data.sensor_fit='HORIZONTAL';camera.data.sensor_width=36
        camera.data.lens=fx*36/width
        # Blender's view plane uses pixel corners; K addresses integer centres.
        camera.data.shift_x=(width/2-(cx+.5))/width;camera.data.shift_y=(cy+.5-height/2)*(fx/fy)/width
        camera.data.clip_start=.005;camera.data.clip_end=10
        rotation=Matrix(view['camera_rotation_ros_to_object']) @ Matrix.Diagonal((1,-1,-1))
        camera.matrix_world=rotation.to_4x4();camera.location=Vector(view['camera_position_object'])
    views=calibration['views']
    if views:set_view(views[0])
    pending_scene=save_path.with_name('.candidate_'+save_path.name)
    from blender_solid_tools import editable_geometry_snapshot
    if bake_authored:editable_arrays,editable_objects=editable_geometry_snapshot(meshes)
    if bake_authored:
        # Continuation must retain authored material slots, UVs, shader graphs,
        # modifiers and part identities. Baking is a disposable export step,
        # not the new program state. Otherwise every round destroys the very
        # controls the material agent needs for its next local edit.
        for image in bpy.data.images:
            if image.users and image.source in ('FILE','GENERATED') and not image.packed_file:image.pack()
        bpy.ops.wm.save_as_mainfile(filepath=str(pending_scene))
        checkpoint_state={
            'state':'authored_scene_before_portable_color_bake',
            'objects':[{'name':obj.name,'materials':[m.name if m else None for m in obj.data.materials],
                'UV_layers':[u.name for u in obj.data.uv_layers],'modifiers':[m.type for m in obj.modifiers]}
                for obj in meshes],
            'scope':'scene.blend retains editable shader/geometry state; mesh OBJ/GLB and calibrated audit renders use baked base color. No intrinsic reflectance recovery claim.'}
    constant_export=False
    if bake_authored and calibration.get('constant_color_fastpath',False):
        from blender_observed_texture import portable_constant_materials
        constant_export=portable_constant_materials(meshes,save_path.parent,allow_uv_image=True)
        if constant_export:checkpoint_state['scope']='Editable native shader/geometry scene; portable mesh and audit renders carry exact constant colors and an existing direct UV image without rebuilding an atlas.'
    atlas_export=calibration.get('appearance_mode')=='observed_rgb' or (bake_authored and not constant_export)
    retained_atlas_export=False
    if bake_authored and not constant_export:
        from blender_observed_texture import portable_authored_metric_atlas
        retained_atlas_export=portable_authored_metric_atlas(meshes,save_path.parent)
        if retained_atlas_export:
            checkpoint_state['scope']='Editable native scene retained; portable shader colors baked in the verified original metric atlas, preserving UVs and resolution.'
    if calibration.get('appearance_transfer'):
        if bake_authored or atlas_export:raise ValueError('Appearance transfer cannot also rebake materials')
        from blender_observed_texture import transfer_surface_appearance
        transfer_surface_appearance(meshes,calibration['appearance_transfer'],save_path.parent)
        atlas_export=True
    elif atlas_export and not retained_atlas_export:
        sys.path.insert(0,str(Path(__file__).parent))
        from blender_observed_texture import bake_observed_texture
        bpy.context.view_layer.update()
        bake_observed_texture(meshes,[] if bake_authored else calibration.get('color_observations',[]),save_path.parent,
            quality=('adaptive_clean' if bake_authored and calibration.get('texture_quality','legacy')=='legacy'
                     else calibration.get('texture_quality','legacy')),prior_only=bake_authored,
            inferred_material=calibration.get('inferred_material') if not bake_authored else None,
            seam_leveling=calibration.get('texture_seam_leveling',False) if not bake_authored else False,
            atlas_texel_m=calibration.get('texture_atlas_texel_m') if not bake_authored else None,
            source_anchor_plan=calibration.get('texture_source_anchors') if not bake_authored else None,
            label_optimizer=calibration.get('texture_label_optimizer') if not bake_authored else None)
        if bake_authored:
            path=save_path.parent/'texture_report.json';report=json.loads(path.read_text())
            report.update(mode='authored_base_color_baked_for_portable_export',RGB_reprojected=False,
                scope='Authored base-color shader mixtures baked to UV texture; no target RGB projection, intrinsic BRDF recovery, or measured hidden-surface claim.')
            path.write_text(json.dumps(report,indent=2))
    bpy.ops.object.select_all(action='DESELECT')
    for obj in meshes:obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    # Export the evaluated surface and portable baked appearance for comparison.
    bpy.ops.wm.obj_export(filepath=str(save_path.parent/'mesh.obj'),export_selected_objects=True,
                          export_materials=True,forward_axis='Y',up_axis='Z',apply_modifiers=True)
    bpy.ops.wm.ply_export(filepath=str(save_path.parent/'mesh.ply'),export_selected_objects=True,
                          forward_axis='Y',up_axis='Z',apply_modifiers=True,export_triangulated_mesh=True,
                          export_attributes=False,export_uv=False,export_normals=False,export_colors='NONE')
    if atlas_export:
        # Retained scenes may already own ObservedRGB_Unlit. Blender then names
        # the new baked material .001; match OBJ's actual exported identifier.
        with (save_path.parent/'mesh.obj').open() as stream:
            material_names={line.removeprefix('usemtl ').strip() for line in stream if line.startswith('usemtl ')}
        if len(material_names)!=1:raise ValueError('Expected one shared baked material in OBJ export')
        (save_path.parent/'mesh.mtl').write_text('newmtl '+next(iter(material_names))+'\nKd 1 1 1\nKa 1 1 1\nKs 0 0 0\nd 1\nillum 1\nmap_Kd texture.png\n')
    elif constant_export:
        # Blender's OBJ exporter does not discover image colors connected only
        # to Emission. Carry our exact, preflighted portable material contract
        # explicitly; otherwise the native render is textured but the OBJ is gray.
        report=json.loads((save_path.parent/'texture_report.json').read_text())
        blocks=[]
        for material in report['portable_materials']:
            color=[1,1,1] if material['image'] else material['base_color_linear'][:3]
            block='newmtl '+material['name']+'\nKd '+' '.join(map(str,color))+'\nKa 1 1 1\nKs 0 0 0\nd 1\nillum 1\n'
            if material['image']:block+='map_Kd texture.png\n'
            blocks.append(block)
        (save_path.parent/'mesh.mtl').write_text('\n'.join(blocks))
    bpy.ops.export_scene.gltf(filepath=str(save_path.parent/'mesh.glb'),export_format='GLB',use_selection=True)
    audit_mode=calibration.get('audit_render_mode','native_lit' if bake_authored else 'portable_base_color')
    if bake_authored and audit_mode=='native_lit':
        # Portable base color uses Emission for interchange. Feeding that flat
        # export to the verifier makes lighting look like a material defect.
        # Audit the exact retained editable shaders under controlled light.
        bpy.ops.wm.open_mainfile(filepath=str(pending_scene))
        scene=bpy.context.scene;camera=scene.camera
        meshes=[obj for obj in scene.objects if obj.type=='MESH']
    (save_path.parent/'render_protocol.json').write_text(json.dumps({
        'audit_render_mode':audit_mode,'portable_export':'base_color',
        'material_response':material_response(meshes),
        'lighting':'supplied static acquisition light calibration' if calibration.get('capture_lighting') else 'controlled renderer light, not recovered scene illumination',
        'lighting_frame':calibration.get('lighting_frame','object'),
        'capture_lighting':calibration.get('capture_lighting'),
        'GT_read':False},indent=2))
    # A copied checkpoint must not depend on the previous round's image paths.
    for image in bpy.data.images:
        if image.users and image.source in ('FILE','GENERATED') and not image.packed_file:image.pack()
    if calibration.get('novel_geometry_audit'):
        # Candidate-only overview exposes missing faces outside acquired camera
        # directions. It contains no target geometry or future sensor pixels.
        folder=render_path/'novel_geometry';folder.mkdir(parents=True,exist_ok=True)
        coordinates=[obj.matrix_world@Vector(corner) for obj in meshes for corner in obj.bound_box]
        low=Vector([min(v[i] for v in coordinates) for i in range(3)])
        high=Vector([max(v[i] for v in coordinates) for i in range(3)])
        center=(low+high)/2;extent=max(high-low)
        previous_engine=scene.render.engine;scene.render.engine='BLENDER_WORKBENCH'
        scene.display.shading.light='STUDIO';scene.display.shading.color_type='SINGLE'
        scene.display.shading.single_color=(.65,.65,.65)
        scene.display.shading.show_shadows=True;scene.display.shading.show_cavity=True
        camera.data.type='ORTHO';camera.data.ortho_scale=extent*1.3
        camera.data.shift_x=0;camera.data.shift_y=0
        scene.render.resolution_x=512;scene.render.resolution_y=512
        scene.render.pixel_aspect_x=1;scene.render.pixel_aspect_y=1
        for tag,direction in [('pos_x',(1,0,0)),('neg_x',(-1,0,0)),('pos_y',(0,1,0)),('neg_y',(0,-1,0)),('pos_z',(0,0,1)),('neg_z',(0,0,-1))]:
            offset=Vector(direction)*extent*4
            camera.location=center+offset;camera.rotation_euler=(-offset).to_track_quat('-Z','Y').to_euler()
            scene.render.filepath=str(folder/(tag+'.png'));bpy.ops.render.render(write_still=True)
        scene.render.engine=previous_engine
        if views:set_view(views[0])
    if not bake_authored:bpy.ops.wm.save_as_mainfile(filepath=str(save_path))
    render_path.mkdir(parents=True,exist_ok=True)
    if calibration.get('measured_partition_requested') or calibration.get('grouping_diagnostics'):
        import colorsys
        grouping_path=render_path/'grouping';grouping_path.mkdir(exist_ok=True)
        grouping_legend=[]
        for index,obj in enumerate(sorted(meshes,key=lambda obj:obj.name)):
            color=colorsys.hsv_to_rgb((index*.61803398875)%1,.72,.9)
            grouping_legend.append({'object_name':obj.name,'display_rgb':list(color)})
        (grouping_path/'legend.json').write_text(json.dumps(grouping_legend,indent=2))
    for view in views:
        set_view(view)
        scene.render.filepath=str(render_path/f"view_{view['id']}.png")
        bpy.ops.render.render(write_still=True)
        if calibration.get('radiometric_output'):
            import numpy as np
            hdr=render_path/f"linear_{view['id']}.exr"
            scene.render.image_settings.file_format='OPEN_EXR';scene.render.image_settings.color_depth='32'
            bpy.data.images['Render Result'].save_render(str(hdr),scene=scene)
            image=bpy.data.images.load(str(hdr),check_existing=False);w,h=image.size
            pixels=np.empty(w*h*4,dtype=np.float32);image.pixels.foreach_get(pixels)
            np.save(render_path/f"linear_{view['id']}.npy",pixels.reshape(h,w,4)[::-1,:,:3])
            bpy.data.images.remove(image);hdr.unlink()
            scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_depth='8'
        if measurement or calibration.get('geometry_diagnostics'):
            geometry_path=render_path/'geometry';geometry_path.mkdir(exist_ok=True)
            previous_engine=scene.render.engine;scene.render.engine='BLENDER_WORKBENCH'
            scene.display.shading.light='STUDIO';scene.display.shading.color_type='SINGLE'
            scene.display.shading.single_color=(.65,.65,.65)
            scene.display.shading.show_shadows=True;scene.display.shading.show_cavity=True
            scene.display.shading.cavity_type='BOTH'
            scene.render.filepath=str(geometry_path/f"view_{view['id']}.png")
            bpy.ops.render.render(write_still=True)
            scene.render.engine=previous_engine
        if calibration.get('measured_partition_requested') or calibration.get('grouping_diagnostics'):
            previous_engine=scene.render.engine;scene.render.engine='BLENDER_WORKBENCH'
            previous_colors={obj.name:tuple(obj.color) for obj in meshes}
            for row in grouping_legend:bpy.data.objects[row['object_name']].color=(*row['display_rgb'],1)
            scene.display.shading.light='STUDIO';scene.display.shading.color_type='OBJECT'
            scene.display.shading.show_shadows=True;scene.display.shading.show_cavity=True
            scene.render.filepath=str(grouping_path/f"view_{view['id']}.png")
            bpy.ops.render.render(write_still=True)
            for obj in meshes:obj.color=previous_colors[obj.name]
            scene.render.engine=previous_engine
    if not bake_authored:bpy.ops.wm.save_as_mainfile(filepath=str(save_path))
    else:
        pending_scene.replace(save_path)
    if not bake_authored:
        editable_arrays,editable_objects=editable_geometry_snapshot(meshes)
        checkpoint_state={'state':'saved_export_scene','objects':[{'name':obj.name,
            'materials':[m.name if m else None for m in obj.data.materials],
            'UV_layers':[u.name for u in obj.data.uv_layers],'modifiers':[m.type for m in obj.modifiers]} for obj in meshes]}
    # Commit only after the final scene, exports and audit renders succeeded.
    # This one flat archive follows the same checkpoint/rollback as the asset.
    import hashlib,numpy as np
    manifest={'schema':1,'objects':editable_objects,
        'scene_sha256':hashlib.sha256(save_path.read_bytes()).hexdigest(),
        'export_sha256':hashlib.sha256((save_path.parent/'mesh.ply').read_bytes()).hexdigest(),
        'scope':'Raw named-object meshes; only identity-world applied objects are eligible for metric partitioning.'}
    destination=save_path.parent/'editable_geometry.npz'
    temporary=destination.with_name('.candidate_editable_geometry.npz')
    np.savez_compressed(temporary,manifest=json.dumps(manifest),**editable_arrays)
    temporary.replace(destination)
    checkpoint_state['surface_partition_objects']=[{'name':r['name'],'blocked':r['partition_block_reason']} for r in editable_objects]
    checkpoint_state['audit_render_mode']=audit_mode
    (save_path.parent/'checkpoint_state.json').write_text(json.dumps(checkpoint_state,indent=2))


if __name__=='__main__':
    run()
