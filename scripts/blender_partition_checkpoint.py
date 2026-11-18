"""Create an editable checkpoint of measured groups; no reference geometry."""
import argparse,json,sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Vector

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True)
p.add_argument('--scene-name',default='scene.blend')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);out=a.directory.resolve()
if Path(a.scene_name).name!=a.scene_name or not a.scene_name.endswith('.blend'):raise ValueError('Use a local .blend filename')
if (out/a.scene_name).exists():raise ValueError('Checkpoint already exists')
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=str(out/'mesh.obj'),forward_axis='Y',up_axis='Z')
material=bpy.data.materials.new('Measured neutral surface');material.diffuse_color=(.6,.65,.7,1)
objects=[obj for obj in bpy.context.scene.objects if obj.type=='MESH']
partition=json.loads((out/'partition.json').read_text());frames={}
for obj in objects:
    obj.data.materials.clear();obj.data.materials.append(material)
    candidates=[r for r in partition.get('parts',[]) if r['name']==obj.name or r['name'].startswith(obj.name)]
    if len(candidates)>1:raise ValueError('Ambiguous imported component name; preserve explicit identity')
    declared=candidates[0] if candidates else {}
    obj['source_component_id']=declared.get('name',obj.name)
    obj['group_status']=declared.get('semantic_status','geometric proposal; physical identity unverified')
    obj['physical_identity_verified']=False
    before=np.array([obj.matrix_world@v.co for v in obj.data.vertices])
    center=sum((v.co for v in obj.data.vertices),Vector())/max(1,len(obj.data.vertices))
    obj.data.transform(Matrix.Translation(-center));obj.matrix_world=obj.matrix_world@Matrix.Translation(center)
    after=np.array([obj.matrix_world@v.co for v in obj.data.vertices])
    error=float(np.max(np.abs(before-after))) if len(before) else 0.
    if error>1e-7:raise ValueError('Local origin changed measured world geometry')
    frames[obj.name]=dict(T_object_component=[list(row) for row in obj.matrix_world],
                         origin_source='centroid of reconstructed vertices; not a physical joint or CAD datum',
                         world_vertex_roundoff_m=error)
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(out/a.scene_name))
(out/(Path(a.scene_name).stem+'_frames.json')).write_text(json.dumps(dict(components=frames,GT_read=False),indent=2))
(out/'accepted.py').write_text('# Current scene contains measured geometric groups. This is historical context, not a program to reexecute.\n')
(out/'feedback.json').write_text(json.dumps(dict(complete=False,visible_geometry_acceptable=None,
    completion_assessment=dict(next_action='edit',reason=(
        'One unresolved measured surface is supplied without precomputed component groups. Identify supported component boundaries from the acquired images.'
        if partition.get('initialization')=='single_unresolved_measured_surface' else
        'Measured surface groups are oversegmented geometric proposals. Resolve physical component grouping from the acquired images.')),
    next_edit_contract=dict(stage='grouping',instruction='Regroup existing supported faces into independently editable physical-component hypotheses. Preserve the union of vertices and triangles. Do not deform, replace, complete or add geometry during this grouping experiment. No expected component count is provided. Keep ambiguous groups explicit and report uncertainty.'),
    geometric_groups=partition['parts'],
    GT_read=False,source_part_count_supplied=False,backend='measured_geometric_grouping_not_Agent_decision'),indent=2))
print(json.dumps(dict(objects=len(objects),triangles=sum(len(o.data.polygons) for o in objects))))
