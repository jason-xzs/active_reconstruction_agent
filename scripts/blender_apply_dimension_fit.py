"""Preserve the native scene while applying and checking an affine depth fit."""
import argparse,json,sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix

p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
p.add_argument('--fit',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);bpy.ops.wm.open_mainfile(filepath=str(a.source))
fit=json.loads(a.fit.read_text());matrix=np.asarray(fit['native_frame_transform'])

def snapshot():
    bpy.context.view_layer.update();graph=bpy.context.evaluated_depsgraph_get();result={}
    for obj in bpy.context.scene.objects:
        if obj.type!='MESH':continue
        evaluated=obj.evaluated_get(graph);mesh=evaluated.to_mesh()
        xyz=np.array([evaluated.matrix_world@v.co for v in mesh.vertices])
        result[obj.name]=(xyz,len(mesh.polygons));evaluated.to_mesh_clear()
    return result

before=snapshot();roots=[o for o in bpy.context.scene.objects if o.parent is None]
parent=bpy.data.objects.new('DepthDimensionFit',None);bpy.context.collection.objects.link(parent)
for obj in roots:
    world=obj.matrix_world.copy();obj.parent=parent;obj.matrix_world=world
parent.matrix_world=Matrix(matrix.tolist());after=snapshot()
assert before.keys()==after.keys()
errors=[]
for name,(xyz,faces) in before.items():
    assert faces==after[name][1] and len(xyz)==len(after[name][0])
    expected=xyz@matrix[:3,:3].T+matrix[:3,3]
    errors.append(float(np.linalg.norm(expected-after[name][0],axis=1).max()))
assert max(errors,default=0)<1e-6
bpy.ops.wm.save_as_mainfile(filepath=str(a.output))
(a.output.parent/'native_scene_audit.json').write_text(json.dumps(dict(object_names=list(before),
    topology_preserved=True,max_vertex_transform_error_m=max(errors,default=0),
    source=str(a.source),scene=str(a.output),semantic_scores_recomputed=False),indent=2))
