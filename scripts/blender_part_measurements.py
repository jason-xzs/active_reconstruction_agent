"""Read evaluated native parts, including modifiers, without saving the scene."""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);bpy.ops.wm.open_mainfile(filepath=str(a.scene));bpy.context.view_layer.update()
deps=bpy.context.evaluated_depsgraph_get();rows=[]
for obj in sorted(bpy.context.scene.objects,key=lambda o:o.name):
    if obj.type!='MESH':continue
    evaluated=obj.evaluated_get(deps);mesh=evaluated.to_mesh();mesh.calc_loop_triangles()
    vertices=np.array([tuple(obj.matrix_world@v.co) for v in mesh.vertices],dtype=np.float64)
    triangles=np.array([tuple(t.vertices) for t in mesh.loop_triangles],dtype=np.int64)
    rows.append(dict(name=obj.name,vertices=len(vertices),triangles=len(triangles),
        bounds_m=[vertices.min(0).tolist(),vertices.max(0).tolist()],
        evaluated_geometry_sha256=hashlib.sha256(vertices.tobytes()+triangles.tobytes()).hexdigest(),
        modifiers=[dict(name=m.name,type=m.type) for m in obj.modifiers]))
    evaluated.to_mesh_clear()
a.output.write_text(json.dumps(dict(scene=str(a.scene),parts=rows,modifiers_evaluated=True,scene_modified=False),indent=2))
