"""Offline capability probe: edit one generated part, audit every other part.

No target CAD, reference labels or model calls. This measures edit isolation,
not automatic part discovery, reconstruction accuracy or functional mating.
"""
import argparse,json,hashlib,sys
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector


def state(objects):
    deps=bpy.context.evaluated_depsgraph_get();result={}
    for obj in objects:
        evaluated=obj.evaluated_get(deps);mesh=evaluated.to_mesh()
        try:
            vertices=np.array([evaluated.matrix_world@v.co for v in mesh.vertices],dtype='<f8')
            faces=[list(f.vertices) for f in mesh.polygons];payload=vertices.tobytes()+json.dumps(faces).encode()
            result[obj.name]=dict(geometry_sha256=hashlib.sha256(payload).hexdigest(),vertices=len(vertices),faces=len(faces),bounds=[vertices.min(0).tolist(),vertices.max(0).tolist()] if len(vertices) else None,materials=[m.name if m else None for m in obj.data.materials])
        finally:evaluated.to_mesh_clear()
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--part',default='Moving carriage');p.add_argument('--x-factor',type=float,default=1.1)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if not .8<=a.x_factor<=1.2:raise ValueError('Probe requires a bounded edit')
    bpy.ops.wm.open_mainfile(filepath=str(a.source.resolve()));bpy.context.preferences.filepaths.save_version=0
    objects=[o for o in bpy.context.scene.objects if o.type=='MESH'];before=state(objects)
    matches=[o for o in objects if o.name.lower().replace('_',' ')==a.part.lower().replace('_',' ')]
    if len(matches)!=1:raise ValueError('Generated part identity missing or ambiguous')
    target=matches[0]
    if before[target.name]['bounds'] is None or not before[target.name]['faces']:
        raise ValueError('Named part has no editable surface')
    bounds=np.array(before[target.name]['bounds']);center=bounds.mean(0);inv=target.matrix_world.inverted()
    for vertex in target.data.vertices:
        point=target.matrix_world@vertex.co;point.x=center[0]+a.x_factor*(point.x-center[0]);vertex.co=inv@point
    target.data.update();bpy.context.view_layer.update();after=state(objects)
    unchanged=[n for n in before if n!=target.name and before[n]==after[n]]
    assert len(unchanged)==len(objects)-1 and before.keys()==after.keys()
    actual=np.array(after[target.name]['bounds']);ratio=(actual[1,0]-actual[0,0])/(bounds[1,0]-bounds[0,0])
    assert abs(ratio-a.x_factor)<1e-5
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'scene.blend'))
    report=dict(API_calls=0,GT_read=False,source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),
        target=target.name,requested_x_factor=a.x_factor,actual_x_factor=float(ratio),generated_parts=len(objects),
        non_target_parts_preserved=len(unchanged),all_part_names_preserved=True,all_material_bindings_preserved=all(before[n]['materials']==after[n]['materials'] for n in before),
        before=before,after=after,scope='Known generated-part edit-isolation probe; not automatic segmentation, unseen-object reconstruction or mechanical-mate validation.')
    (out/'report.json').write_text(json.dumps(report,indent=2));(out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes());print(json.dumps({k:v for k,v in report.items() if k not in ('before','after')},indent=2))


if __name__=='__main__':main()
