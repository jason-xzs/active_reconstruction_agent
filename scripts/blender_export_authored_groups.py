"""Retain an authored scene's mesh groups for a separate offline edit diagnostic."""
import argparse, hashlib, json, re, sys
from pathlib import Path
import bpy


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'scene.blend').exists():raise ValueError('Preserve previous export')
    bpy.ops.wm.open_mainfile(filepath=str(a.source.resolve()))
    converted=[dict(name=o.name,type=o.type) for o in bpy.context.scene.objects if o.type in ('CURVE','SURFACE','FONT','META')]
    if converted:
        bpy.ops.object.select_all(action='DESELECT')
        for item in converted:bpy.data.objects[item['name']].select_set(True)
        bpy.context.view_layer.objects.active=bpy.data.objects[converted[0]['name']]
        bpy.ops.object.convert(target='MESH')
    objects=sorted([o for o in bpy.context.scene.objects if o.type=='MESH'],key=lambda o:o.name)
    deps=bpy.context.evaluated_depsgraph_get();lines=[];offset=0;parts=[]
    for i,o in enumerate(objects):
        original=o.name;name=f'part_{i:02d}_'+re.sub('[^A-Za-z0-9_]','_',original)[:40]
        o.name=name;o['source_component_id']=name
        e=o.evaluated_get(deps);m=e.to_mesh()
        try:
            m.calc_loop_triangles();lines.append('o '+name)
            for v in m.vertices:lines.append('v '+' '.join(format(float(x),'.17g') for x in e.matrix_world@v.co))
            for f in m.loop_triangles:lines.append('f '+' '.join(str(offset+int(x)+1) for x in f.vertices))
            offset+=len(m.vertices)
            parts.append(dict(name=name,authored_name=original,description=original,faces=len(m.loop_triangles)))
        finally:e.to_mesh_clear()
    (a.output/'mesh.obj').write_text('\n'.join(lines)+'\n')
    bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str((a.output/'scene.blend').resolve()))
    (a.output/'partition.json').write_text(json.dumps(dict(parts=parts,source=str(a.source.resolve()),source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),GT_read=False,grouping_changed=False,
        compiled_native_surface_objects=converted,scope='One evaluated mesh group per original authored renderable object; original scene/program unchanged.'),indent=2))


if __name__=='__main__':main()
