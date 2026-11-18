"""Same local edit request with component selection or unlocalized selection.

Actual Blender execution with independent restoration and non-target checks.
The whole-selection control is a mechanism ablation, not a learned competing
editor: a monolithic mesh with a capable region selector could still edit well.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from blender_part_edit_probe import state


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if a.output.exists():raise ValueError('Preserve prior experiment')
    bpy.ops.wm.open_mainfile(filepath=str(a.source.resolve()))
    objects=[o for o in bpy.context.scene.objects if o.type=='MESH'];baseline=state(objects)
    rows=[]
    for scope in ('component','whole'):
        results=[]
        for target in objects:
            selected=[target] if scope=='component' else objects
            bounds=np.asarray(baseline[target.name]['bounds']);axis=int(np.argmax(bounds[1]-bounds[0]));center=bounds.mean(0)
            operations={};preservation={}
            for operation in ('dimension','translation','removal','material'):
                coords={o.name:[v.co.copy() for v in o.data.vertices] for o in selected}
                matrices={o.name:o.matrix_world.copy() for o in selected}
                collections={o.name:list(o.users_collection) for o in selected}
                materials={o.name:list(o.data.materials) for o in selected}
                material=None
                try:
                    if operation=='material':
                        material=bpy.data.materials.new('scope_probe');material.diffuse_color=(.8,.12,.08,1.)
                    for o in selected:
                        if operation=='dimension':
                            inverse=o.matrix_world.inverted()
                            for v in o.data.vertices:
                                point=o.matrix_world@v.co;point[axis]=center[axis]+1.1*(point[axis]-center[axis]);v.co=inverse@point
                            o.data.update()
                        elif operation=='translation':
                            matrix=o.matrix_world.copy();matrix.translation.x+=.005;o.matrix_world=matrix
                        elif operation=='removal':
                            for collection in collections[o.name]:collection.objects.unlink(o)
                        else:o.data.materials.clear();o.data.materials.append(material)
                    bpy.context.view_layer.update();after=state([o for o in bpy.context.scene.objects if o.type=='MESH'])
                    preserved=all(after.get(n)==baseline[n] for n in baseline if n!=target.name)
                    preservation[operation]=preserved
                    if operation=='removal':target_ok=target.name not in after
                    elif operation=='material':target_ok=after[target.name]['materials']!=baseline[target.name]['materials'] and after[target.name]['geometry_sha256']==baseline[target.name]['geometry_sha256']
                    elif operation=='translation':target_ok=np.allclose(np.array(after[target.name]['bounds'])-bounds,[[.005,0,0]]*2,atol=1e-7,rtol=0)
                    else:
                        actual=np.array(after[target.name]['bounds']);extent=bounds[1,axis]-bounds[0,axis]
                        target_ok=extent>0 and abs((actual[1,axis]-actual[0,axis])/extent-1.1)<1e-5
                    operations[operation]=bool(target_ok and preserved)
                finally:
                    for o in selected:
                        if operation=='dimension':
                            for v,coordinate in zip(o.data.vertices,coords[o.name]):v.co=coordinate
                            o.data.update()
                        elif operation=='translation':o.matrix_world=matrices[o.name]
                        elif operation=='removal':
                            for collection in collections[o.name]:collection.objects.link(o)
                        else:
                            o.data.materials.clear()
                            for old in materials[o.name]:o.data.materials.append(old)
                    if material:bpy.data.materials.remove(material)
                    bpy.context.view_layer.update()
                    if state(objects)!=baseline:raise RuntimeError('Probe did not restore the source state')
            results.append(dict(target=target.name,operations=operations,non_target_preserved=preservation,accepted=all(operations.values())))
        rows.append(dict(selection_scope=scope,results=results,passed=sum(r['accepted'] for r in results),predicted_objects=len(objects)))
    report=dict(source=str(a.source.resolve()),source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),GT_read=False,
        conditions=rows,commands='Same target, target-centered +10% longest dimension, +5mm world X translation, removal, material replacement',
        scope='Single-asset edit-selection mechanism ablation; whole mode applies each local request to every surface. This is not a learned whole-mesh editor baseline and does not validate semantic identity.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps([{k:r[k] for k in ('selection_scope','passed','predicted_objects')} for r in rows]))


if __name__=='__main__':main()
