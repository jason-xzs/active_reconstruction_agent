"""Independently exercise every predicted mesh object's bounded local edit.

Run in Blender. This certifies edit isolation, not correct physical grouping.
No reference geometry or expected part count is read.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).parent))
from blender_part_edit_probe import state
from blender_solid_tools import scene_geometry_signature


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.output.exists():raise ValueError('Preserve previous edit audit')
    bpy.ops.wm.open_mainfile(filepath=str(args.source.resolve()))
    objects=[o for o in bpy.context.scene.objects if o.type=='MESH']
    baseline=state(objects);union=scene_geometry_signature();results=[]
    for target in objects:
        if baseline[target.name]['bounds'] is None or not baseline[target.name]['faces']:
            results.append(dict(target=target.name,accepted=False,reason='empty_or_faceless_predicted_object',
                                vertices=baseline[target.name]['vertices'],faces=baseline[target.name]['faces']))
            continue
        original=[v.co.copy() for v in target.data.vertices]
        bounds=np.asarray(baseline[target.name]['bounds']);axis=int(np.argmax(bounds[1]-bounds[0]))
        center=bounds.mean(0);inverse=target.matrix_world.inverted()
        try:
            for vertex in target.data.vertices:
                point=target.matrix_world@vertex.co
                point[axis]=center[axis]+1.1*(point[axis]-center[axis]);vertex.co=inverse@point
            target.data.update();bpy.context.view_layer.update();after=state(objects)
            extent=bounds[1,axis]-bounds[0,axis]
            measured=np.asarray(after[target.name]['bounds'])
            factor=float((measured[1,axis]-measured[0,axis])/extent) if extent>1e-12 else None
            preserved=[name for name in baseline if name!=target.name and after[name]==baseline[name]]
            material_ok=all(after[n]['materials']==baseline[n]['materials'] for n in baseline)
            changed=after[target.name]['geometry_sha256']!=baseline[target.name]['geometry_sha256']
            passed=bool(changed and factor is not None and abs(factor-1.1)<1e-5
                and len(preserved)==len(objects)-1 and material_ok)
            results.append(dict(target=target.name,source_component_id=target.get('source_component_id',target.name),
                axis=axis,requested_factor=1.1,actual_factor=factor,
                non_target_preserved=len(preserved),non_target_total=len(objects)-1,
                material_bindings_preserved=material_ok,accepted=passed,
                operations={'dimension':passed}))
        finally:
            for vertex,coordinate in zip(target.data.vertices,original):vertex.co=coordinate
            target.data.update();bpy.context.view_layer.update()
        if state(objects)!=baseline:raise RuntimeError('Edit audit failed to restore original scene')
        operations=results[-1]['operations']
        # Pose edit in world coordinates, followed by exact restoration.
        matrix=target.matrix_world.copy()
        # Assigning matrix_world back can round-trip through Blender's transform
        # decomposition and change otherwise untouched float32 coordinates.
        # Restore the exact original channels instead of decomposing a matrix.
        channels={name:getattr(target,name).copy() for name in
                  ('location','rotation_euler','rotation_quaternion','scale')}
        axis_angle=tuple(target.rotation_axis_angle)
        try:
            moved=matrix.copy();moved.translation.x+=.005;target.matrix_world=moved
            bpy.context.view_layer.update();after=state(objects)
            actual=np.asarray(after[target.name]['bounds'])-np.asarray(baseline[target.name]['bounds'])
            operations['translation']=bool(np.allclose(actual,[[.005,0,0],[.005,0,0]],atol=1e-7,rtol=0)
                and all(after[n]==baseline[n] for n in baseline if n!=target.name))
        finally:
            for name,value in channels.items():setattr(target,name,value)
            target.rotation_axis_angle=axis_angle;bpy.context.view_layer.update()
        # Remove from the scene graph, then reinsert the same retained object.
        collections=list(target.users_collection)
        try:
            for collection in collections:collection.objects.unlink(target)
            bpy.context.view_layer.update()
            remaining=state([o for o in bpy.context.scene.objects if o.type=='MESH'])
            operations['removal']=target.name not in remaining and remaining=={n:v for n,v in baseline.items() if n!=target.name}
        finally:
            for collection in collections:collection.objects.link(target)
            bpy.context.view_layer.update()
        # Override only this object's bindings; shared material datablocks are
        # never recolored because that could change neighboring components.
        materials=list(target.data.materials)
        material=bpy.data.materials.new('Audit isolated part material');material.diffuse_color=(.8,.12,.08,1.)
        try:
            target.data.materials.clear();target.data.materials.append(material)
            bpy.context.view_layer.update();after=state(objects)
            operations['material']=bool(after[target.name]['materials']!=baseline[target.name]['materials']
                and after[target.name]['geometry_sha256']==baseline[target.name]['geometry_sha256']
                and all(after[n]==baseline[n] for n in baseline if n!=target.name))
        finally:
            target.data.materials.clear()
            for original_material in materials:target.data.materials.append(original_material)
            bpy.data.materials.remove(material);bpy.context.view_layer.update()
        if state(objects)!=baseline:raise RuntimeError('Pose/removal/material audit failed to restore original scene')
        results[-1]['accepted']=all(operations.values())
    report=dict(source=str(args.source.resolve()),source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        union_geometry_signature=union,predicted_objects=len(objects),passed=sum(r['accepted'] for r in results),
        all_passed=bool(results) and all(r['accepted'] for r in results),results=results,GT_read=False,API_calls=0,
        scope='Every predicted object tested independently with dimension scaling, 5mm world translation, scene removal and isolated material assignment. Exact non-target geometry/material bindings preserved and each operation restored. This does not establish physical component correctness, automatic semantic target selection or mechanical-mate validity.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ('predicted_objects','passed','all_passed')}))


if __name__=='__main__':main()
