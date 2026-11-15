"""Partition retained triangles while keeping their UVs and materials."""
from collections import defaultdict
from pathlib import Path
import hashlib,json
import bpy,bmesh
import numpy as np
from mathutils import Vector


def apply_groups(spec,inputs,output):
    path=Path(inputs)/'surface_labels.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']:
        raise ValueError('Measured component assignment changed')
    def key(triangle):
        return tuple(sorted(map(tuple,np.rint(triangle*1e6).astype(np.int64))))
    with np.load(path,allow_pickle=False) as data:
        triangles=data['vertices'][data['faces']];labels=data['labels']
    lookup=defaultdict(list)
    for triangle,label in zip(triangles,labels):lookup[key(triangle)].append(int(label))
    originals=[o for o in bpy.context.scene.objects if o.type=='MESH']
    assignments=[]
    # Validate every face before changing the retained scene. No nearest-face
    # fallback: changed geometry requires a fresh component proposal.
    for obj in originals:
        if obj.modifiers:raise ValueError('Apply component grouping to an unmodified measured mesh')
        world=np.array([obj.matrix_world@v.co for v in obj.data.vertices])
        labels=[]
        for face in obj.data.polygons:
            if len(face.vertices)!=3:raise ValueError('Measured component grouping requires triangles')
            candidates=lookup.get(key(world[list(face.vertices)]),[])
            if not candidates or len(set(candidates))>1:raise ValueError('Component assignment does not match retained triangles')
            labels.append(candidates.pop())
        assignments.append((obj,np.asarray(labels)))
    if any(lookup.values()):raise ValueError('Retained scene omits assigned triangles')
    results=[];grouped=defaultdict(list)
    for obj,labels in assignments:
        matrix=obj.matrix_world.copy()
        for label in np.unique(labels):
            clone=obj.copy();clone.data=obj.data.copy();clone.parent=None
            bpy.context.collection.objects.link(clone);clone.matrix_world=matrix
            grouped[int(label)].append(clone)
            bm=bmesh.new()
            try:
                bm.from_mesh(clone.data);bm.faces.ensure_lookup_table()
                bmesh.ops.delete(bm,geom=[f for f in bm.faces if labels[f.index]!=label],context='FACES')
                bmesh.ops.delete(bm,geom=[v for v in bm.verts if not v.link_faces],context='VERTS')
                bm.to_mesh(clone.data)
            finally:bm.free()
        bpy.data.objects.remove(obj,do_unlink=True)
    for label,objects in sorted(grouped.items()):
        bpy.ops.object.select_all(action='DESELECT')
        for obj in objects:obj.select_set(True)
        bpy.context.view_layer.objects.active=objects[0]
        if len(objects)>1:bpy.ops.object.join()
        obj=objects[0];obj.name=spec['names'][str(label)]
        center=sum((v.co for v in obj.data.vertices),Vector())/len(obj.data.vertices)
        # Keep the retained mesh coordinates bit-for-bit. Recentring float32
        # vertices can cross an audit quantization boundary even at nanometres.
        # Publish the measured pivot separately for explicit component edits.
        obj['observed_pivot_world_m']=list(obj.matrix_world@center)
        obj['component_status']='unresolved' if label<0 else 'RGB_supported_hypothesis'
        results.append(dict(name=obj.name,faces=len(obj.data.polygons),
            UV_layers=[l.name for l in obj.data.uv_layers],
            materials=[m.name if m else None for m in obj.data.materials],
            T_object_component=[list(row) for row in obj.matrix_world],
            observed_pivot_world_m=list(obj.matrix_world@center),
            origin_source='retained mesh frame; separate observed centroid pivot, no mechanical joint frame'))
    report=dict(parts=results,GT_read=False,semantic_parts_verified=False,
                source_assignment_sha256=spec['sha256'],material_and_UV_copied=True)
    (Path(output)/'observed_component_adoption.json').write_text(json.dumps(report,indent=2))
    return report
