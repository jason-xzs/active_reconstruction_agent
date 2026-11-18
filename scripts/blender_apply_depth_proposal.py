"""Apply a frozen, accepted sensor-only vertex proposal without changing UVs."""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--proposal', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    report = json.loads((args.proposal.parent / 'fit.json').read_text())
    if not report['candidate_accepted']:
        raise ValueError('Cannot apply a rejected depth proposal')
    data = np.load(args.proposal)
    original, candidate = data['original'], data['candidate']
    tree = KDTree(len(original))
    for index, point in enumerate(original):
        tree.insert(Vector(point), index)
    tree.balance()
    bpy.ops.wm.open_mainfile(filepath=str(args.source))
    matched = []
    mapped_faces = []
    objects = []
    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH':
            continue
        if obj.modifiers:
            raise ValueError('Apply requires a completed mesh without modifiers')
        mapping = []
        inverse = obj.matrix_world.inverted()
        for vertex in obj.data.vertices:
            _, index, distance = tree.find(obj.matrix_world @ vertex.co)
            if distance > 1e-7:
                raise ValueError(f'Unmatched scene vertex: {obj.name}, {distance}')
            mapping.append(index)
            matched.append(index)
            vertex.co = inverse @ Vector(candidate[index])
        obj.data.calc_loop_triangles()
        mapped_faces.extend(tuple(sorted(mapping[i] for i in face.vertices))
                            for face in obj.data.loop_triangles)
        obj.data.update()
        objects.append({'name': obj.name, 'vertices': len(mapping)})
    if len(matched) != len(original) or len(set(matched)) != len(original):
        raise ValueError('Scene / proposal mapping must be bijective')
    expected = sorted(tuple(sorted(face)) for face in data['faces'])
    if sorted(mapped_faces) != expected:
        raise ValueError('Scene / proposal triangle connectivity differs')
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output))
    args.output.with_suffix('.application.json').write_text(json.dumps({
        'proposal': str(args.proposal), 'objects': objects,
        'vertices': len(matched), 'faces': len(mapped_faces),
        'bijective_mapping': True, 'topology_unchanged': True,
        'UV_materials_preserved': True, 'GT_read': False,
    }, indent=2))


if __name__ == '__main__':
    main()
