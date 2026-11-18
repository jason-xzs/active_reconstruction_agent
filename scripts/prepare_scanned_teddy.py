"""Normalize the downloaded CC-BY-4.0 GSO bear, preserving its real scan/UVs."""
from _bootstrap import ROOT
from pathlib import Path
import json,hashlib
import numpy as np
p=ROOT/'assets/scanned_teddy';source=p/'meshes/model.obj'
lines=source.read_text().splitlines();vertices=np.array([[float(v) for v in line.split()[1:4]] for line in lines if line.startswith('v ')])
center=(vertices.min(axis=0)+vertices.max(axis=0))/2
scale=.11/np.ptp(vertices,axis=0).max()
result=[];index=0
for line in lines:
 if line.startswith('v '):
  xyz=(vertices[index]-center)*scale;line='v '+' '.join(f'{v:.9f}' for v in xyz);index+=1
 elif line.startswith('mtllib '):line='mtllib teddy.mtl'
 result.append(line)
(p/'teddy.obj').write_text('\n'.join(result)+'\n')
(p/'teddy.mtl').write_text((p/'meshes/model.mtl').read_text().replace('map_Kd texture.png','map_Kd materials/textures/texture.png'))
(p/'teddy.urdf').write_text('''<?xml version="1.0"?>
<robot name="scanned_teddy"><link name="object">
<inertial><mass value="0.08"/><inertia ixx="0.00005" ixy="0" ixz="0" iyy="0.00005" iyz="0" izz="0.00005"/></inertial>
<visual><geometry><mesh filename="teddy.obj"/></geometry></visual>
<collision><geometry><mesh filename="teddy.obj"/></geometry></collision>
</link></robot>''')
(p/'normalization.json').write_text(json.dumps({'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_center':center.tolist(),
 'scale':scale,'extents_m':(np.ptp(vertices,axis=0)*scale).tolist(),'vertices':len(vertices),'faces':sum(l.startswith('f ') for l in lines),
 'simulation_material':'textured scan','dynamics':'rigid scanned plush approximation; not deformable cloth'},indent=2))
print((p/'normalization.json').read_text())
