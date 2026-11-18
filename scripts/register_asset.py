"""Wrap a textured, metre-based OBJ in a rigid URDF and asset descriptor."""
from _bootstrap import ROOT
import argparse,json,re
from pathlib import Path
from xml.sax.saxutils import escape
import trimesh


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True);p.add_argument('--mesh',type=Path,required=True)
    p.add_argument('--scale',type=float,default=1.);p.add_argument('--mass-kg',type=float,default=.08)
    p.add_argument('--xy',type=float,nargs=2,default=[0.,0.]);a=p.parse_args()
    if not re.fullmatch(r'[a-z][a-z0-9_-]{0,63}',a.name) or a.scale<=0 or a.mass_kg<=0:p.error('Invalid name, scale or mass')
    mesh=a.mesh.resolve()
    if mesh.suffix.lower()!='.obj' or not mesh.is_file():p.error('Use an OBJ with accompanying MTL/textures; export GLB/Blend to OBJ in Blender first')
    geometry=trimesh.load(mesh,force='mesh',process=False)
    if not len(geometry.faces):p.error('No triangle surface')
    position=[*a.xy,float(.75-geometry.bounds[0,2]*a.scale+.008)]
    if any(abs(v)>.18 for v in a.xy) or not .75<position[2]<1.0:p.error('Placement is outside the supported table ROI; recenter/resize the mesh')
    directory=ROOT/'assets'/a.name;directory.mkdir(exist_ok=True)
    target=directory/'asset.json';urdf=directory/'object.urdf'
    if target.exists() or urdf.exists():p.error('Asset already registered; edit its descriptor explicitly')
    import os
    mesh_relative=os.path.relpath(mesh,directory)
    urdf.write_text(f'''<?xml version="1.0"?>
<robot name="{a.name}"><link name="object">
  <visual><geometry><mesh filename="{escape(mesh_relative, {chr(34): '&quot;'})}"/></geometry></visual>
  <collision><geometry><mesh filename="{escape(mesh_relative, {chr(34): '&quot;'})}"/></geometry></collision>
</link></robot>
''')
    data={'schema_version':1,'name':a.name,'urdf':'object.urdf','reference_mesh':mesh_relative,
        'scale':a.scale,'mass_kg':a.mass_kg,'position_m':position,'table_height_m':.75,
        'scaled_extents_m':(geometry.extents*a.scale).tolist(),
        'notes':'Reference mesh is simulator/evaluator input only. Grasp localization uses captured RGB-D. Rigid-body object, not soft-body cloth.'}
    target.write_text(json.dumps(data,indent=2));print(target)
    print('Scaled XYZ extents (mm):', (geometry.extents*a.scale*1000).round(2).tolist())
    print('Franka has an 80 mm parallel-jaw opening; choose an actually graspable size and preserve MTL/texture paths.')


if __name__=='__main__':main()
