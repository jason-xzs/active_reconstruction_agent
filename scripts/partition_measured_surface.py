"""Export geometry-only component proposals; read no reference mesh/part labels."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import trimesh
from geometry.measured_partition import partition_surface


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--voxel-m',type=float,default=.00075)
    p.add_argument('--single-unresolved',action='store_true',help='Initialization ablation: one unchanged measured surface, without precomputed plane groups')
    a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    mesh=trimesh.load(a.mesh,force='mesh',process=False)
    if a.single_unresolved:
        groups={-1:np.arange(len(mesh.faces))}
        report=dict(planes=0,groups=1,group_faces={'-1':len(mesh.faces)},surface_preserved=True,
            initialization='single_unresolved_measured_surface',GT_read=False,
            source_part_count_used=False,semantic_parts_verified=False)
    else:
        groups,report=partition_surface(mesh,voxel_m=a.voxel_m)
        report['initialization']='measured_plane_proposals'
    lines=['# Measured geometric groups; physical part identity unverified']
    lines+=['v '+' '.join(format(float(x),'.17g') for x in vertex) for vertex in mesh.vertices]
    scene=trimesh.Scene();parts=[]
    for index,(label,faces) in enumerate(sorted(groups.items())):
        name='UnknownMeasuredSurface' if label<0 else f'MeasuredGroup_{index:02d}'
        lines.append('o '+name)
        lines+=['f '+' '.join(str(int(x)+1) for x in face) for face in mesh.faces[faces]]
        component=mesh.submesh([faces],append=True,repair=False)
        scene.add_geometry(component,geom_name=name,node_name=name)
        parts.append(dict(name=name,faces=len(faces),area_m2=float(component.area),bounds=component.bounds.tolist()))
    (out/'mesh.obj').write_text('\n'.join(lines)+'\n')
    mesh.export(out/'mesh.ply');scene.export(out/'mesh.glb')
    np.savez_compressed(out/'face_groups.npz',**{str(k):v for k,v in groups.items()})
    report.update(source=str(a.mesh.resolve()),source_sha256=hashlib.sha256(a.mesh.read_bytes()).hexdigest(),parts=parts,
        prediction_sha256=hashlib.sha256((out/'mesh.obj').read_bytes()).hexdigest(),
        implementation_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__),ROOT/'src/geometry/measured_partition.py')})
    (out/'partition.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ('planes','groups','group_faces','surface_preserved')}))


if __name__=='__main__':main()
