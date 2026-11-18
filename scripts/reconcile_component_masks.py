"""Withdraw cross-view contradictory component labels; never alter geometry."""
from _bootstrap import ROOT
import argparse,json,shutil
from pathlib import Path
import numpy as np
import trimesh
from geometry.part_propagation import veto_observed_mask_conflicts
from group_observed_components import match_records


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes());data=np.load(a.source/'surface_labels.npz');mesh=trimesh.Trimesh(data['vertices'],data['faces'],process=False)
    original=data['labels'];views=json.loads((a.inputs/'cameras.json').read_text())['views'];records=json.loads((a.inputs/'rgbd_calibration.json').read_text())['color_observations'];matched=match_records(views,records);depths={i:np.load(r['depth_npy']) for i,r in matched.items()};masks={}
    for path in (a.source/'part_masks').glob('part_*_view_*.npy'):
        _,label,_,view=path.stem.split('_');masks.setdefault(int(label),{})[int(view)]=np.load(path)
    labels,_,audit=veto_observed_mask_conflicts(mesh,original,original>=0,views,masks,depths)
    report=json.loads((a.source/'partition.json').read_text());declarations={-1 if r['name']=='UnresolvedSurface' else int(r['name'].split('_')[1]):r for r in report['parts']}
    lines=['# Cross-view component mask contradiction withdrawal; geometry unchanged']+['v '+' '.join(format(float(v),'.17g') for v in xyz) for xyz in mesh.vertices];parts=[]
    for label in sorted(np.unique(labels)):
        ids=np.flatnonzero(labels==label);row=dict(declarations[int(label)]);component=mesh.submesh([ids],append=True,repair=False);row.update(faces=len(ids),area_m2=float(component.area),local_origin_m=component.centroid.tolist());parts.append(row)
        lines.append('o '+row['name']);lines.extend('f '+' '.join(str(int(v)+1) for v in face) for face in mesh.faces[ids])
    (out/'mesh.obj').write_text('\n'.join(lines)+'\n');shutil.copy2(a.source/'mesh.ply',out/'mesh.ply');shutil.copy2(a.source/'proposal.json',out/'proposal.json');shutil.copytree(a.source/'part_masks',out/'part_masks')
    np.savez_compressed(out/'surface_labels.npz',vertices=mesh.vertices,faces=mesh.faces,labels=labels)
    np.savez_compressed(out/'face_groups.npz',**{str(i):np.flatnonzero(labels==i) for i in np.unique(labels)})
    report.update(parts=parts,assigned_faces=int((labels>=0).sum()),unresolved_faces=int((labels<0).sum()),
        withdrawn_faces=int((original!=labels).sum()),mask_contradiction_audit=audit,GT_read=False,API_calls=0,
        scope='All existing component labels checked against every available same-identity mask; visible depth-supported contradictions are withdrawn to unresolved. Not a semantic acceptance certificate.')
    (out/'partition.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(withdrawn_faces=report['withdrawn_faces'],unresolved_faces=report['unresolved_faces'])))


if __name__=='__main__':main()
