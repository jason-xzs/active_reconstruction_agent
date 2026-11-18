"""One local inference pass on unresolved measured triangles, without new API."""
from _bootstrap import ROOT
import argparse,json,shutil
from pathlib import Path
import numpy as np
import trimesh
from geometry.part_propagation import propagate_labels, veto_observed_mask_conflicts


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mask-veto-inputs',type=Path,help='Estimated cameras/depth for vetoing extensions outside observed component masks')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    import geometry.part_propagation as implementation
    (a.output/'propagation_snapshot.py').write_bytes(Path(implementation.__file__).read_bytes())
    data=np.load(a.source/'surface_labels.npz');mesh=trimesh.Trimesh(data['vertices'],data['faces'],process=False)
    labels,inferred=propagate_labels(mesh,data['labels'])
    veto=None
    if a.mask_veto_inputs:
        from group_observed_components import match_records
        views=json.loads((a.mask_veto_inputs/'cameras.json').read_text())['views']
        records=json.loads((a.mask_veto_inputs/'rgbd_calibration.json').read_text())['color_observations']
        matched=match_records(views,records);depths={i:np.load(r['depth_npy']) for i,r in matched.items()}
        masks={}
        for path in (a.source/'part_masks').glob('part_*_view_*.npy'):
            _,label,_,view=path.stem.split('_');masks.setdefault(int(label),{})[int(view)]=np.load(path)
        if not masks:raise ValueError('Observed masks are required for the veto')
        labels,inferred,veto=veto_observed_mask_conflicts(mesh,labels,inferred,views,masks,depths)
    report=json.loads((a.source/'partition.json').read_text());declarations={}
    for row in report['parts']:declarations[-1 if row['name']=='UnresolvedSurface' else int(row['name'].split('_')[1])]=row
    lines=['# Geodesic inference on measured surface; no GT or new model call']+['v '+' '.join(map(str,v)) for v in mesh.vertices]
    parts=[]
    for label in np.unique(labels):
        ids=np.flatnonzero(labels==label);row=dict(declarations[int(label)]);row['faces']=len(ids)
        component=mesh.submesh([ids],append=True,repair=False);row['area_m2']=float(component.area);row['local_origin_m']=component.centroid.tolist()
        row['inferred_face_count']=int(inferred[ids].sum())
        if row['inferred_face_count']:row['semantic_status']='image_seeded_with_inferred_surface_extension'
        parts.append(row);lines.append('o '+row['name']);lines.extend('f '+' '.join(str(int(v)+1) for v in face) for face in mesh.faces[ids])
    (a.output/'mesh.obj').write_text('\n'.join(lines)+'\n');shutil.copy2(a.source/'mesh.ply',a.output/'mesh.ply')
    np.savez_compressed(a.output/'surface_labels.npz',vertices=mesh.vertices,faces=mesh.faces,labels=labels,inferred_faces=inferred)
    np.savez_compressed(a.output/'face_groups.npz',**{str(i):np.flatnonzero(labels==i) for i in np.unique(labels)})
    report.update(parts=parts,assigned_faces=int((labels>=0).sum()),unresolved_faces=int((labels<0).sum()),
        inferred_faces=int(inferred.sum()),propagation_distance_m=float(max(mesh.extents))*.1,
        maximum_crease_deg=30,ambiguity_margin_m=.003,GT_read=False,API_calls=0,
        scope='One bounded geometric extension of RGB-authored labels, no new parts or surfaces. Inferred ownership explicitly marked.')
    if veto is not None:report['observed_mask_veto']=veto
    (a.output/'partition.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ('inferred_faces','assigned_faces','unresolved_faces')}))


if __name__=='__main__':main()
