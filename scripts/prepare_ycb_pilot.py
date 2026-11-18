"""Prepare a small, attributed YCB-derived Isaac development set.

Downloads must already exist. This normalizes simulator fixtures, not the real
objects' dimensions; it does not label semantic parts or freeze a test split.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
import trimesh


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'data/benchmarks/ycb_pilot')
    parser.add_argument('--output-root',type=Path,help='Separate asset collection; refuse an existing directory')
    parser.add_argument('--native-scale',action='store_true',help='Retain downloaded scan units without normalizing length; requires separate output')
    args=parser.parse_args();root=args.root.resolve()
    if args.native_scale and not args.output_root:parser.error('--native-scale requires --output-root to preserve existing fixtures')
    destination=args.output_root.resolve() if args.output_root else root
    if args.output_root:destination.mkdir(parents=True,exist_ok=False)
    downloads=json.loads((root/'download_report.json').read_text());entries=[]
    for row in downloads:
        if row.get('status')!='downloaded':continue
        name=row['id'];source=root/name/'google_16k';raw=source/'textured.obj'
        mesh=trimesh.load(raw,force='mesh',process=False)
        lo,hi=mesh.bounds;center=(lo+hi)/2;scale=1. if args.native_scale else .16/max(hi-lo)
        out=destination/'isaac'/name;out.mkdir(parents=True,exist_ok=True)
        lines=[]
        for line in raw.read_text().splitlines():
            if line.startswith('v '):
                xyz=(np.array(list(map(float,line.split()[1:4])))-center)*scale
                line='v '+' '.join(format(x,'.12g') for x in xyz)
            lines.append(line)
        (out/'model.obj').write_text('\n'.join(lines)+'\n')
        for f in source.iterdir():
            if f.suffix.lower() in ('.mtl','.png','.jpg','.jpeg'):shutil.copy2(f,out/f.name)
        (out/'object.urdf').write_text('<?xml version="1.0"?>\n<robot name="'+name+'"><link name="object"><visual><geometry><mesh filename="model.obj"/></geometry></visual><collision><geometry><mesh filename="model.obj"/></geometry></collision></link></robot>\n')
        extents=(hi-lo)*scale
        asset={'schema_version':1,'name':'ycb_'+name,'urdf':'object.urdf','reference_mesh':'model.obj',
            'scale':1.,'mass_kg':.15,'position_m':[0.,0.,.75+float(extents[2])/2+.003],
            'table_height_m':.75,'scaled_extents_m':extents.tolist(),
            'notes':'YCB-derived development fixture. '+('Downloaded scan scale retained, without length normalization; this does not certify physical dimensions. ' if args.native_scale else 'Uniformly normalized to 160 mm; ')+
                'Mass is a controlled assumption. Source scan is simulator/evaluator-only. No semantic part labels.'}
        (out/'asset.json').write_text(json.dumps(asset,indent=2)+'\n')
        entry={'id':name,'source':row['url'],'license':'CC-BY-4.0',
            'license_source':'https://ycb-benchmarks.s3.amazonaws.com/index.html',
            'attribution':'YCB Object and Model Set; Berk Calli, Arjun Singh, Aaron Walsman, Siddhartha Srinivasa, Pieter Abbeel, Aaron M. Dollar',
            'source_archive_sha256':row['sha256'],'source_obj_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),
            'normalized_obj_sha256':hashlib.sha256((out/'model.obj').read_bytes()).hexdigest(),
            'source_bounds':mesh.bounds.tolist(),'translation_before_scale':(-center).tolist(),'scale_multiplier':float(scale),
            'normalized_extents_m':extents.tolist(),'vertices':len(mesh.vertices),'faces':len(mesh.faces),
            'mesh_watertight':bool(mesh.is_watertight),'semantic_parts_verified':False,
            'asset':str((out/'asset.json').relative_to(ROOT)),'split':row.get('split','development'),
            'physics_validated':False,'real_object_dimension_claim':False}
        entry['scale_policy']='downloaded_native_units' if args.native_scale else 'longest_dimension_160mm'
        (out/'provenance.json').write_text(json.dumps(entry,indent=2)+'\n');entries.append(entry)
    protocol=json.loads((root/'protocol.json').read_text()) if (root/'protocol.json').exists() else {}
    if args.native_scale:
        protocol=dict(name='Native-scan-scale development diagnostic',formal_test_ready=False,
            scope='Same downloaded object identities, no length normalization. Original frozen 160mm outcomes unchanged. '
                  'Post-test diagnostics on evaluated objects are development results, not another unseen test.',
            source_library=str(root),scale_policy='downloaded_native_units',mass_kg_assumed=.15)
        (destination/'protocol.json').write_text(json.dumps(protocol,indent=2))
    (destination/'manifest.json').write_text(json.dumps({'protocol':protocol.get('name','YCB-derived development pilot')+'; not the official YCB/HO3D evaluation',
        'objects':entries,'test_split_frozen':bool(protocol.get('reserved_test_ids')),
        'formal_test_ready':protocol.get('formal_test_ready',False),'generation_methods_compared':[]},indent=2)+'\n')
    print(json.dumps([{'id':x['id'],'faces':x['faces'],'extents_m':x['normalized_extents_m']} for x in entries],indent=2))


if __name__=='__main__':main()
