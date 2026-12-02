"""Deduplicate existing simulation assets and check their local mesh/URDF files.

This is an engineering inventory, not a reconstruction benchmark or test split.
"""
from _bootstrap import ROOT
import argparse,csv,hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh
from runtime.asset_config import load_asset


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    variants={}
    for path in sorted((ROOT/'data/benchmarks').glob('*/isaac/*/asset.json')):
        data=json.loads(path.read_text());variants.setdefault(data['name'],[]).append(path)
    rows=[]
    for identity,paths in sorted(variants.items()):
        # Prefer the common 160 mm controlled-scale package over diagnostic copies.
        path=next((v for v in paths if '/ycb_sim_v1/' in str(v)),paths[0])
        row=dict(identity=identity,source='YCB' if identity.startswith('ycb_') else 'Fusion360',
            asset_json=str(path),variants=[str(v) for v in paths],formal_test=False,
            exposure_status='not audited; do not claim held out',physics_validated=False)
        try:
            config=load_asset(path);mesh=trimesh.load(config['reference_mesh'],force='mesh',process=False)
            if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():raise ValueError('Empty/nonfinite mesh')
            refs=[]
            for item in ET.parse(config['urdf']).iter('mesh'):
                ref=Path(item.attrib['filename'])
                ref=ref if ref.is_absolute() else path.parent/ref
                if not ref.is_file():raise ValueError('Missing URDF mesh: '+str(ref))
                refs.append(str(ref.resolve()))
            if not refs:raise ValueError('No URDF mesh')
            row.update(structural_status='passed',mesh_sha256=hashlib.sha256(Path(config['reference_mesh']).read_bytes()).hexdigest(),
                urdf_sha256=hashlib.sha256(Path(config['urdf']).read_bytes()).hexdigest(),
                vertices=len(mesh.vertices),faces=len(mesh.faces),extents_m=(mesh.extents*config['scale']).tolist(),
                bounds_m=(mesh.bounds*config['scale']).tolist(),mass_kg=config['mass_kg'],mesh_files=refs)
        except Exception as exc:row.update(structural_status='failed',failure=str(exc))
        rows.append(row)
    report=dict(unique_objects=len(rows),configurations=sum(map(len,variants.values())),
        by_source={source:sum(r['source']==source for r in rows) for source in ('YCB','Fusion360')},
        structural_passed=sum(r['structural_status']=='passed' for r in rows),
        scope='Files, finite nonempty mesh and URDF references only. Does not validate grasping, physics or reconstruction.',
        excluded='MechBench-36 contains reference images, no ground-truth meshes; debug primitive objects excluded.',objects=rows)
    (a.output/'inventory.json').write_text(json.dumps(report,indent=2))
    fields=['identity','source','structural_status','vertices','faces','mass_kg','asset_json','exposure_status']
    with (a.output/'inventory.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in report.items() if k!='objects'}))


if __name__=='__main__':main()
