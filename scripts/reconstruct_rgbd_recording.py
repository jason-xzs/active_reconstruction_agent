"""Replay registered RGB-D with a common surface/appearance backend, no API.

Selecting one historical stream retains its historical registration provenance;
it never converts a multi-camera acquisition into an autonomous single-camera run.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
from collections import Counter
from reconstruction import load_observations
from benchmark_frozen_reconstruction import tsdf


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--camera')
    p.add_argument('--backend',choices=('project_tsdf','open3d_tsdf'),default='project_tsdf')
    p.add_argument('--texture',action='store_true');p.add_argument('--voxel-m',type=float,default=.00075)
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    records=load_observations(source/'observations.jsonl')
    if a.camera:records=[r for r in records if r['camera']==a.camera]
    (out/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    mesh,report=tsdf(dict(color_observations=records),out,a.backend,a.voxel_m)
    mesh.export(out/'mesh.ply');mesh.export(out/'mesh.obj')
    (out/'fusion.json').write_text(json.dumps(report,indent=2))
    if a.texture:
        from fit_rgb_part import export_measured_asset
        export_measured_asset(out,out,records=records)
    source_meta=json.loads((source/'metadata.json').read_text())
    metadata=json.loads((out/'metadata.json').read_text()) if (out/'metadata.json').exists() else {}
    metadata.update(episode_status='completed',source_episode_status=source_meta['episode_status'],
        object=source_meta.get('object'),object_scale=source_meta.get('object_scale',1.),
        source=str(source),API_calls=0,new_robot_episode=False,robot_reexecuted=False,
        method=a.backend,full_asset_accepted=False,GT_generation=False,
        selected_camera=a.camera,retained_record_counts=dict(Counter(r['camera'] for r in records)),
        registration_provenance='Inherited unchanged from source acquisition; camera filtering is only a backend ablation',
        prediction_sha256=hashlib.sha256((out/'mesh.ply').read_bytes()).hexdigest())
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    # Copy evaluation frame only after prediction is generated and hashed.
    (out/'evaluation').mkdir();shutil.copy2(source/'evaluation/reference_frame.json',out/'evaluation/reference_frame.json')
    print(json.dumps(metadata),flush=True)


if __name__=='__main__':main()
