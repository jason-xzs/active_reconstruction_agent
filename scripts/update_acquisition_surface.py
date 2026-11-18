"""Update a causal measured mesh for classical/CaP view selection; no model API."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
from reconstruction import load_observations
from benchmark_frozen_reconstruction import tsdf


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    source=a.run.resolve();file=source/'observations.jsonl';digest=hashlib.sha256(file.read_bytes()).hexdigest()
    out=source/'acquisition_surfaces'/digest[:16]
    if out.exists():return
    out.mkdir(parents=True)
    records=load_observations(file)
    if not records or any(r['camera'] not in ('top','wrist_right') for r in records):raise ValueError('Invalid acquisition camera input')
    mesh,report=tsdf({'color_observations':records},out,'open3d_tsdf',.001)
    mesh.export(out/'mesh.ply');mesh.export(source/'mesh.ply')
    (out/'protocol.json').write_text(json.dumps(dict(report,input_sha256=digest,API_calls=0,GT_used=False),indent=2))


if __name__=='__main__':main()
