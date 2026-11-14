"""Offline helper for Blender's optional measured-source graph optimization."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from geometry.texture_graphcut import optimize_labels

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    with np.load(a.input,allow_pickle=False) as d:
        labels,report=optimize_labels(d['unary'],d['pairs'],d['initial'],float(d['penalty']))
    np.save(a.output/'labels.npy',labels)
    report['input_sha256']=hashlib.sha256(a.input.read_bytes()).hexdigest()
    (a.output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
