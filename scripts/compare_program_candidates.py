from _bootstrap import ROOT
import argparse,json,hashlib
from pathlib import Path
import trimesh
from geometry.program_candidate_check import compare_candidates

def main():
    p=argparse.ArgumentParser();p.add_argument('--first',type=Path,required=True);p.add_argument('--second',type=Path,required=True)
    p.add_argument('--fit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--regions',type=Path);a=p.parse_args()
    fit=json.loads(a.fit.read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if sha(a.first)!=fit['input_sha256'][fit['source_mesh']]:raise ValueError('Alignment must be estimated from the original model')
    for path,digest in fit['input_sha256'].items():
        if sha(path)!=digest:raise ValueError('Measurement or fitted model changed')
    result=compare_candidates(trimesh.load(a.first,force='mesh',process=False),trimesh.load(a.second,force='mesh',process=False),
        fit['measurement'],fit,regions=json.loads(a.regions.read_text()) if a.regions else None,output=a.output)
    result['files_sha256']={str(p):sha(p) for p in (a.first,a.second,a.fit)}
    (a.output/'report.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(source_views=result['accepted_source_view_ids'],views=[{k:v for k,v in r.items() if k!='image'} for r in result['views']])))

if __name__=='__main__':main()
