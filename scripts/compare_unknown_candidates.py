from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,json,sys
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--first',type=Path,required=True);p.add_argument('--second',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'))
    from harness.candidate_comparison import compare_candidates
    result=compare_candidates(a.first,a.second,a.inputs,a.output)
    print(json.dumps(dict(compared_views=len(result['views']),shown_views=result['shown_view_ids'],GT_used=False)))
