"""Locate historical artifacts, or apply an explicit checked archive move plan."""
from _bootstrap import ROOT
import argparse,json,sys
from pathlib import Path
from runtime.result_paths import resolve_artifact,resolve_result
from runtime.artifact_archive import apply_moves,validate_moves


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('locate');q.add_argument('path')
    q=sub.add_parser('archive');q.add_argument('--plan',type=Path,required=True);q.add_argument('--apply',action='store_true')
    a=p.parse_args()
    if a.action=='locate':
        path=resolve_artifact(a.path)
        if not path.exists():path=resolve_result(a.path)
        if not path.exists():p.error('No retained artifact at that path')
        print(path);return
    moves=json.loads(a.plan.read_text())['moves']
    validate_moves(ROOT,moves)
    if a.apply:print(f'Archived {apply_moves(ROOT,moves)} paths; bytes preserved, map: archive/locations.json')
    else:print(json.dumps(moves,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
