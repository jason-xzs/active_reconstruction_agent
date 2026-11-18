"""Collect retained v9 evidence and incremental CLI usage without transcript export."""
from _bootstrap import ROOT
import argparse,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();usage=[]
    for path in sorted(root.rglob('harness/turns.jsonl')):
        rows=[json.loads(s) for s in path.read_text().splitlines() if s.strip()];totals={k:0 for k in ('input_tokens','cached_input_tokens','output_tokens')};missing=0
        for row in rows:
            u=row.get('usage')
            if not u:missing+=1;continue
            for key in totals:totals[key]+=u.get(key) or 0
        usage.append(dict(task=str(path.parent.parent.relative_to(root)),kind='harness_cli_handoffs',cli_invocations=len(rows),unreported_invocations=missing,uncached_input_tokens=totals['input_tokens']-totals['cached_input_tokens'],**totals))
    for path in sorted(root.rglob('*_transport.json')):
        d=json.loads(path.read_text())
        if d.get('authentication')!='chatgpt':continue
        totals={k:sum(u.get(k) or 0 for u in d.get('reported_terminal_usage',[])) for k in ('input_tokens','cached_input_tokens','output_tokens')}
        usage.append(dict(task=str(path.relative_to(root)),kind='account_vision_cli',cli_invocations=1,usage_complete=d.get('usage_complete'),uncached_input_tokens=totals['input_tokens']-totals['cached_input_tokens'],**totals))
    (root/'child_usage.json').write_text(json.dumps(dict(scope='Recorded child CLI usage only. Resumed harness rows already contain per-thread increments; never sum the same cumulative session transcript once per process. Shared account percentage also includes this parent and other sessions. Missing usage is not zero.',rows=sorted(usage,key=lambda r:r['uncached_input_tokens'],reverse=True)),indent=2))
    jobs=[]
    for path in sorted(root.rglob('status.json')):
        if 'simulator_cache' in path.parts:continue
        d=json.loads(path.read_text())
        if isinstance(d,dict) and 'state' in d:
            retirement=path.parent/'source_retirement.json';jobs.append(dict(path=str(path.parent.relative_to(root)),**d,private_source_retired=json.loads(retirement.read_text()).get('retired') if retirement.exists() else None))
    (root/'RUNS.json').write_text(json.dumps(jobs,indent=2))
    semantic=[];base=root/'semantic_units_comparison'
    for kind in ('ours','viga','procedura'):
        path=base/kind/'summary.json'
        if not path.exists():continue
        d=json.loads(path.read_text());semantic.append(dict(method=kind,required_units=d['required_semantic_units'],supported_units=d['supported_required_units'],editable_units=d['correct_unit_with_four_individual_edit_probes'],inventory_sha256=d['inventory_sha256'],report=str(path)))
    (root/'semantic_units_comparison/results.json').write_text(json.dumps(dict(rows=semantic,scope='One object, one independent-context model review per candidate, common final-mesh representation and common turntable evidence. Input-only v2 inventory with permitted alternatives, no CAD labels. This is a development comparison, not native code-editor replication, formal human acceptance, or directly comparable to prior 13-target scores.'),indent=2))
    print(json.dumps(dict(jobs=len(jobs),running=[r['path'] for r in jobs if r['state']=='running'],child_uncached_input=sum(r['uncached_input_tokens'] for r in usage),child_output=sum(r['output_tokens'] for r in usage))))


if __name__=='__main__':main()
