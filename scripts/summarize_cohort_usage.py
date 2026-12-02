"""Aggregate recorded CLI usage without guessing provider request counts."""
from _bootstrap import ROOT
import argparse
import json
from pathlib import Path


def sum_usage(items):
    keys=('input_tokens','cached_input_tokens','output_tokens')
    result={key:sum(int(item.get(key,0)) for item in items) for key in keys}
    result['uncached_input_tokens']=result['input_tokens']-result['cached_input_tokens']
    result['reported_usage_records']=len(items)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve();rows=[]
    for obj in json.loads((root/'cohort.json').read_text())['objects']:
        case=root/obj['id']
        for method in ('ours','viga'):
            run=case/method;values=[];unknown=[]
            if method=='ours':
                calls=sorted((run/'harness').glob('turn_*'))
                for call in calls:
                    record=call/'account_usage.json'
                    if record.exists():values.append(json.loads(record.read_text())['usage'])
                    else:unknown.append(str(call))
            else:
                calls=sorted((run/'account_calls').glob('*'))
                calls=[p for p in calls if p.is_dir()]
                for call in calls:
                    record=call/'decision_transport.json'
                    data=json.loads(record.read_text()) if record.exists() else {}
                    values.extend(data.get('reported_terminal_usage',[]))
                    if not data.get('usage_complete'):unknown.append(str(call))
            meta=json.loads((run/'metadata.json').read_text()) if (run/'metadata.json').exists() else {}
            execution=case/(method+'_execution')/'status.json'
            state=json.loads(execution.read_text()) if execution.exists() else {}
            rows.append(dict(object=obj['id'],method=method,cli_launches=len(calls),
                **sum_usage(values),unreported_or_partial_calls=unknown,
                modeling_elapsed_s=meta.get('modeling_elapsed_s',state.get('elapsed_s')),
                generation_status=meta.get('episode_status')))
    totals={}
    for method in ('ours','viga'):
        selected=[r for r in rows if r['method']==method]
        totals[method]={key:sum(r[key] for r in selected) for key in
            ('cli_launches','input_tokens','cached_input_tokens','uncached_input_tokens','output_tokens')}
        totals[method]['calls_with_incomplete_usage']=sum(len(r['unreported_or_partial_calls']) for r in selected)
    result=dict(rows=rows,totals=totals,provider_request_count=None,
        note='CLI launches are not inference request counts. Reasoning tokens are already included in output tokens. Weekly allowance is shared; its change cannot be assigned exactly to these jobs. Concurrent shared-hardware times are descriptive, not a controlled speed benchmark. VIGA preprocessing depends on the recorded Ours observations and is not included in its adapter-only time.')
    (root/'usage_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(totals))


if __name__=='__main__':main()
