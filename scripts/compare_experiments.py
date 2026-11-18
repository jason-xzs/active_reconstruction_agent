"""Offline comparison of finished experiments, retaining failures and method provenance."""
from _bootstrap import ROOT
import argparse
import json
from pathlib import Path
from runtime.result_paths import resolve_result


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def f_auc_by_views(rounds, budget):
    """Area of the available F@5 checkpoint vs supplemental-capture budget.

    A checkpoint is available from its completed model round; forward hold,
    no interpolation from future models. Retained assets persist after failures.
    This is a project capture-budget metric, not AURORA's reported time F-AUC.
    """
    if budget <= 0:
        raise ValueError('Capture budget must be positive')
    previous_x, value, area = 0., 0., 0.
    for row in sorted(rounds,key=lambda r:r['round']):
        x = min(float(row['round']), float(budget))
        if x < 0:
            raise ValueError('Negative reconstruction round')
        area += (x-previous_x)*value
        previous_x = x
        value = float(row['fscore_at_5mm'])
        if not 0 <= value <= 1:
            raise ValueError('Invalid F-score')
        if x == budget:
            break
    return (area+(budget-previous_x)*value)/budget


def summarize(run, budget):
    run=resolve_result(run)
    state=read(run/'status.json',{})
    if state.get('state') in ('running','queued','waiting_key','waiting_retry'):
        raise ValueError(f'{run.name} is still running; evaluate only after completion')
    meta=read(run/'metadata.json',{})
    online=read(run/'online_metrics.json',{})
    rounds=online.get('rounds',[])
    final=rounds[-1] if rounds else read(run/'metrics.json',{})
    events=[]
    files=[run/'agent_api.jsonl',run/'perception_api.jsonl',run/'viga_api.jsonl',run/'procedura_api.jsonl']
    files+=sorted((run/'models').glob('round_*/viga_api.jsonl')) if (run/'models').exists() else []
    for p in files:
        if p.exists():events.extend(json.loads(l) for l in p.read_text().splitlines() if l.strip())
    quality=read(run/'asset_quality.json',{})
    api={'recorded_events':len(events),'requested_models':sorted({str(e.get('model')) for e in events}),
         'returned_models':sorted({str(e['response_model']) for e in events if e.get('response_model')}),
         'elapsed_s':sum(float(e.get('elapsed_s',0)) for e in events),
         'input_tokens':sum(int((e.get('usage') or {}).get('input_tokens',0)) for e in events),
         'output_tokens':sum(int((e.get('usage') or {}).get('output_tokens',0)) for e in events),
         'scope':'Actual workload audit events; preflight excluded. CaP/VIGA aggregate transport retries within logical calls; Procedura records transport attempts. Event counts are not directly comparable logical-call budgets; absent usage is not zero-cost evidence.'}
    geometry={k:final[k] for k in final if k.startswith(('fscore_','precision_','recall_'))}
    geometry.update(chamfer_mm=final.get('chamfer_mean_m',0)*1000 if 'chamfer_mean_m' in final else None,
        p95_mm=final.get('symmetric_distance_mm',{}).get('p95'),
        normal_consistency=final.get('normal_consistency_unoriented'))
    return {'name':run.name,'source':str(run),'framework':meta.get('framework',meta.get('reconstruction_backend')),
        'status':state.get('state',meta.get('episode_status','unknown')),
        'failure':read(run/'failure.json'), 'grasp_success':meta.get('grasp_success'),
        'model_complete':meta.get('model_complete'),'sensor_mode':meta.get('sensor_mode'),
        'geometry':geometry,'online_model_rounds':len(rounds),
        'f5_capture_budget_auc':f_auc_by_views(rounds,budget) if rounds else None,
        'auc_protocol':{'capture_budget':budget,'axis':'additional accepted acquisition/model rounds',
            'integration':'causal piecewise constant; retain last checkpoint through the common budget',
            'failure_policy':'Retained asset quality and failed task status both reported; not a success score'},
        'appearance':quality.get('canonical_render_comparison'),
        'lpips':read(run/'lpips.json'),
        'input_audit':read(run/'input_audit.json'),'api':api}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--capture-budget',type=int,default=6)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    rows=[summarize(r.resolve(),a.capture_budget) for r in a.runs]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({'protocol':'docs/experiment_protocol.md','runs':rows},indent=2))
    for r in rows:print(r['name'],r['status'],r['geometry'])


if __name__=='__main__':main()
