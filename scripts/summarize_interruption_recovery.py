"""Separate sensitivity table using exactly one audited infrastructure repeat.

Original trials/results are never changed. Algorithm failures are ineligible.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
from summarize_paired_sim_study import summarize


def recovered_results(original_plan,original_results,repeat_plan,repeat_results):
    key=lambda r:(r['object'],r['condition'],r['method'])
    planned={key(r):r for r in original_plan['jobs']}
    original={key(r):r for r in original_results}
    repeated={key(r):r for r in repeat_results}
    eligible={key(r):r for r in repeat_plan['jobs']}
    if (len(planned)!=len(original_plan['jobs']) or len(original)!=len(original_results)
            or len(repeated)!=len(repeat_results) or len(eligible)!=len(repeat_plan['jobs'])):
        raise ValueError('Duplicate trial or repeat')
    if set(original)!=set(planned) or set(repeated)!=set(eligible):
        raise ValueError('All original trials and exactly one result for every declared repeat are required')
    for k,job in eligible.items():
        proof=job.get('original_interruption',{})
        if (k not in planned or original[k].get('episode',{}).get('episode_status')!='interrupted'
                or proof.get('state')!='interrupted'
                or proof.get('reason')!='process_disappeared_without_exit_record'
                or proof.get('live_processes') or job.get('original_run')!=planned[k]['run']):
            raise ValueError('Algorithm failure or unaudited trial cannot be replaced')
        if repeated[k].get('same_frozen_source') is not True:
            raise ValueError('Repeat does not match the frozen source')
    results=[];jobs=[]
    for k,job in planned.items():
        if k in repeated:
            result={**repeated[k],'recovery_original_run':job['run'],
                'original_outcome_retained':original[k],
                'posthoc_infrastructure_repeat':True}
            jobs.append({**job,'run':eligible[k]['run'],'original_run':job['run']})
        else:
            result=dict(original[k]);jobs.append(dict(job))
        results.append(result)
    return jobs,results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True);p.add_argument('--repeats',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    def read(root,name):return json.loads((root/name).read_text())
    if any(read(root,'status.json').get('state')!='completed' for root in (a.study,a.repeats)):
        raise ValueError('Wait for both declared schedules to finish')
    oldplan=read(a.study,'plan.json');repeatplan=read(a.repeats,'plan.json')
    if read(a.study,'frozen_source/source_manifest.json')['files_sha256']!=repeatplan['files_sha256']:
        raise ValueError('Repeat archive differs from the original frozen source')
    jobs,results=recovered_results(oldplan,read(a.study,'results.json'),repeatplan,read(a.repeats,'results.json'))
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    scope='Post-hoc infrastructure recovery sensitivity analysis; each declared interrupted trial uses its one repeat regardless of outcome. All original algorithm failures retained. Original 54-row table is primary and unchanged.'
    (out/'plan.json').write_text(json.dumps({**oldplan,'jobs':jobs,'posthoc_recovery_sensitivity':True,'scope':scope},indent=2))
    (out/'results.json').write_text(json.dumps(results,indent=2))
    (out/'protocol.json').write_bytes((a.study/'protocol.json').read_bytes())
    (out/'frozen_source').symlink_to((a.study/'frozen_source').resolve(),target_is_directory=True)
    inputs=[a.study/'results.json',a.repeats/'results.json',a.repeats/'plan.json']
    (out/'recovery_provenance.json').write_text(json.dumps(dict(scope=scope,
        original_table=str(a.study.resolve()),repeat_table=str(a.repeats.resolve()),
        replaced_for_sensitivity_only=len(repeatplan['jobs']),original_results_modified=False,
        input_sha256={str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}),indent=2))
    summarize(out)
    subprocess.run([sys.executable,str(ROOT/'scripts/analyze_paired_sim_results.py'),'--run',str(out)],check=True)
    for name in ('README.md','PAIRED_ANALYSIS.md'):
        f=out/name;f.write_text('> **基础设施补测敏感性分析，非原始主表。** 每个既定中断只使用一次补测，无论成功或失败；算法失败不重跑，原54组结果不修改。详见 [来源](recovery_provenance.json)。\n\n'+f.read_text())
    (out/'status.json').write_text('{"state":"completed","original_results_modified":false}')


if __name__=='__main__':main()
