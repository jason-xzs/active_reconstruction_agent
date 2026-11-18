"""Descriptive paired R2 analysis; never treat an incomplete run as a failure."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def paired_effect(rows, baseline, metric):
    selected=[r for r in rows if r['method'] in ('agent',baseline)]
    by_key={(r['object'],r['condition'],r['method']):r for r in selected}
    if len(by_key)!=len(selected):raise ValueError('Duplicate paired outcome')
    conditions=sorted({(r['object'],r['condition']) for r in selected})
    pending=[];missing=[];effects={};pairs=[]
    for obj,condition in conditions:
        a=by_key.get((obj,condition,'agent'));b=by_key.get((obj,condition,baseline))
        if not a or not b or not a['ended'] or not b['ended']:
            pending.append([obj,condition]);continue
        if metric=='acquisition_completion':
            va=float(a['status']=='completed');vb=float(b['status']=='completed')
        else:
            va,vb=a.get(metric),b.get(metric)
            if va is None or vb is None:
                missing.append([obj,condition]);continue
            if not np.isfinite([va,vb]).all():raise ValueError('Nonfinite evaluation metric')
        effects.setdefault(obj,[]).append(va-vb)
        pairs.append(dict(object=obj,condition=condition,agent=va,baseline=vb,difference=va-vb))
    result=dict(metric=metric,baseline=baseline,planned_pairs=len(conditions),paired_observed=len(pairs),
        pending_pairs=pending,missing_metric_pairs=missing,pairs=pairs,
        interpretation='Agent minus baseline; lower is better for surface mm, higher for completion/F-score.',
        uncertainty_available=False,mean_paired_difference=None)
    # Partial-object averages change weights while a study is running. Wait
    # for every planned pair; never report an interim interval as final.
    if pending or missing or not effects:return result
    values=np.array([np.mean(v) for _,v in sorted(effects.items())]);rng=np.random.default_rng(20261114)
    boot=values[rng.integers(0,len(values),(10000,len(values)))].mean(1)
    result.update(mean_paired_difference=float(values.mean()),object_clusters=len(values),
        uncertainty_available=len(values)>=2,
        descriptive_cluster_bootstrap_95pct=np.quantile(boot,[.025,.975]).tolist() if len(values)>=2 else None,
        bootstrap_scope='Resample whole objects, retaining paired methods and initial poses; 10000 draws. Small fixed asset set, not proof of population generality. Analysis added after collection began, not preregistered inferential testing.')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    source=a.run/'summary.json';summary=json.loads(source.read_text())
    results=[paired_effect(summary['rows'],b,m) for b in ('fixed','angular_nbv')
        for m in ('acquisition_completion','symmetric_surface_mm','fscore_2mm')]
    report=dict(results=results,summary_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        all_ended_sources_match=summary['all_ended_sources_match'],GT_generation=False,API_calls=0,
        scope='Descriptive paired analysis of the frozen acquisition experiment. Failures remain in completion rates and partial-asset geometry when available. No complete-asset, C2, code-backend or isolated-speed claim.')
    (a.run/'paired_analysis.json').write_text(json.dumps(report,indent=2))
    lines=['# 配对采集对照分析','',
        '按对象整体重采样，两种初态与方法配对保留。统计方案在采集开始后补充，区间仅作描述性分析。所有既定配对结束且指标齐全后才汇总；失败保留，未完成不当作失败。','',
        '| baseline | 指标 | 有效配对 / 计划 | Agent − baseline | 描述性 95% 区间 |',
        '| --- | --- | ---: | ---: | --- |']
    for r in results:
        mean=r['mean_paired_difference'];ci=r.get('descriptive_cluster_bootstrap_95pct')
        lines.append(f"| {r['baseline']} | {r['metric']} | {r['paired_observed']}/{r['planned_pairs']} | {mean if mean is not None else '待齐全'} | {ci if ci else '—'} |")
    lines+=['','表面毫米误差差值越小越好；采集完成率与 F-score 差值越大越好。尚缺的几何指标不会被删除后当作完整结果。采集完成不代表完整资产通过。',
        '', '[逐配对数据与缺失项](paired_analysis.json) · [原始主表](README.md)','']
    (a.run/'PAIRED_ANALYSIS.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
