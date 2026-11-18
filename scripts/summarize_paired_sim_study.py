"""Read-only summary of every predeclared paired trial, including pending/failures."""
from _bootstrap import ROOT
import argparse,json
from pathlib import Path


def summarize(directory):
    directory=Path(directory).resolve()
    plan=json.loads((directory/'plan.json').read_text())
    track=plan.get('track','R2')
    results=json.loads((directory/'results.json').read_text()) if (directory/'results.json').exists() else []
    key=lambda r:(r['object'],r['condition'],r['method'])
    by_key={key(r):r for r in results}
    if len(by_key)!=len(results):raise ValueError('Duplicate trial outcome')
    stop_path=directory/'dispatch_stop.json'
    stop=json.loads(stop_path.read_text()) if stop_path.exists() else None
    started={j['run'] for j in stop.get('started_jobs',[])} if stop else set()
    rows=[]
    for job in plan['jobs']:
        result=by_key.get(key(job));episode=(result or {}).get('episode',{})
        evaluated=(result or {}).get('asset_evaluation' if track=='R3' else 'evaluation',{})
        metric=evaluated.get('full_surface',{})
        measured=(result or {}).get('evaluation',{}).get('full_surface',{})
        cycle=(result or {}).get('cycle_audit',{})
        rows.append(dict(object=job['object'],condition=job['condition'],method=job['method'],
            status=episode.get('episode_status','orchestration_error' if result else
                'not_started_dispatch_stopped' if stop and job['run'] not in started else 'pending'),
            failure_reason=episode.get('failure_reason',(result or {}).get('orchestration_error')),
            ended=result is not None,grasp_success=episode.get('grasp_success'),
            asset_available=(result or {}).get('delivery',{}).get('asset_available'),
            records=episode.get('accepted_observations'),
            symmetric_surface_mm=metric.get('symmetric_distance_mm',{}).get('mean'),
            fscore_2mm=metric.get('fscore_at_2mm'),
            measured_TSDF_symmetric_surface_mm=measured.get('symmetric_distance_mm',{}).get('mean'),
            measured_TSDF_fscore_2mm=measured.get('fscore_at_2mm'),
            reviewed_acquisition_and_remodel_executed=cycle.get('reviewed_acquisition_and_remodel_executed'),
            model_review_finished=cycle.get('model_review_finished'),
            complete_cycle_executed=cycle.get('complete_cycle_executed'),
            same_frozen_source=(result or {}).get('same_frozen_source'),
            full_asset_accepted=evaluated.get('full_asset_pass',False)))
    by_method={}
    for method in ('fixed','angular_nbv','agent'):
        subset=[r for r in rows if r['method']==method];ended=[r for r in subset if r['ended']]
        by_method[method]=dict(planned=len(subset),ended=len(ended),pending=len(subset)-len(ended),
            not_started_dispatch_stopped=sum(r['status']=='not_started_dispatch_stopped' for r in subset),
            administratively_interrupted=sum(r['status']=='interrupted' for r in subset),
            acquisition_completed=sum(r['status']=='completed' for r in ended),
            measured_assets=sum(r['asset_available'] is True for r in ended),
            complete_assets_accepted=sum(r['full_asset_accepted'] is True for r in ended))
        measured=[r for r in ended if r['symmetric_surface_mm'] is not None and r['fscore_2mm'] is not None]
        by_method[method].update(metric_available=len(measured),
            mean_symmetric_surface_mm=sum(r['symmetric_surface_mm'] for r in measured)/len(measured) if measured else None,
            mean_fscore_2mm=sum(r['fscore_2mm'] for r in measured)/len(measured) if measured else None)
        if track=='R3':
            by_method[method]['task_completed']=by_method[method].pop('acquisition_completed')
            by_method[method]['independent_complete_asset_acceptance_assessed']=False
            by_method[method]['complete_assets_accepted']=None
            by_method[method]['review_directed_acquire_remodel_executed']=sum(r['reviewed_acquisition_and_remodel_executed'] is True for r in ended)
    report=dict(track=track,planned=len(rows),ended=len(results),pending=len(rows)-len(results),methods=by_method,rows=rows,
        dispatch_stopped=stop is not None,
        not_started_dispatch_stopped=sum(r['status']=='not_started_dispatch_stopped' for r in rows),
        all_ended_sources_match=bool(results) and all(r.get('same_frozen_source') is True for r in results),
        formal_reserved_test=bool(plan.get('formal_test')),
        scope=('R3 full-system development comparison. Main surface metrics evaluate the final code asset; shared TSDF diagnostics remain separate. Common sensor, backend, action catalog and bounded edit budgets; Agent may select grasp and observations. Actual review/acquire/edit execution is audited. Independent complete-asset acceptance remains unassessed by the geometry evaluator; do not interpret its false placeholder as a measured full-quality success rate. ' if track=='R3' else
               'R2 acquisition comparison. Shared measured grasp/TSDF, fixed source and budgets. Agent selects views; full online C2/code reconstruction absent. ')+
              'Pending tasks are not failures. File delivery and acquisition completion are not complete asset acceptance. Metrics include failed acquisitions when a measurable partial asset exists; unavailable metrics are separately counted. Parallel wall times are not isolated speed measurements.')
    (directory/'summary.json').write_text(json.dumps(report,indent=2))
    status_text=(f"已停止新派发；{report['not_started_dispatch_stopped']} 项未开始。行政中断与算法失败分开，不能用这份不完整结果计算全组成功率。" if stop else '未结束项保留为 pending，全部既定对象和初态保留在计划中。')
    lines=['# 冻结版本仿真对照','',f'已结束 **{len(results)}/{len(rows)}** 组。'+status_text,
        '', f"{len(set(r['object'] for r in rows))} 个{'预留对象' if plan.get('formal_test') else '开发对象'} × {len(set(r['condition'] for r in rows))} 个预先指定初态 × fixed / angular NBV / Agent。"+
            ('R3：共用单腕 RGB-D、重建后端、候选空间和编辑预算；Agent 可选择抓取与观测。主列评价最终代码资产，TSDF诊断另存；完整C2和独立最终质量尚未据此认证。' if track=='R3' else '共用测量抓取、单腕部 RGB-D、TSDF、候选空间和执行预算；Agent 只负责选视角。本表不代表完整 C2 或在线代码重建系统。'),
        '', '| 对象 | 初态 | 方法 | 任务状态 | 图数 | 对称表面均值 mm ↓ | F@2 mm ↑ | 可交付资产 |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | --- |']
    fmt=lambda n,d=3:'—' if n is None else f'{n:.{d}f}'
    for row in sorted(rows,key=key):
        score=None if row['fscore_2mm'] is None else row['fscore_2mm']*100
        lines.append(f"| {row['object']} | {row['condition']} | {row['method']} | {row['status']} | {row['records'] if row['records'] is not None else '—'} | {fmt(row['symmetric_surface_mm'])} | {fmt(score,2)} | {'有' if row['asset_available'] else '—'} |")
    lines += ['', '评价为面积均匀采样点到对方完整三角面的双向距离，不做 ICP 或尺度调整；与点云 Chamfer 区分。表中 partial 测量资产不自动通过完整资产、外观或分件验收。并发任务的墙钟时间不能用作独占条件下的速度排名。',
        '', '[固定协议](protocol.json) · [预先任务表](plan.json) · [完整结果](results.json) · [源代码归档](frozen_source/source_snapshot.zip)', '']
    (directory/'README.md').write_text('\n'.join(lines))
    print(json.dumps({k:report[k] for k in ('planned','ended','pending','all_ended_sources_match','methods')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    summarize(p.parse_args().run)
