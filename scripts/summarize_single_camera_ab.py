"""Summarize all declared single-camera trials, keeping failed partial assets."""
from _bootstrap import ROOT
import argparse,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    root=a.run;plan=json.loads((root/'plan.json').read_text());results=json.loads((root/'results.json').read_text())
    index={(r['object'],r['setup']):r for r in results}
    if len(index)!=len(results):raise ValueError('Duplicate camera trial')
    rows=[]
    for job in plan['jobs']:
        result=index.get((job['object'],job['setup']),{});e=result.get('episode',{});m=result.get('metrics',{}).get('full_surface',{})
        rows.append(dict(object=job['object'],setup=job['setup'],ended=bool(result),
            acquisition_status=e.get('episode_status','pending'),failure_reason=e.get('failure_reason',result.get('orchestration_error')),
            accepted_photos=e.get('accepted_observations'),simulated_seconds=e.get('simulated_seconds'),
            concurrent_wall_seconds=e.get('wall_seconds'),surface_mean_mm=m.get('symmetric_distance_mm',{}).get('mean'),
            fscore_2mm=m.get('fscore_at_2mm'),action_API_calls=e.get('action_API_calls'),
            complete_asset_accepted=False))
    scope=('Three development objects, one centered pose, shared Sol/high view planner, measured grasp and TSDF. '
           'One RGB-D camera per setup. Same maximum physics/keyframe/view budget; wrist may take three pregrasp views, top one. '
           'All failures included, partial geometry reported separately. No full code reconstruction, C2, generalization, or isolated speed claim.')
    report=dict(planned=len(plan['jobs']),ended=len(results),rows=rows,scope=scope,GT_evaluation_only=True)
    (root/'summary.json').write_text(json.dumps(report,indent=2))
    text=['# 单顶部 / 单腕部 RGB-D 对照','',f"已结束 {len(results)}/{len(plan['jobs'])} 组。三个开发对象、一个中心初态，Sol/high 选择视角，共同测量抓取与 TSDF 后端。",
        '', '| 对象 | 单相机布置 | 采集状态 | 照片 | 表面均差 mm ↓ | F@2 mm ↑ | 仿真运动时间 s |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    fmt=lambda x,n=3:'—' if x is None else f'{x:.{n}f}'
    for r in sorted(rows,key=lambda r:(r['object'],r['setup'])):
        text.append(f"| {r['object']} | {r['setup']} | {r['acquisition_status']} | {r['accepted_photos']} | {fmt(r['surface_mean_mm'])} | {fmt(None if r['fscore_2mm'] is None else 100*r['fscore_2mm'],2)}% | {fmt(r['simulated_seconds'],1)} |")
    text+=['','两边最多物理步数、关键帧数和持物观察数相同，实际照片数不同；顶部抓前拍 1 张，腕部最多拍 3 张。两个方案都允许持物臂转姿，顶部方案固定右臂。',
        '', '电钻与夹具的腕部采集几何更准确；杯子两边失败，不能从已成功对象推断通用成功率。这里只有 3 个开发对象的一次初态，不作显著性或完整系统优劣结论。仿真运动时间不含模型等待，真实墙钟受并发影响，均不等于真机总时间。',
        '', '失败原因：']
    text += [f"- {r['object']} / {r['setup']}: `{r['failure_reason']}`。部分资产指标保留，任务仍失败。" for r in rows if r['failure_reason']]
    text+=['','[冻结协议](protocol.json) · [完整结果](results.json) · [摘要](summary.json) · [源码归档](source_snapshot.zip)','']
    (root/'README.md').write_text('\n'.join(text))
    print(json.dumps(dict(planned=report['planned'],ended=report['ended'])))


if __name__=='__main__':main()
