"""Summarize a fixed-input backend batch, retaining failures and pending cases."""
from _bootstrap import ROOT
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();root=args.run.resolve()
    plan=json.loads((root/'plan.json').read_text())
    objects=list(dict.fromkeys(r['object'] for r in plan['commands']))
    execution=json.loads((root/'execution.json').read_text()) if (root/'execution.json').exists() else []
    rows=[]
    for name in objects:
        path=root/name/'metrics.json'
        results=json.loads(path.read_text())['results'] if path.exists() else []
        for method in ('tsdf','colmap'):
            item=next((r for r in results if Path(r['run']).name==method),{})
            stage=next((r for r in execution if r['object']==name and r['stage']==method),{})
            metrics=item.get('metrics') or {}
            rows.append({'object':name,'method':method,
                         'status':item.get('episode_status','failed' if stage.get('exit_code') else 'pending_evaluation'),
                         'exit_code':stage.get('exit_code'),
                         'mean_surface_mm':metrics.get('symmetric_distance_mm',{}).get('mean'),
                         'fscore_2mm':metrics.get('fscore_at_2mm')})
    aggregate={}
    for method in ('tsdf','colmap'):
        selected=[r for r in rows if r['method']==method];measured=[r for r in selected if r['mean_surface_mm'] is not None]
        aggregate[method]={'planned':len(selected),'measured':len(measured),'failed':sum(r['status']=='failed' for r in selected),
            'pending':sum(r['status']=='pending_evaluation' for r in selected),
            'mean_surface_mm':float(np.mean([r['mean_surface_mm'] for r in measured])) if measured else None,
            'mean_fscore_2mm':float(np.mean([r['fscore_2mm'] for r in measured])) if measured else None,
            'mean_fscore_2mm_all_started_missing_mesh_zero':
                float(np.mean([r['fscore_2mm'] or 0. for r in selected]))
                if all(r['status']!='pending_evaluation' for r in selected) else None}
    report={'objects':objects,'rows':rows,'aggregate':aggregate,'API_calls':0,
        'scope':'Same six of eight static fixture RGB views; TSDF additionally receives measured depth. No robot, policy, editable-part or full-asset success claim. Geometric means use available outputs; failures/pending remain explicit.'}
    (root/'summary.json').write_text(json.dumps(report,indent=2))
    lines=['# 固定输入重建批测','','同一静态八视角中六张作为输入；TSDF 用 RGB-D，COLMAP 用 RGB 与共享掩码、标定。不是机器人主动采集成功率。新增 API 为 0。',
           '','| 对象 | 方法 | 状态 | 平均表面误差 mm | F@2 mm |','| --- | --- | --- | --- | --- |']
    for r in rows:
        mm='—' if r['mean_surface_mm'] is None else f"{r['mean_surface_mm']:.3f}"
        f2='—' if r['fscore_2mm'] is None else f"{100*r['fscore_2mm']:.2f}%"
        lines.append(f"| {r['object']} | {r['method']} | {r['status']} | {mm} | {f2} |")
    lines+=['','汇总 CD 仅针对有网格的对象，同时报告其数量。无网格的失败在全对象 F@2 中记为 0；未结束对象不补 0。完整性、部件编辑与外观未在本表验收，不能把生成网格直接记为完整资产成功。独立几何评价在生成结束后读取真值，不做 ICP 或尺寸拟合。','']
    (root/'README.md').write_text('\n'.join(lines));print(json.dumps(aggregate))


if __name__=='__main__':main()
