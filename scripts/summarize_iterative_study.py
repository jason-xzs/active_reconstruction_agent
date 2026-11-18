"""Audit the iterative development batch; no API and no result promotion."""
from _bootstrap import ROOT
import argparse
import json
from pathlib import Path
from summarize_codex_pilot import case_report,read,lines


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'experiments/codex_harness/iterative_v5')
    args=p.parse_args();root=args.run.resolve()
    dispatch=read(root/'parallel_dispatch.json',{})
    cases=dispatch.get('active_case_paths',{'teddy':'teddy','cube':'cube','drill':'drill'})
    requests=read(ROOT/'outputs/_control/api_budget.json')['requests'];results=[]
    for name,folder in cases.items():
        path=root/folder;r={'name':name,'folder':folder,**case_report(path,requests)}
        events=lines(path/'safety.jsonl')
        if events:r['latest_state']={k:events[-1].get(k) for k in ('step','phase','grasp_success','holding_tilt_deg')}
        actions=read(path/'actions.json',[])
        r['captures_recorded']=sum(a.get('tool')=='capture_verified_view' for a in actions)
        r['actual_reorientations_completed']=sum(a.get('tool')=='reorientation_finished' for a in actions)
        r['source_manifest']=read(path/'source_manifest.json',{})
        results.append(r)
    report={'cases':results,'startup_failures':dispatch.get('startup_failures',{}),
            'scope':'Development debugging with explicit hardware startup failures. Not a formal cross-object success-rate or speed benchmark.'}
    (root/'summary.json').write_text(json.dumps(report,indent=2))
    table=['# 多轮 Codex 开发验证','','GPT-6 Sol medium；顶部＋左腕抓取、顶部＋右腕重建。最多 6 个持物视角、24 个决策边界、6 个资产版本；默认无临时 Sol 请求/token 阈值。',
           '','| 对象 | 任务状态 | 初始抓取 | 正式持物视角 | 实际完成转姿 | 建模/检查/评审/编辑工具次数 | 请求 / 已报告 token |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    for r in results:
        tools=r['successful_tools'];counts='/'.join(str(tools.get(k,0)) for k in ('reconstruct','inspect_asset','record_review','edit_asset'))
        table.append(f"| {r['name']} | {r['status']} | {r['initial_grasp_verified']} | {r['accepted_held_views'] if r['accepted_held_views'] is not None else r['captures_recorded']} | {r['actual_reorientations_completed']} | {counts} | {r['cost']['requests']} / {r['cost']['reported_tokens']:,} |")
    table+=['','部分 CLI 工具正在运行时尚未写回 summary；运行中项目不计为通过。完整资产独立验收不由模型自评替代。原两视角轮、启动失败、全部用量保留。',
            '并行设备启动遇到的 CUDA/Vulkan 配置失败在 JSON 单列，均发生在模型/抓取之前；修正设备映射后使用新目录。旧失败不覆盖。GPU 配置不同且并行运行，墙钟时间不可直接比较策略速度。',
            '','[完整记录](summary.json) · [论文差距核查](../../../docs/PAPER_GAP_AUDIT.md) · [嘴部修复图片](../iteration_diagnosis/muzzle_before_after.jpg)','']
    (root/'README.md').write_text('\n'.join(table))
    print(json.dumps([{k:r[k] for k in ('name','status','captures_recorded','actual_reorientations_completed','cost')} for r in results]))


if __name__=='__main__':main()
