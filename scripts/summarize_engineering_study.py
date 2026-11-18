"""Read-only live/terminal report; never infer quality from process exit."""
from _bootstrap import ROOT
import argparse,json
from pathlib import Path
from collections import Counter


def load(path,default=None):
    try:return json.loads(path.read_text())
    except FileNotFoundError:return default


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);a=p.parse_args()
    study=a.study.resolve();protocol=load(study/'protocol.json');ledger=load(ROOT/'outputs/_control/api_budget.json')
    requests=[r for r in ledger['requests'] if r.get('scope_output') and Path(r['scope_output']).is_relative_to(study)]
    rows=[]
    for task in protocol['tasks']:
        run=study/'runs'/task['name'];meta=load(run/'metadata.json',{});status=load(run/'status.json',{})
        actions=load(run/'actions.json',[]);evaluation=load(study/'evaluation'/task['name']/'summary.json',{})
        metrics=next((r.get('metrics') for r in evaluation.get('methods',[]) if r['method']=='open3d_tsdf'),None)
        costs=[r for r in requests if Path(r['scope_output']).is_relative_to(run)]
        rows.append(dict(name=task['name'],method=task['method'],object=task['object'],
            state=meta.get('episode_status',status.get('state','not_started')),
            robot_process_joined=(run/'robot_exit.json').exists(),
            failure=load(run/'failure.json',load(run/'runner_failure.json')),
            accepted_held_views=sum(r.get('tool')=='capture_verified_view' for r in actions),
            retained_RGBD_records=evaluation.get('records'),
            agent_asset_versions=len(list((run/'harness_assets').glob('*/harness_asset.json'))),
            common_backend_metrics=metrics,full_asset_accepted=None,
            requests=len(costs),reported_tokens=sum(r.get('reported_tokens') or 0 for r in costs)))
    cost=dict(requests=len(requests),reported_tokens=sum(r.get('reported_tokens') or 0 for r in requests),
        in_flight=sum(r['status']=='in_flight' for r in requests),
        unknown_finished=sum(r['status']!='in_flight' and r.get('reported_tokens') is None for r in requests))
    result=dict(planned=len(rows),started=sum(r['state']!='not_started' for r in rows),
        joined=sum(r['robot_process_joined'] for r in rows),statuses=dict(Counter(r['state'] for r in rows)),
        cost=cost,rows=rows,scope='No grasp-rate metric. Partial captured surfaces remain diagnostic; no full asset acceptance inferred.')
    result['queue_paused']=(study/'STOP').exists()
    result['queue_pause_reason']=(study/'STOP').read_text().strip() if result['queue_paused'] else None
    (study/'results.json').write_text(json.dumps(result,indent=2))
    lines=['# 工程件仿真配对测评','',
        f"计划{result['planned']}轮；已启动{result['started']}轮，机器人进程已结束{result['joined']}轮。",
        f"项目用量：{cost['requests']}请求 / {cost['reported_tokens']:,}报告token；在途{cost['in_flight']}、已结束但未知用量{cost['unknown_finished']}。",'',
        '固定三工程对象、两个初态、四种采集系统。Sol/medium；每轮60请求/70万报告token阈值。抓取top＋左腕，重建top＋右腕。',
        '这是工程开发配对，不是独立未见泛化主表。未完成任务保留；部分照片的TSDF误差只作诊断，不能代替完整任务验收。',
        '', '| 任务 | 状态 | 正式持物视角 | Agent资产版本 | 停止原因 |', '| --- | --- | --- | --- | --- |']
    if result['queue_paused']:
        lines[2:2]=['**未启动队列已暂停**：'+result['queue_pause_reason'],
                    '未启动轮次不计作已执行，也不计作任务失败。已运行版本保留为开发诊断。','']
    for r in rows:
        reason=(r['failure'] or {}).get('reason','—')
        lines.append(f"| {r['name']} | {r['state']} | {r['accepted_held_views']} | {r['agent_asset_versions']} | {reason} |")
    lines+=['','[完整数据](results.json) · [预先声明协议](protocol.json) · [实验解释](../../docs/ENGINEERING_EVALUATION.md)',
        '', '源码快照用于同批版本一致性；每个任务仍可在任务内检查、修改资产和保存任务记忆。本表没有跨任务记忆收益结论。', '']
    (study/'README.md').write_text('\n'.join(lines))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))


if __name__=='__main__':main()
