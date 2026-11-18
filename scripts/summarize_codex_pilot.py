"""Read-only evidence audit for the prespecified Codex development pilot; no API."""
from _bootstrap import ROOT
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def lines(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # A running writer can have one incomplete final line.
    return result


def case_report(folder, requests):
    meta = read(folder / 'metadata.json', {})
    failure = read(folder / 'failure.json')
    exit_result = read(folder / 'robot_exit.json')
    operator_stop = read(folder / 'operator_stop.json')
    process_interruption = read(folder / 'process_interruption.json')
    summary = read(folder / 'harness/summary.json', {})
    continuation = read(folder / 'postcapture_review/continuation.json')
    transport = lines(folder / 'harness_transport_errors.jsonl')
    events = lines(folder / 'harness/memory/events.jsonl')
    turns = lines(folder / 'harness/turns.jsonl')
    safety = lines(folder / 'safety.jsonl')
    records = lines(folder / 'reconstruction_observations.jsonl')
    actions = read(folder / 'actions.json', [])
    attempts = (meta.get('grasp_attempts', []) if meta else
                [a['attempt'] for a in actions if a.get('tool') == 'verify_grasp' and isinstance(a.get('attempt'), dict)])
    held_views = (meta.get('held_views_accepted') if meta else
                  sum(a.get('tool') == 'capture_verified_view' for a in actions) if actions else None)
    prefix = str(folder.resolve())
    costs = [r for r in requests if r['scope_output'] == prefix or r['scope_output'].startswith(prefix + '/')]
    continuation_costs = [r for r in costs if r['scope_output'].startswith(prefix + '/postcapture_review')]
    successful_tools = [e['tool'] for e in events if e.get('kind') == 'tool_result' and e.get('status') == 'completed']
    assets = []
    for p in sorted((folder / 'harness_assets').glob('version_*/harness_asset.json')):
        a = read(p, {})
        fusion = read(p.parent / 'fusion.json', {})
        inputs = fusion.get('input_records', [])
        assets.append({'path': str(p.parent.relative_to(folder)), 'operation': a.get('operation'),
                       'mesh_sha256': a.get('mesh_sha256'), 'faces': a.get('faces'),
                       'input_records': len(inputs) if inputs else None,
                       'input_fingerprint': hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest() if inputs else None})
    model_input_violations = []
    for p in sorted((folder / 'harness').glob('turn_*/input.json')):
        packet = read(p, {})
        forbidden = 'wrist_right' if packet.get('purpose') == 'manipulation' else 'wrist_left'
        model_input_violations.extend(str(p.relative_to(folder)) for image in packet.get('images', []) if forbidden in Path(image).name)
    if not folder.exists():
        status = 'not_started'
    elif operator_stop:
        status = operator_stop.get('status','interrupted_for_diagnosis')
    elif process_interruption:
        status = 'interrupted_by_signal'
    elif failure:
        status = 'stopped_at_validation_budget' if any(e.get('error_type') == 'BudgetExceeded' for e in transport) else 'failed'
    elif exit_result:
        status = meta.get('episode_status', 'ended_without_metadata')
    else:
        status = 'running_or_interrupted_without_exit_record'
    counts = Counter(successful_tools)
    return {'status': status, 'failure': failure, 'process_exit': exit_result,'operator_stop':operator_stop,
            'process_interruption':process_interruption,
            'last_physical_state': {k: safety[-1].get(k) for k in ('step', 'phase', 'grasp_success')} if safety else None,
            'grasp_verified': meta.get('grasp_success'),
            'initial_grasp_verified': any(r.get('success') is True for r in attempts) if attempts else None,
            'accepted_held_views': held_views,
            'milestone_source': 'metadata' if meta else 'last_persisted_actions_not_complete_episode_metadata',
            'codex_boundaries': len(turns), 'successful_tools': dict(counts),
            'assets': assets, 'agent_reviews': summary.get('reviews', []),
            'build_inspect_review_executed': all(counts[n] for n in ('reconstruct', 'inspect_asset', 'record_review')),
            'edit_executed': bool(counts['edit_asset']),
            'agent_requested_finish': summary.get('agent_requested_finish'),
            'postcapture_continuation': continuation,
            'postcapture_cost': {'requests': len(continuation_costs),
                                 'reported_tokens': sum(r.get('reported_tokens') or 0 for r in continuation_costs)},
            'uninterrupted_task_completed': meta.get('episode_status') == 'completed' and bool(summary.get('agent_requested_finish')),
            'independent_full_asset_acceptance_assessed': False,
            'full_asset_accepted': None,
            'reconstruction_cameras': dict(Counter(r.get('camera') for r in records)),
            'cross_purpose_model_inputs': model_input_violations,
            'forbidden_reconstruction_records': sum(r.get('camera') not in ('top', 'wrist_right') for r in records),
            'cost': {'requests': len(costs), 'reported_tokens': sum(r.get('reported_tokens') or 0 for r in costs),
                     'unreported_requests': sum(r.get('reported_tokens') is None for r in costs),
                     'roles': dict(Counter(r.get('role') for r in costs))}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=ROOT / 'experiments/codex_harness/pilot_plan.json')
    p.add_argument('--directory',type=Path,help='Summarize all started jobs in a development directory without claiming a prespecified experiment matrix')
    a = p.parse_args()
    if a.directory:
        return summarize_directory(a.directory.resolve())
    plan = read(a.plan)
    root = a.plan.resolve().parent
    requests = read(ROOT / 'outputs/_control/api_budget.json', {}).get('requests', [])
    cases = [{**c, **case_report(root / c['run'], requests)} for c in plan['cases']]
    source = read(root / plan['source_manifest'], {})
    manifest = source.get('files_sha256', source.get('files', {}))
    source_differences = []
    for case in plan['cases']:
        source = read(root / case['run'] / 'source_manifest.json', {})
        current = source.get('files_sha256', source.get('files'))
        if current is not None and current != manifest:
            source_differences.append(case['run'])
    charged = [r for r in requests if r['scope_output'].startswith(str(root) + '/')]
    all_costs = {'requests': len(charged),
                 'reported_tokens': sum(r.get('reported_tokens') or 0 for r in charged),
                 'unreported_requests': sum(r.get('reported_tokens') is None for r in charged),
                 'scope': 'Includes historical transport/debug replays and failed live runs in this harness directory.'}
    baselines = [read(f) for f in sorted((root / 'baselines').glob('*/summary.json'))]
    local_repairs = read(root / 'local_repairs_v4/validation.json')
    report = {'generated_at_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'Prespecified development cases, one initial state each; not a formal generalization success rate.',
              'source_differences': source_differences, 'cases': cases,
              'harness_development_cost_including_failures': all_costs,
              'local_fixed_input_baselines': baselines,
              'post_pilot_local_repairs': local_repairs}
    (root / 'pilot_results.json').write_text(json.dumps(report, indent=2) + '\n')
    rows = ['# Codex harness 开发测评', '',
            '固定协议：gpt-6-sol/medium；顶部＋左腕抓取，顶部＋右腕重建；每对象一次抓取、两个持物视角。',
            '这是三个预先指定对象、各一个初态的开发验证，不是正式泛化成功率。完整资产独立验收尚未执行。', '',
            '| 对象 | 原任务状态 | 初始抓取通过 | 持物视角 | 建模→检查→评审 | API 请求 / 已报告 token（含续接） |',
            '| --- | --- | --- | --- | --- | --- |']
    for c in cases:
        cost = c['cost']
        rows.append(f"| {c['object']} | {c['status']} | {c['initial_grasp_verified']} | {c['accepted_held_views']} | {c['build_inspect_review_executed']} | {cost['requests']} / {cost['reported_tokens']:,} |")
    rows += ['', '三者初始抓取均通过，但没有一轮无中断完整任务通过。玩偶在请求补拍并取得新照片后触及验证预算，另行续接完成再建模与最终检查，嘴部大孔、背面缺失和粗糙轮廓仍存在。方块停在观察恢复；电钻一次建模后触及预算、未检查。',
             '相机用途审计：当前三轮未发现左腕照片进入重建记录或模型上下文。方块终态 `grasp_success=false` 是任务失败终态，不能抹去已记录的初始抓取成功。']
    rows += ['', '未开始、运行中和未知用量单列，不能按成功或失败补齐。细节、失败原因和用途审计见 [JSON](pilot_results.json)。', '',
             f"整个 harness 目录累计（含早期接线失败）：{all_costs['requests']} 次请求、{all_costs['reported_tokens']:,} 已报告 token；{all_costs['unreported_requests']} 次尚无用量。当前表仅为本轮固定版本。", '',
             '## 运行与证据', '',
             '- [框架和记忆](../../docs/CODEX_HARNESS_DESIGN.md)；每次运行的 `harness/turn_*/` 保存输入、提示、控制代码和工具反馈。',
             '- `harness_assets/version_*/` 保存每次建模/编辑、照片渲染对照和输入哈希；模型自评不能代替完整资产验收。',
             '- 开发接线失败、未知用量和账本保留；不将只提交了动作但未物理执行的回放计为抓取成功。', '',
             '## 历史 baseline', '',
             '[核查清单](baseline_inventory.json)：YCB 三对象固定视角 TSDF 已完成；旧采集对照 54/54 结束；另两组为 27/54、1/18。',
             '部分 COLMAP、DA3、Visual hull、VIGA 与 Procedura 开发对照已有结果，但新 Codex 协议下的同模型公平矩阵未完成。',
             '新框架初始网格就是共同 TSDF 后端；不得把同一网格当作相对 baseline 的提升。CaP 的历史 gpt-5.6-sol 结果不能隔离新 gpt-6-sol Codex 的架构收益。', '',
             '刷新本报告：`python scripts/summarize_codex_pilot.py`，不调用 API。', '']
    if baselines:
        rows += ['## 本地固定输入重建对照', '', '| 来源 | 后端 | 平均表面误差 mm | F@2 mm |', '| --- | --- | --- | --- |']
        for result in baselines:
            for method in result['methods']:
                metrics = method.get('metrics', {})
                mm = metrics.get('symmetric_distance_mm', {}).get('mean')
                fscore = metrics.get('fscore_at_2mm')
                rows.append(f"| {Path(result['source']).name} | {method['method']} | {mm:.3f} | {fscore:.3f} |" if mm is not None and fscore is not None else f"| {Path(result['source']).name} | {method['method']} | 不可用 | 不可用 |")
        rows += ['', '使用已结束任务的冻结 RGB-D，新增 API 为 0；失败采集也保留部分表面。Codex 资产可能在最后补拍前生成，应核对版本输入，不能无条件称为同输入排名。', '']
    for c in cases:
        if c['postcapture_continuation']:
            result=c['postcapture_continuation'];cost=c['postcapture_cost']
            rows += [f"{c['object']} 的拍摄后续接状态：**{result.get('status', 'running')}**；单独使用 {cost['requests']} 次请求 / {cost['reported_tokens']:,} token。原机器人任务的止损状态保留，不计为无中断成功。", '']
        if (root / c['run'] / 'review/teddy_codex_pipeline.mp4').exists():
            rows += [f"[玩偶直接 MP4]({c['run']}/review/teddy_codex_pipeline.mp4) · [正侧背面图片]({c['run']}/review/preview.jpg) · [机器人过程]({c['run']}/rollout.mp4)", '']
    if local_repairs:
        rows += ['## 测评后的局部修复（不是新物理成功）', '',
                 '观察恢复独立稳定计数、流式预算即时记账、评审目标刷新可行视角、结束评审直接交接已实现。90 项相关测试通过，新增 API 为 0；原始三对象源码快照和失败结果保留。',
                 '同一玩偶最终测量状态和网格下，通用目标找到 2 个初始桌面侧候选，明确指定该侧后找到 4 个。仅是几何规划回放，尚未执行这些转姿，不代表已经拍到背面。',
                 '[验证记录和未完成项](local_repairs_v4/validation.json) · [同状态视角对照](local_repairs_v4/view_targets/summary.json)', '']
    (root / 'README.md').write_text('\n'.join(rows))
    print(json.dumps({'cases': [{k: c[k] for k in ('object', 'status', 'grasp_verified', 'accepted_held_views', 'cost')} for c in cases]}, ensure_ascii=False))


def summarize_directory(root):
    requests=read(ROOT/'outputs/_control/api_budget.json',{}).get('requests',[])
    cases=[]
    for job in sorted((root/'jobs').iterdir()):
        run=job/'episode'
        if not run.is_dir():continue
        meta=read(run/'metadata.json',{});source=read(run/'source_manifest.json',{})
        row=case_report(run,requests)
        row.update(job=job.name,supervisor=read(job/'status.json',{}),task=meta.get('task'),
                   policy=source.get('policy'),model=source.get('model'),
                   source_sha256=source.get('files_sha256',source.get('files',{})))
        row['triangle_surface_metrics']=read(run/'triangle_surface_metrics.json')
        row['common_backend']=read(root/'common_backend'/job.name/'summary.json')
        if row['status']=='running_or_interrupted_without_exit_record':
            row['status']=row['supervisor'].get('state',row['status'])
        cases.append(row)
    components=[]
    for folder in sorted((root/'components').iterdir()) if (root/'components').exists() else []:
        report=read(folder/'parts_evaluation.json');partition=read(folder/'partition.json',read(folder/'component_partition/partition.json',{}))
        if report is None:continue
        visible=report.get('visible_exterior',{});edit=read(folder/'edit_audit_local.json',read(folder/'edit_audit.json',{}))
        components.append(dict(name=folder.name,reference_parts=report['reference_parts'],
            complete_matches=report['matched_parts'],visible_matches=visible.get('matched_visible_parts'),
            visible_reference_parts=visible.get('visible_reference_parts'),
            unresolved_faces=partition.get('unresolved_faces'),assigned_faces=partition.get('assigned_faces'),
            edit_isolation_objects=edit.get('predicted_objects'),edit_isolation_passed=edit.get('passed'),
            scope='Static acquired-image component diagnostic, not an autonomous robot episode'))
    prefix=str(root)+'/'
    charged=[r for r in requests if r['scope_output'].startswith(prefix)]
    cost=dict(requests=len(charged),reported_tokens=sum(r.get('reported_tokens') or 0 for r in charged),
              unknown_or_in_flight=sum(r.get('reported_tokens') is None for r in charged))
    report=dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),cases=cases,components=components,cost=cost,
        scope='All started development jobs including failures and operator stops. Source variants are explicit; no pooled formal success rate. Completed export is not full asset acceptance.')
    (root/'results.json').write_text(json.dumps(report,indent=2))
    rows=['# Harness 仿真缺口补齐记录','',f"更新时间：{report['generated_at_utc']}。GPT-6 Sol / medium；顶部＋左腕抓取，顶部＋右腕重建。",'',
          '以下是开发验证，包含全部已启动轮次；不同源码版本、仅抓取与完整任务分开，不汇总成正式成功率。', '',
          '| 运行 | 策略 | 状态 | 初始抓取通过 | 正式持物视角 | 已执行局部编辑 | API请求 / 已报告token |',
          '| --- | --- | --- | --- | --- | --- | --- |']
    for c in cases:
        rows.append(f"| [{c['job']}](jobs/{c['job']}/episode/) | {c['policy']} | {c['status']} | {c['initial_grasp_verified']} | {c['accepted_held_views']} | {c['edit_executed']} | {c['cost']['requests']} / {c['cost']['reported_tokens']:,} |")
    rows+=['','## 已完成的三类对象闭环','',
           '下列开发任务均实际执行建模、检查、补拍、重建、编辑和再次检查。Agent最终仍报告缺陷；这不是完整资产通过率。', '',
           '| 运行 | 点到三角面均值 mm | 对应 F@2 mm | 采样点 Chamfer mm | 对应 F@2 mm |',
           '| --- | --- | --- | --- | --- |']
    for c in cases:
        if not (c['uninterrupted_task_completed'] and c['edit_executed']):continue
        tri=c.get('triangle_surface_metrics') or {}
        common=c.get('common_backend') or {}
        point=next((m.get('metrics',{}) for m in common.get('methods',[]) if m['method']=='codex_final'),{})
        def fmt(value):return f'{value:.4f}' if value is not None else '未测'
        rows.append(f"| {c['job']} | {fmt(tri.get('symmetric_distance_mm',{}).get('mean'))} | {fmt(tri.get('fscore_at_2mm'))} | {fmt(point['chamfer_mean_m']*1000 if 'chamfer_mean_m' in point else None)} | {fmt(point.get('fscore_at_2mm'))} |")
    rows+=['','两种距离定义分别列出：均为每网格10,000个面积均匀样本、不平方、不做ICP/缩放；点到三角面使用完整对侧表面，采样点Chamfer使用对侧点云。不能混填同一指标。', '',
           '[玩偶38秒对比视频](review/teddy/teddy_robot_and_replay.mp4) · [局部比较图片](review/teddy/contact_sheet.jpg) · [机器人输入照片](jobs/teddy_codex_detail/episode/review/input_photos/manifest.json)', '',
           '视频最后一列是0 API的同图修复诊断，未重新执行机器人，不计作自主成功。新分辨率与旧轮不同，视频不是公平方法排名。']
    rows+=['','## 独立装配体分件诊断','',
           '图像和深度用于生成；CAD部件、数量及对应只在生成结束后进入独立评价。可见面与完整表面检查分别报告，未归属表面保留。', '',
           '| 候选 | 可见部件匹配 | 完整部件匹配 | 未归属三角面 | 编辑隔离检查 |',
           '| --- | --- | --- | --- | --- |']
    for c in components:
        rows.append(f"| [{c['name']}](components/{c['name']}/) | {c['visible_matches']}/{c['visible_reference_parts']} | {c['complete_matches']}/{c['reference_parts']} | {c['unresolved_faces']} | {c['edit_isolation_passed']}/{c['edit_isolation_objects']} |")
    rows+=['','[四部件比较视频](components/53438_transfer/review/components_comparison.mp4) · [比较图片](components/53438_transfer/review/components_comparison.jpg)', '',
           '编辑隔离通过只证明选中对象的尺寸、移动、删除和换材质没有影响其他对象；部件身份正确性需结合独立匹配。分件已接入Codex的group_components工具，并用已有图像完成本地集成验证；尚未据此证明一次完整自主机器人装配体任务通过。', '',
           '## 费用与限制','',f"本目录累计 {cost['requests']} 次请求、{cost['reported_tokens']:,} 已报告 token，{cost['unknown_or_in_flight']} 次用量未知或仍在返回。包含开发失败，不是账单金额。", '',
           '[共同后端对比及源码核查](common_backend/README.md) · [玩偶同输入外观指标](review/teddy/input_appearance.json)。采集失败后的部分网格不算完整任务通过。完整资产外观、复杂装配体正确分件、多初态、C2收益和记忆消融尚不能称为完成。', '',
           '刷新：`python scripts/summarize_codex_pilot.py --directory experiments/harness_completion_v1`，不调用 API。']
    (root/'README.md').write_text('\n'.join(rows)+'\n')
    print(json.dumps(dict(cases=len(cases),components=len(components),cost=cost)))


if __name__ == '__main__':
    main()
