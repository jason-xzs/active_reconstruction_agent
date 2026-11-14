"""Render measured current results; do not embed historical claims in code."""


def render_index(outputs,report):
    labels={'scene.blend':'Blender','mesh.glb':'GLB','closed_loop.mp4':'机器人视频','asset_comparison.mp4':'资产对照','geometry_comparison.png':'灰模','metadata.json':'状态','part_metrics.json':'部件检查'}
    lines=['# 当前结果','',f"更新：{report['updated_at']}。来源：[维护清单](../configs/result_catalog.json)。",'',
        '每行保留自己的输入条件；额外静态近照候选不能代替原机器人任务分数。', '',
        '| 结果 | 状态 | 表面均值 mm ↓ / F@2 ↑ / LPIPS ↓ | 资产与证据 |',
        '| --- | --- | --- | --- |']
    for row in report['main']:
        values=[f"{row['surface_mean_mm']:.4f}" if row['surface_mean_mm'] is not None else '—',
                f"{row['surface_f2']:.2%}" if row['surface_f2'] is not None else '—',
                f"{row['lpips']:.5f}" if row['lpips'] is not None else '—']
        links=' · '.join(f'[{label}]({row["files"][name]})' for name,label in labels.items() if name in row['files'])
        lines.append(f'| {row["label"]} | {row["episode_status"]} | {" / ".join(values)} | {links} |')
    lines+=['','## 适用范围','']
    lines += [f'- **{row["label"]}**：{row["scope"]}' for row in report['main']]
    cost=report['cumulative_API_usage']
    lines+=['',f"共享账本累计 {cost['attempts']} 次请求、{cost['reported_tokens']:,} 已报告 token，另有 {cost['unknown_responses']} 次用量未知响应；不是本轮费用。",'',
        '[外观近照与同协议视频](../experiments/appearance/README.md) · [基线](../experiments/baselines/README.md) · [Procedura 试验](../experiments/procedura/README.md) · [C2](../experiments/c2/README.md)', '',
        '历史完整运行在 [archive](../archive/README.md)。当前目录保存便于审看的资产副本；从 curated_manifest.json 指向的完整历史恢复实验。', '',
        '旧路径查询：`python scripts/artifacts.py locate outputs/旧运行名`（在项目根目录执行）。', '',
        '[项目说明](../README.md) · [架构](../docs/architecture.md) · [机器可读结果](results.json)','']
    return '\n'.join(lines)
