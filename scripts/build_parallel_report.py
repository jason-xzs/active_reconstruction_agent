"""Separate report of the parallel development work; does not touch the manuscript."""
import argparse,datetime,json
from pathlib import Path
from zoneinfo import ZoneInfo
from build_release_report import table,best


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
    data=json.loads((root/'pose_replay10/status.json').read_text());paired=json.loads((root/'pose_paired_summary.json').read_text())
    names={'ycb_035_power_drill':'Drill','ycb_051_large_clamp':'Clamp','fusion_53461_a5942665':'Assembly A','ycb_025_mug':'Mug','ycb_024_bowl':'Bowl','ycb_006_mustard_bottle':'Bottle','ycb_037_scissors':'Scissors','fusion_53438_cbae3473':'Assembly B','fusion_53589_3ddda1f8':'Assembly C','fusion_53728_43e862fe':'Assembly D'}
    labels={'retained_measurement':'Sequential','joint_geometry':'Joint','joint_geometry_color':'Joint + Color'}
    text=r'''\documentclass[12pt,a4paper,landscape]{article}
\usepackage[margin=18mm]{geometry}
\usepackage{fontspec,xeCJK,booktabs,array}
\setmainfont{Times New Roman}
\setCJKmainfont{SimSun}
\setlength{\parindent}{0pt}
\setlength{\parskip}{7pt}
\renewcommand{\arraystretch}{1.12}
\setlength{\tabcolsep}{10pt}
\begin{document}
{\fontsize{18}{23}\selectfont 配准对照与同步进展}\par
'''
    stamp=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M')
    text+=f'更新于 {stamp}（北京时间）。本页使用 10 个开发对象，固定照片、深度、掩码和初始位姿，只改变后续配准。没有重新调用模型，也没有给重建程序真实相机位姿或参考网格。\n'
    variants=list(labels);summary=data['summary'];rows=[]
    for variant in variants:
        m=summary[variant];rows.append([labels[variant],*[best(m[k],[summary[v][k] for v in variants],k=='mean_surface_mm') for k in ['mean_surface_mm','mean_f2','mean_f5']]])
    text+=table(['方法','表面距离 / mm ↓','F@2mm ↑','F@5mm ↑'],rows,'lrrr')
    text+='Sequential：保留原先逐次对齐和融合的结果。Joint：用多个视角之间的几何对应共同调整位姿。Joint + Color：在后两轮精细对齐中额外加入颜色。表面距离为双向采样点到对方三角面的距离均值；评测仅允许旋转和平移，不改变模型尺寸。\n'
    lookup={(r['object'],r['variant']):r for r in data['rows']};rows=[]
    for identity,label in names.items():
        old=lookup[identity,'retained_measurement'];new=lookup[identity,'joint_geometry']
        rows.append([label,best(old['surface_mm'],[old['surface_mm'],new['surface_mm']]),best(new['surface_mm'],[old['surface_mm'],new['surface_mm']]),best(old['f2'],[old['f2'],new['f2']],False),best(new['f2'],[old['f2'],new['f2']],False)])
    text+=table(['对象','原距离 / mm ↓','Joint 距离 / mm ↓','原 F@2mm ↑','Joint F@2mm ↑'],rows,'lrrrr')
    text+='Joint 在 8/10 个对象上降低表面距离，在 9/10 上提高 F@2mm。按对象配对重采样 20,000 次，平均距离变化的 95\\% 区间为 [−2.121, −0.207] mm；F@2mm 为 [0.038, 0.238]。F@5mm 的变化区间仍跨 0。碗的 F@2mm 有退步，已保留原候选。完整 Agent 的新版本结果仍需整轮复测。\n'
    text+=r'\newpage {\fontsize{18}{23}\selectfont 已完成的同步工作与仍缺的验证}\par'+'\n'
    checks=json.loads((root/'joint_default_check3/status.json').read_text())
    duplicate=json.loads((root/'source_geometry_audit/status.json').read_text());families=json.loads((root/'frozen_geometry_families.json').read_text())
    review=Path('/share/personal/xiangzishang/demo_1118/active_reconstruction/independent_review_1120/manifest.json');human=json.loads(review.read_text())
    rows=[['配准改进','10 对象、30 份固定输入结果；新入口在电钻、杯子和碗上完成真实工具执行。'],
        ['中断处理','记录并清理属于本任务的独立 CLI；终止记录优先于过期的运行状态。'],
        ['断点续跑','复用照片、掩码、原会话和剩余轮数；VIGA 保留已完成轮次，Procedura 支持账号续做着色。'],
        ['资产相似性',f"99 资产、4,851 对候选关系；详细检查 {duplicate['candidate_pairs']} 对，标记 7 对球类近似形状。"],
        ['独立复核',f"{human['objects']} 个对象、{human['outputs']} 份匿名输出、{human['required_output_judgments']} 个判断项；人工表格留空。"],
        ['连续 RGB-D','3 对象各 72 帧，共 216 帧；图像分割跟踪和实测桌面删除版本均已保存。']]
    text+=table(['工作','完成内容'],rows,'lp{200mm}')
    text+='50 个正式对象名单保持原样。按此次几何筛查形成 46 个形状组，预先保留按组等权的补充统计规则，避免多种球类重复放大一种简单形状。没有使用正式重建结果进行筛选。该筛查没有标记开发与测试之间的近似对，但仍需要人工核对，不能证明绝无近似资产。\n'
    text+='新配准已接入默认工作流程 v21。每次新估计位姿都会保存原候选和 Joint 候选，并要求在相同源照片上比较；仅修改掩码时仍复用已估计位姿。11 项运行流程测试、11 项 baseline 相关测试和 12 项部件表达式检查通过。三对象工具入口验证没有调用 Codex，因此还不能计为三次完整 Agent 成功。\n\n'
    text+='主要未解决项：可靠的命名部件构建、改进版的完整机器人复测、剩余 baseline 和有效评分、人工独立复核、冻结版本的正式 50 对象对照。原始部件计划试验中，剪刀和电钻都退回了测量网格；组合件虽有 2/5 个正确可编辑结构，表面距离却为 12.236 mm，且任务超时，不能算成功。\n\n'
    text+='BundleSDF 的旧编译依赖位于 /tmp，当前已不存在。持久目录的恢复工作保留了原包版本和 SHA256；网络下载失败单独记账。连续输入已准备，原生重建尚未完成。72 帧诊断与原有 12 帧实验分别记录，后续需按相同图数或清楚标注不同输入条件比较。\n'
    text+='论文原稿的 69 个文件哈希保持不变。本文件为独立实验记录。\n'+r'\end{document}'
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(text)
    a.output.with_suffix('.json').write_text(json.dumps(dict(timestamp=stamp,pose_summary=summary,paired=paired,default_checks=checks,review=human,manuscript_changed=False),indent=2))


if __name__=='__main__':main()
