"""Current independent report; original manuscript is never an output target."""
from _bootstrap import ROOT
import argparse,json
from pathlib import Path
import numpy as np


def cell(value,values,lower=True):
    label=f'{value:.3f}'
    optimum=min(values) if lower else max(values)
    return r'\textbf{'+label+'}' if abs(value-optimum)<1e-8 else label


def table(headers,rows,columns=None):
    return ('\\begin{center}\n\\begin{tabular}{'+(columns or 'l'+'c'*(len(headers)-1))+'}\n\\toprule\n'+
        ' & '.join(headers)+r' \\'+ '\n\\midrule\n'+ '\n'.join(' & '.join(map(str,r))+r' \\' for r in rows)+
        '\n\\bottomrule\n\\end{tabular}\n\\end{center}\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=ROOT/'experiments/uncalibrated_loop_v22'
    prior=json.loads((a.output.parent/'method_audit_1120.json').read_text())
    results=json.loads((root/'depth_fit_results.json').read_text());audit=json.loads((root/'baseline_audit.json').read_text())
    means=[]
    for method in ('program','viga','procedura'):
        group=[r for r in results if r['method']==method]
        means.append(dict(method=method,**{label:{metric:float(np.mean([r[label][metric] for r in group]))
            for metric in ('distance_mm','f2')} for label in ('before','after')}))
    labels=dict(program='Ours',viga='VIGA',procedura='Procedura')
    names=dict(ycb_025_mug='Mug',ycb_051_large_clamp='Clamp',ycb_037_scissors='Scissors')
    pre=r'''\documentclass[12pt,a4paper,landscape]{article}
\usepackage[margin=18mm]{geometry}
\usepackage{fontspec,xeCJK,booktabs,array,hyperref}
\setmainfont{Times New Roman}\setsansfont{Times New Roman}\setmonofont{Times New Roman}
\setCJKmainfont{SimSun}\setCJKsansfont{SimSun}\setCJKmonofont{SimSun}
\pagestyle{empty}\setlength{\parindent}{0pt}\setlength{\parskip}{7pt}
\renewcommand{\arraystretch}{1.12}\setlength{\tabcolsep}{8pt}
\newcommand{\pagetitle}[1]{{\fontsize{17}{21}\selectfont\bfseries #1}\par}
\begin{document}
'''
    pages=[];s=r'\pagetitle{表 1　十个开发对象：现有完整对照}'+'\n'
    s+='每个对象使用同一批 12 张静态仿真照片。几何及视觉分数是十对象等权平均；45 是这十个对象的可见部件总数。以下 Ours 是旧测量路线，新程序路线没有混入。\n'
    rows=[];methods=prior['main_methods']
    for r in methods:
        rows.append([r['method'],cell(r['surface_mm'],[x['surface_mm'] for x in methods]),
            cell(r['f2'],[x['f2'] for x in methods],False),
            *[cell(r['visual'][k],[x['visual'][k] for x in methods],False) for k in ('geometry','semantic','aesthetics')],
            *[(r'\textbf{'+str(r[k])+'/45}') if r[k]==max(x[k] for x in methods) else str(r[k])+'/45' for k in ('parts','edits')]])
    s+=table(['方法','距离 / mm ↓','F@2mm ↑','J-Geo ↑','J-Sem ↑','J-Aes ↑','正确部件 ↑','独立编辑 ↑'],rows)
    s+='距离：双向平均表面误差。F@2mm：2 mm 内表面准确率与覆盖率的调和平均。J-Geo、J-Sem、J-Aes 分别使用 P3D-Bench 的 Geometric Shape Similarity、Semantic Similarity、Aesthetics \\& Detail 标准，1--10 分；当前灰色渲染评分不测颜色还原。部件语义与实际编辑另行检查。\n\n'
    s+='Ours：深度融合生成初始表面，Codex 调用 Blender 构建或修改部件。VIGA：本地改过提示、工具和检查逻辑的 Blender 编码流程。Procedura：官方 OpenSCAD 流程接入多图、估计尺度及当前账号模型。三者不是同等输入信息：Ours 使用稠密深度，后两者使用 RGB 和估计位姿／尺度。\n\n'
    s+='VIGA、Procedura 各 10/10 已生成并评价；COLMAP 十次尝试只有一例生成网格。BundleSDF 三条 72 帧序列已完成，不能与 12 图结果混成同一预算表。AURORA／AIR-Embodied 仍无本项目完整结果。所有数字是开发结果，正式 50 对象建模仍为 0/50。\n'
    pages.append(s)
    s=r'\pagetitle{表 2　深度约束程序尺寸：三个对象、九组配对}'+'\n'
    s+='对三个方法的冻结模型应用相同深度尺寸拟合。几何仍来自原 Blender／OpenSCAD 程序。只优化三个整体尺寸，不新增部件或改孔洞；先冻结全部输出，再读取真值评价。\n'
    rows=[]
    for identity in names:
        group=[r for r in results if r['object']==identity]
        for r in group:
            rows.append([names[identity],labels[r['method']],
                cell(r['before']['distance_mm'],[x['before']['distance_mm'] for x in group]),
                cell(r['after']['distance_mm'],[x['after']['distance_mm'] for x in group]),
                cell(r['before']['f2'],[x['before']['f2'] for x in group],False),
                cell(r['after']['f2'],[x['after']['f2'] for x in group],False)])
    for r in means:
        rows.append(['三对象平均',labels[r['method']],
            *[cell(r[k]['distance_mm'],[x[k]['distance_mm'] for x in means]) for k in ('before','after')],
            *[cell(r[k]['f2'],[x[k]['f2'] for x in means],False) for k in ('before','after')]])
    s+=table(['对象','方法','拟合前 / mm ↓','拟合后 / mm ↓','拟合前 F@2mm ↑','拟合后 F@2mm ↑'],rows)
    s+='此表 Ours 是从空场景构建的程序路线。共享测量来自原照片的分割和估计位姿；不是新增整轮机器人实验。九组新增拟合没有模型请求，历史测量成本仍须计入。Mug 的 Ours 没有通过源深度检查，保留原输出。VIGA Clamp 与 Procedura Mug 的距离退化也保留；拟合输入深度更好不等于完整形状更好。粗体按对象或均值组标出列最佳值。\n'
    pages.append(s)
    s=r'\pagetitle{表 3　Baseline 改动审计与可支持的结论}'+'\n'
    s+=table(['方法','保留内容','本地变化','目前可以怎样报告'],[
        ['VIGA','生成／检查循环和记忆更新','提示、工具、渲染、检查反馈','本任务适配结果'],
        ['Procedura','规划、OpenSCAD、细化、着色','多图、尺寸说明、账号接入','本任务适配结果'],
        ['BundleSDF','连续序列原生重建','环境兼容、纹理索引修复','披露补丁的 72 帧结果'],
        ['COLMAP','特征匹配与重建','未知外参输入接入','全部尝试及失败率']],columns='llll')
    s+='VIGA 不只是换模型：当前提示和检查逻辑已改变算法行为，不能写成“官方实现仅换语言模型”。Procedura 额外加入传感器多视图，默认不要求制造装配接口；它也不是原论文原任务。已审计 20 份已完成输出的模型、版本、输入与保存提示。新启动器会额外记录改动清单和源码哈希；未保存过的历史源码哈希不能补写成当时证据。\n\n'
    s+='顶会常见做法是优先使用官方代码，统一目标任务、数据和评价，并公开必要适配。SPAR3D（CVPR 2025）明确使用官方 baseline 并统一评价；VIGA 报告同一基础模型和 best-of-N 设置；NeurIPS Checklist 要求披露重现实验及 baseline 所需的命令、环境和超参数。\n\n'
    s+='定稿前还需：保留官方策略的 VIGA 对照；同等观测信息的比较；统一报告实际模型调用、失败重试、测量及渲染成本。轮数分别为 10、4、6 不等于计算预算相同。当前结果可用于开发诊断，尚不能据此作官方方法优劣或等预算结论。\n\n'
    s+=r'资料：\href{https://openaccess.thecvf.com/content/CVPR2025/html/Huang_SPAR3D_Stable_Point-Aware_Reconstruction_of_3D_Objects_from_Single_Images_CVPR_2025_paper.html}{SPAR3D}；\href{https://arxiv.org/html/2601.11109v1}{VIGA}；\href{https://nips.cc/public/guides/PaperChecklist}{NeurIPS Checklist}。'+'\n'
    pages.append(s)
    s=r'\pagetitle{表 4　距离论文还缺哪些证据}'+'\n'
    s+=table(['证据','当前完成情况','主要问题','下一步'],[
        ['重建质量','10 开发对象；程序 3 对象','局部轮廓、孔洞仍不准','逐件深度与轮廓拟合，冻结方法'],
        ['正式规模','99 对象库；50 对象照片已备','正式建模 0/50','冻结公平协议后完整评价'],
        ['机器人流程','已有开发演示','同版多对象／多初态未完成','20 对象 × 3 初态'],
        ['可见部件','已有开发评分与编辑检查','20 结构对象、独立人工复核缺','统一可见部件定义并复核'],
        ['机制消融','本轮九组尺寸拟合对照','尚非最终流程单变量消融','固定十开发对象验证最终机制']],columns='llll')
    s+='本轮解决的是测量与网格生成的强制绑定：新增测量模式保存深度和估计相机位置，不创建 TSDF；Agent 可据此调整自己构建的部件。真实 Mug 任务完成：Agent 自选三张照片并分割，使用通过配准检查的两张调用新工具；因尺寸建议改善不足而保留尺寸，随后修正局部程序。最终距离 2.508 mm、F@2mm 0.627、耗时 355 秒。这是单例工具接通验证，不能归因成深度收益，也不替换表 2 的冻结配对。现有机器人默认路线尚未因此自动切换。\n\n'
    s+='深度能约束可见表面的位置和尺寸，但整体缩放不能补出夹具内侧加强筋，也不能把错误的把手截面变正确。下一步需要把深度残差定位到具体部件，并让程序修改对应形状参数；配准错误和遮挡必须先检查。不能把反复改提示词代替这些检查。\n\n'
    s+='相关工作支持“结构由程序生成、数值工具提供几何约束”的分工。CADForge（预印本）将部件观察转为数学约束和 CadQuery 参数；Procedura 使用部件程序、几何检查及修正。CADFit（预印本）从输入网格拟合 CAD 操作，属于几何优化，不能冒称它直接解决了未知外参 RGB-D 的 Agent 重建。\n\n'
    s+=r'资料：\href{https://arxiv.org/html/2610.04262v1}{CADForge}；\href{https://spatiaos.github.io/projects/procedura/}{Procedura}；\href{https://arxiv.org/html/2605.01171v1}{CADFit}。'+'\n'
    pages.append(s)
    a.output.write_text(pre+'\n\\newpage\n'.join(pages)+'\n\\end{document}\n')
    a.output.with_suffix('.json').write_text(json.dumps(dict(main=prior['main_methods'],depth_results=results,depth_means=means,
        integration_probe=json.loads((root/'program_depth_mug_evaluation/summary.json').read_text()),
        baseline_audit=audit,formal_completed=0,formal_planned=50,manuscript_modified=False),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
