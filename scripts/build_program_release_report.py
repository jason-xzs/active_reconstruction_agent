"""Independent v23 experiment report; never writes the user's manuscript."""
from _bootstrap import ROOT
import argparse,json
from pathlib import Path
import numpy as np
from build_depth_baseline_report import table,cell

V=ROOT/'experiments/uncalibrated_loop_v23'
NAMES={'ycb_035_power_drill':'Drill','ycb_051_large_clamp':'Clamp','fusion_53461_a5942665':'Assembly A',
       'ycb_025_mug':'Mug','ycb_024_bowl':'Bowl','ycb_006_mustard_bottle':'Bottle',
       'ycb_037_scissors':'Scissors','fusion_53438_cbae3473':'Assembly B',
       'fusion_53589_3ddda1f8':'Assembly C','fusion_53728_43e862fe':'Assembly D'}

def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def mean(rows,key):return float(np.mean([r[key] for r in rows])) if rows and all(r.get(key) is not None for r in rows) else None
def score(v,others,lower=True,digits=3):
    if v is None:return '/'
    present=[x for x in others if x is not None]
    label=f'{v:.{digits}f}';optimum=min(present) if lower else max(present)
    return r'\textbf{'+label+'}' if abs(v-optimum)<1e-8 else label

def collect(output):
    previous=read(output.parent/'method_audit_1120.json')
    released=read(V/'program10_compared/release_evaluation.json',{})
    visual=read(V/'visual13/status.json',{})
    judgments={(r['object'],s['method']):s['scores_1_10'] for r in visual.get('objects',[]) if r['state']=='completed' for s in r['results'] if s['method']=='viga'}
    current_visual=read(V/'visual_compared10/status.json',{})
    for entry in current_visual.get('objects',[]):
        if entry['state']=='completed':
            for result in entry['results']:judgments[(entry['object'],result['method'])]=result['scores_1_10']
    statuses={r['object']:r for r in read(V/'program10_compared/status.json',{}).get('objects',[])}
    rows=[]
    for item in read(V/'program10_compared/cohort.json')['objects']:
        identity=item['id'];review=next((r for r in released.get('objects',[]) if r['object']==identity),{})
        g=next((r for r in review.get('geometry',{}).get('rows',[]) if r['method']=='agent_selected_asset'),{})
        sem=review.get('semantic');state=statuses.get(identity,{})
        rows.append(dict(object=identity,state=state.get('state','pending'),surface_mm=g.get('surface_mm'),f2=g.get('f2'),
            parts=len(sem['supported_required_units']) if sem else None,
            edits=len(sem['correct_unit_with_four_individual_edit_probes']) if sem else None,
            required=sem.get('required_semantic_units') if sem else None,visual=judgments.get((identity,'codex')),
            feedback=state.get('depth_feedback_completed'),elapsed_s=state.get('modeling_elapsed_s')))
    aggregate=dict(method='Ours',surface_mm=mean(rows,'surface_mm'),f2=mean(rows,'f2'),
        parts=sum(r['parts'] for r in rows) if all(r['parts'] is not None for r in rows) else None,
        edits=sum(r['edits'] for r in rows) if all(r['edits'] is not None for r in rows) else None,
        required=sum(r['required'] for r in rows) if all(r['required'] is not None for r in rows) else None,
        visual={k:float(np.mean([r['visual'][k] for r in rows])) if all(r['visual'] for r in rows) else None
                for k in ('geometry','semantic','aesthetics')})
    old=[dict(r,method='原测量路线' if r['method']=='Ours' else r['method']) for r in previous['main_methods']]
    native=read(V/'viga_upstream10/release_evaluation.json',{}).get('objects',[])
    new_visual=read(V/'viga_visual7/status.json',{})
    for entry in new_visual.get('objects',[]):
        if entry['state']=='completed':
            for result in entry['results']:judgments[(entry['object'],result['method'])]=result['scores_1_10']
    surface_review=read(V/'viga_complete_surfaces/results.json',{})
    if surface_review.get('state')!='completed':
        raise ValueError('Native curve/text group re-evaluation is not complete; do not publish stale part scores')
    for entry in surface_review['objects']:
        for result in entry['visual_results']:
            judgments[(entry['object'],result['method'])]=result['scores_1_10']
    for row in native:row['visual']=judgments.get((row['object'],'viga'))
    complete=len(native)==10 and all(r.get('surface_mm') is not None for r in native)
    all_parts=len(native)==10 and all(r.get('semantic') for r in native)
    native_mean=dict(method='VIGA',surface_mm=mean(native,'surface_mm') if complete else None,f2=mean(native,'f2') if complete else None,
        parts=sum(len(r['semantic']['supported_required_units']) for r in native) if all_parts else None,
        edits=sum(len(r['semantic']['correct_unit_with_four_individual_edit_probes']) for r in native) if all_parts else None,
        required=sum(r['semantic']['required_semantic_units'] for r in native) if all_parts else None,
        visual={k:float(np.mean([r['visual'][k] for r in native])) if len(native)==10 and all(r['visual'] for r in native) else None
                for k in ('geometry','semantic','aesthetics')})
    local_viga=next(r for r in old if r['method']=='VIGA')
    earlier=[]
    for entry in read(V/'program10_fixed/release_evaluation.json',{}).get('objects',[]):
        geometry=next(r for r in entry['geometry']['rows'] if r['method']=='agent_selected_asset');sem=entry['semantic']
        earlier.append(dict(object=entry['object'],surface_mm=geometry['surface_mm'],f2=geometry['f2'],
            parts=len(sem['supported_required_units']),edits=len(sem['correct_unit_with_four_individual_edit_probes']),required=sem['required_semantic_units']))
    return dict(rows=rows,main=[aggregate,next(r for r in old if r['method']=='原测量路线'),native_mean,next(r for r in old if r['method']=='Procedura')],
        previous_program_rows=earlier,
        local_viga=local_viga,native=native,native_mean=native_mean,visual_state=visual.get('state'),
        native_surface_review=surface_review,
        fit_diagnostic=read(V/'fit_diagnostic/results.json',{}),
        comparison_regression=read(V/'comparison_regression2/release_evaluation.json',{}),
        depth_feedback_objects=sum(r['feedback'] is True for r in rows),
        discarded_interface_release_objects=6,formal_completed=0,formal_total=50,manuscript_modified=False,
        source_release=str(V/'program10_compared'),comparison_scope='Development, unequal measurement access; not a formal equal-budget result')

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();data=collect(args.output)
    prefix=r'''\documentclass[12pt,a4paper,landscape]{article}
\usepackage[margin=18mm]{geometry}
\usepackage{fontspec,xeCJK,booktabs,array,hyperref}
\setmainfont{Times New Roman}\setsansfont{Times New Roman}\setmonofont{Times New Roman}
\setCJKmainfont{SimSun}\setCJKsansfont{SimSun}\setCJKmonofont{SimSun}
\pagestyle{empty}\setlength{\parindent}{0pt}\setlength{\parskip}{7pt}
\renewcommand{\arraystretch}{1.1}\setlength{\tabcolsep}{8pt}
\newcommand{\pagetitle}[1]{{\fontsize{17}{21}\selectfont\bfseries #1}\par}
\begin{document}
'''
    pages=[];s=r'\pagetitle{表 1　十个开发对象：重建质量与可见部件}'+'\n'
    s+='每个对象使用同一批 12 张静态 RGB-D 观测。Ours 是本轮从空 Blender 场景编写程序的完整十对象结果；没有继承 TSDF 网格。几何及视觉分数为十对象等权平均，部件分母为同批照片的可见结构总数。\n'
    rows=[];methods=data['main']
    for r in methods:
        counts=[]
        for key in ('parts','edits'):
            if r[key] is None:counts.append('/');continue
            label=str(r[key])+'/'+str(r['required']);best=max(x[key] for x in methods if x[key] is not None)
            counts.append(r'\textbf{'+label+'}' if r[key]==best else label)
        rows.append([r['method'],score(r['surface_mm'],[x['surface_mm'] for x in methods]),score(r['f2'],[x['f2'] for x in methods],False),
            *[score(r['visual'][k],[x['visual'][k] for x in methods],False,1) for k in ('geometry','semantic','aesthetics')],*counts])
    s+=table(['方法','距离 / mm ↓','F@2mm ↑','J-Geo ↑','J-Sem ↑','J-Aes ↑','正确部件 ↑','独立编辑 ↑'],rows)
    s+='距离：双向平均表面误差。F@2mm：2 mm 内准确率与覆盖率的调和平均。J-Geo、J-Sem、J-Aes 使用 P3D-Bench 的 Geometric Shape Similarity、Semantic Similarity、Aesthetics \\& Detail 标准，1--10 分；使用灰色表面渲染，不衡量颜色。新评审沿用原 baseline 的相机位置、图像和提示标准。\n\n'
    s+='Ours：Codex 看照片、调用深度测量、编写 Blender 部件程序，再检查与修正。原测量路线：深度融合生成表面后检查、分组或修改。VIGA：保留原始提示、工具和生成／验证流程，接入本任务输入与账号模型。Procedura：官方 OpenSCAD 流程接入多图与当前账号模型。各方法均使用 gpt-6-sol、medium。\n\n'
    s+='输入信息仍不完全等同：两个 Ours 流程可访问稠密深度，VIGA／Procedura 使用去背景 RGB，以及从深度观测估计的尺度／位姿。各方法实际运行成本也不同，因此本表是开发诊断，不能用来宣称同等输入、同等预算的最终优势。部件评分由独立上下文模型复核，再执行改尺寸、平移、删除、改材质；尚无独立人工标注。\n'
    pages.append(s)
    s=r'\pagetitle{表 2　Ours 两个完整版本：逐对象比较}'+'\n'
    rows=[]
    earlier={r['object']:r for r in data['previous_program_rows']}
    for r in data['rows']:
        old=earlier[r['object']];distances=[old['surface_mm'],r['surface_mm']];fs=[old['f2'],r['f2']];counts=[]
        for item in [old,r]:
            if item['parts'] is None:counts.append('/');continue
            label=str(item['parts'])+'/'+str(item['required']);best=max(x['parts'] for x in [old,r] if x['parts'] is not None)
            counts.append(r'\textbf{'+label+'}' if item['parts']==best else label)
        rows.append([NAMES[r['object']],*[score(v,distances) for v in distances],*[score(v,fs,False) for v in fs],*counts,
            str(r['edits'])+'/'+str(r['required']) if r['edits'] is not None else '/'])
    s+=table(['对象','前版 / mm ↓','新版 / mm ↓','前版 F@2mm ↑','新版 F@2mm ↑','前版部件 ↑','新版部件 ↑','新版编辑 ↑'],rows)
    s+='两批均为相同十对象、相同 12 张原始照片、相同模型与六版本上限，完整输出后统一评分。前版返回源照片与深度差图；新版进一步给出修改前后对同一深度的误差，以及配准失败的照片编号。粗体只比较同一对象的同类指标；两批随机生成不同，这不是严格单因素收益结论。\n\n'
    s+=f"新版 {data['depth_feedback_objects']}/10 个对象实际获得深度对照图。测量误差不是资产正确率，仍受位姿、遮挡与掩码影响。两例完整接通验证使用的预测随后原样纳入新版十对象，另补八例，没有重复挑选最好输出。\n\n"
    s+='前版九组尺寸检查平均距离从 8.262 降至 3.972 mm，七次接受的建议均改善、两次拒绝保持原样；但 Agent 有时改小建议幅度，最终误差较大。因此新版补上候选的数值复查，仍由 Agent 决策。配准不足时明确列出未通过检查的照片，提示补充重叠视角；原错误、撤回与费用全部保留。\n'
    pages.append(s)
    s=r'\pagetitle{表 3　VIGA：原始工具流程与本地版本}'+'\n'
    rows=[];comparisons=[dict(data['local_viga'],label='VIGA（本地）'),dict(data['native_mean'],label='VIGA（原始）')]
    for c in comparisons:
        counts=[]
        for key in ('parts','edits'):
            if c[key] is None:counts.append('/');continue
            label=str(c[key])+'/45';best=max(x[key] for x in comparisons if x[key] is not None)
            counts.append(r'\textbf{'+label+'}' if c[key]==best else label)
        rows.append([c['label'],'10',score(c['surface_mm'],[x['surface_mm'] for x in comparisons]),
            score(c['f2'],[x['f2'] for x in comparisons],False),*counts])
    s+=table(['方法','对象数','距离 / mm ↓','F@2mm ↑','正确部件 ↑','独立编辑 ↑'],rows)
    s+='VIGA（原始）：保留固定提交的生成／验证循环、记忆更新、提示、工具函数和 BlenderBench 渲染器。当前账号模型、12 张传感器照片、估计尺度／位姿、相机初始化、工具调用传输和执行权限是本地适配，均保留记录。不是原论文数据集与模型的完整复现。\n\n'
    s+='两版均使用相同账号模型。本地版本改过提示、工具、渲染和检查反馈；本表恢复多项原始设计，因此不是单因素消融，不能将差异只归因于某一个提示。原始版先完成三例，再按同一规则扩至同一批十对象；已有三例不重跑，所有输出与失败保留。\n\n'
    s+='已修复隔离运行目录的依赖路径、工具代码引号传输及混合多边形读取问题。失败请求与原输出保留；引号修复沿原有决策继续，没有重新抽取更好的预测。估计尺度／位姿来自此前的观测处理，预处理成本不为零；两版尚未统一实际计算预算。\n\n'
    s+='检查 40 个 Blender 场景后，发现原始 VIGA 四例的曲线／文字未进入部件检查。现从冻结场景完整编译表面并重审，原场景与程序不变。逐顶点、逐面核对确认整体评测网格原本已包含这些表面，整体几何误差不变；修正影响的是部件导出及其检查。\n'
    pages.append(s)
    s=r'\pagetitle{表 4　论文证据与尚待完成的实验}'+'\n'
    s+=table(['证据','已完成','仍缺','下一步'],[
        ['固定观测质量','程序、原始 VIGA、Procedura 各十对象','同等观测信息与预算对照','补齐控制实验后冻结正式方法'],
        ['正式评测规模','99 对象库；50 对象照片已备','正式建模 0/50','用冻结方法一次完整评价'],
        ['机器人闭环','已有开发演示','同版 20 对象 × 3 初态','接入程序路线，记录观察至资产全过程'],
        ['可见部件','同照片独立评审与实际编辑检查','20 结构对象与独立人工复核','复核缺件、串组及编辑影响范围'],
        ['机制消融','旧九组尺寸拟合；本轮完整流程','最终方法的固定十对象控制实验','分别关闭深度反馈与检查修复']],'llll')
    s+='四张表是当前进展报告的四组证据，不代表已经有四张可直接投稿的最终实验表。COLMAP 已做十次尝试，仅一例有网格；BundleSDF 三条 72 帧序列已完成，照片预算不同；AURORA／AIR-Embodied 尚无本项目完整适配结果。\n\n'
    s+='当前机器人入口仍使用原测量路线，尚未接入本轮程序路线。新版 Assembly D 的误差为 13.753 mm：源照片已通过相对配准，但程序模型与照片的朝向仍可能配反，最近表面距离不足以区分网罩与后盖。下一步需加入轮廓和可见深度检查，再验证薄杆、孔洞及缺失部件。该失败保留在十对象平均值内。\n\n'
    s+='方法确定后再做消融：同一观测、同一预算，分别关闭深度反馈、关闭检查修复，检验它们对几何、部件和成本的影响。深度尺寸拟合前后比较不等于这一完整实验。C1 需要证明观察被有效利用，C2 需要证明可见结构正确且能独立修改；不要求恢复不可见制造拆分。\n\n'
    s+='本报告更新独立 LaTeX／PDF；原论文正文、方法和图表结构未改。所有接口失败、模型请求、撤回及评测原始结果保留，正式对象未用于方法调参。\n'
    pages.append(s)
    args.output.write_text(prefix+'\n\\newpage\n'.join(pages)+'\n\\end{document}\n')
    args.output.with_suffix('.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
