"""Standalone readable LaTeX report from frozen experiment CSVs; no manuscript edits."""
from _bootstrap import ROOT
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

OUT=Path('/share/personal/xiangzishang/demo_1118/active_reconstruction/report')
DATA=ROOT/'experiments/uncalibrated_loop_v12/table_drafts'


class Tex(str):
    """Already escaped table cell containing deliberate LaTeX formatting."""


def esc(s):
    if isinstance(s,Tex):return s
    return str(s).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')


def bold(value):
    return Tex(r'\textbf{'+esc(value)+'}')


def mark_best(rows,directions,group_column=None):
    # Compare displayed precision so equal printed values are marked as ties.
    groups={row[group_column] if group_column is not None else None for row in rows}
    for group in groups:
        selected=[row for row in rows if group_column is None or row[group_column]==group]
        for column,direction in directions.items():
            numeric=[(row,Fraction(str(row[column]))) for row in selected if row[column]!='/']
            if not numeric:continue
            best=(min if direction=='min' else max)(value for _,value in numeric)
            for row,value in numeric:
                if value==best:row[column]=bold(row[column])
    return rows


def best_pair(left,right,direction):
    pair=mark_best([[left],[right]],{0:direction})
    return Tex(esc(pair[0][0])+' → '+esc(pair[1][0]))


def load(name):
    return list(csv.DictReader((DATA/name).open()))


def table(headers,rows,fmt=None):
    fmt=fmt or ('l'+'c'*(len(headers)-1))
    return '\n'.join([r'\begin{center}',r'\begin{tabular}{'+fmt+'}',r'\toprule',
        ' & '.join(headers)+r' \\',r'\midrule',
        *[' & '.join(esc(v) for v in row)+r' \\' for row in rows],r'\bottomrule',r'\end{tabular}',r'\end{center}'])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    files=['T1_fixed_input_quality.csv','T2_initial_to_final.csv','T3_visible_units_and_edits.csv','T4_component_region_ablation.csv']
    datasets=[load(f) for f in files];t1,t2,t3,t4=datasets
    sources={str(DATA/f):hashlib.sha256((DATA/f).read_bytes()).hexdigest() for f in files}
    current=ROOT/'experiments/uncalibrated_loop_v13/viga_current.csv'
    latest=ROOT/'experiments/uncalibrated_loop_v15/current_account_rows.csv'
    if (ROOT/'experiments/uncalibrated_loop_v16/current_account_rows.csv').exists():latest=ROOT/'experiments/uncalibrated_loop_v16/current_account_rows.csv'
    if latest.exists():current=latest
    current_rows=list(csv.DictReader(current.open())) if current.exists() else []
    if current_rows:
        sources[str(current)]=hashlib.sha256(current.read_bytes()).hexdigest()
        (OUT/'T1_current_account.csv').write_bytes(current.read_bytes())
    excluded_method='DA3 + overlap refinement'
    displayed_t1=[r for r in t1+current_rows if r['method']!=excluded_method]
    native_visual=ROOT/'experiments/uncalibrated_loop_v16/bundlesdf_visual_scores/results.json'
    if native_visual.exists():
        sources[str(native_visual)]=hashlib.sha256(native_visual.read_bytes()).hexdigest()
        for score in json.loads(native_visual.read_text()):
            row=next(r for r in displayed_t1 if r['object']==score['object'] and r['method']=='BundleSDF')
            for key in ('geometry','semantic','aesthetics'):row['visual_'+key+'_1_10']=str(score['scores_1_10'][key])
            row['visual_protocol']='v16, same frozen P3D rubric and camera rig, one GPT-6-sol blind review'
    method_order={'DA3 + TSDF':0,'VIGA':1,'Procedura':2,'Ours':3,'BundleSDF':4,'COLMAP':5}
    displayed_t1.sort(key=lambda r:method_order[r['method']])
    # Display selection only: preserve every original measurement and failure.
    fields=list(dict.fromkeys(k for r in displayed_t1 for k in r))
    with (OUT/'T1_displayed.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(displayed_t1)
    for p in (ROOT/'experiments/uncalibrated_loop_v7/sources/p3d_p3dbench_metrics_judge.py',
              ROOT/'experiments/uncalibrated_loop_v7/frozen_visual_judge/protocol.json',
              ROOT/'experiments/uncalibrated_loop_v13/report_revision/viga_difference_audit.json',
              ROOT/'experiments/uncalibrated_loop_v13/report_tsdf_revision/initial_mesh_audit.json',
              ROOT/'experiments/uncalibrated_loop_v15/raw_clamp_parts_review/summary.json'):
        sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    repair_review=ROOT/'experiments/uncalibrated_loop_v16/drill_part_turntable/review/summary.json'
    if repair_review.exists():sources[str(repair_review)]=hashlib.sha256(repair_review.read_bytes()).hexdigest()
    (OUT/'sources.json').write_text(json.dumps(dict(files_sha256=sources,records=dict(zip(files,map(len,datasets))),
        source_version=str(current.relative_to(ROOT)) if current_rows else 'v12',
        T1_displayed_records=len(displayed_t1),T1_omitted_method=excluded_method,
        T1_omitted_records=sum(r['method']==excluded_method for r in t1+current_rows),
        T3_displayed_records=len(t3)+int((ROOT/'experiments/uncalibrated_loop_v15/raw_clamp_parts_review/summary.json').exists())+int(repair_review.exists()),
        manuscript_modified=False),ensure_ascii=False,indent=2))
    for f in files:(OUT/f).write_bytes((DATA/f).read_bytes())
    pages=[r'''\documentclass[12pt,a4paper,landscape]{article}
\usepackage[margin=18mm]{geometry}
\usepackage{fontspec,xeCJK,booktabs,array}
\usepackage[hidelinks]{hyperref}
\setmainfont{Times New Roman}
\setsansfont{Times New Roman}
\setmonofont{Times New Roman}
\setCJKmainfont{SimSun}
\setCJKsansfont{SimSun}
\setCJKmonofont{SimSun}
\setlength{\parindent}{0pt}
\setlength{\parskip}{7pt}
\renewcommand{\arraystretch}{1.22}
\setlength{\tabcolsep}{7pt}
\newcommand{\pagetitle}[1]{{\fontsize{18}{23}\selectfont #1}\par\vspace{6pt}}
\begin{document}
\pagetitle{主动重建与部件编辑：实验进展}
2026 年 11 月 19 日。独立汇报文件；原论文稿未改动。正文和表格均为 12 磅，英文 Times New Roman，中文宋体。

粗体标出同一对象、同一比较范围内的最佳已测值；按显示精度并列的数值均加粗。表 2、表 4 比较每行箭头两侧。未完成或没有记录的项目用“/”，已测得的零分仍写 0。流程未完成但已有可评测模型时，保留实际测得的数值，并在表下说明。

目前有四张实验汇总表。表 1 不再单列重叠表面校正后的 TSDF 对照；表 2--4 的原始数据分别有 8、16、10 条记录。原始实验数据均保留。原论文实验部分有五个表位，其中已填数值的是重建结果表；本文件单独汇总现有证据。

表 1：同一批照片下的重建质量。表 2：从第一次观察到最终保留模型的变化。表 3：有意义的部件是否分对、能否单独编辑。表 4：具体修改是否有帮助。

对照实验尚未全部完成。TSDF、VIGA、Procedura、BundleSDF 有三对象的可评测导出，Procedura 的未通过检查状态仍保留；COLMAP 三例均未生成重建。当前原始观测入口也已尝试三个对象，但部件构建未全部成功。完整多对象机器人任务、同模型部件对照与独立复核仍缺。AURORA 和 AIR-Embodied 尚无完整复现，公开代码不完整；不把局部模块列为完整方法结果。

现有结果支持“补充观察后，保留模型的覆盖和几何指标可以改善”。固定照片下，历史 Ours 的几何结果与配准融合基本持平；部件正确数也没有普遍超过已有方法。尚不足以支持“当前系统在多个对象上稳定完成全部任务”或“我们的部件编辑普遍优于已有方法”。
''']
    if current_rows:
        pages.append('当前表 1 展示 6 类方法，编码方法按语言模型分列。共 '+str(len(displayed_t1))+' 条记录，包含 COLMAP 的三个失败，不是成功次数或独立重复数量。各次生成的状态和输入范围在下文说明；未重做的部件评价不沿用旧分数。')
    names={'drill':'电钻','clamp':'夹具','assembly11':'组合件','mug':'杯子','cube':'方块'}
    method_names={'DA3 + TSDF':'TSDF'}
    for obj in ('drill','clamp','assembly11'):
        pages.append(r'\newpage\pagetitle{表 1　固定照片下的重建质量：'+names[obj]+'}')
        rows=[]
        for r in displayed_t1:
            if r['object']!=obj:continue
            num=lambda k,scale=1: f'{float(r[k])*scale:.3f}' if r[k] else '/'
            size=r['size_error_xyz_mm']
            size=f'{sum(abs(float(x)) for x in json.loads(size))/3:.3f}' if size else '/'
            label=method_names.get(r['method'],r['method'])
            language=r['model'].replace('gpt-','GPT-') if r['method'] in ('VIGA','Procedura','Ours') else '无'
            rows.append([label,language,num('surface_mm'),num('f2'),
                f'{float(r["coverage_2mm"])*100:.1f}' if r['coverage_2mm'] else '/',size,
                r['visual_geometry_1_10'] or '/',r['visual_semantic_1_10'] or '/',r['visual_aesthetics_1_10'] or '/'])
        mark_best(rows,{2:'min',3:'max',4:'max',5:'min',6:'max',7:'max',8:'max'})
        pages.append(table(['方法','语言模型','距离 / mm ↓','F@2mm ↑','覆盖 / \% ↑','尺寸 / mm ↓','J-Geo ↑','J-Sem ↑','J-Aes ↑'],rows))
        pages.append('本对象使用 '+str(12 if obj=='assembly11' else 6)+' 张固定存档照片。粗体为本对象的最佳已测值；“无”表示方法不调用语言模型，“/”表示该项尚无结果。')
        pages.append(r'''距离是双向平均表面误差；F@2mm 是 2 mm 内准确率与覆盖率的调和平均；覆盖是参考表面中距重建不超过 2 mm 的比例；尺寸是三个包围盒边长误差的绝对值均值。只作旋转、平移对齐，不缩放，真值只用于事后评测。

TSDF：DA3 初始位姿加深度融合，不加额外配准。Ours / GPT-5.6-sol：历史入口预先收到已配准的网格；电钻、组合件未改几何。Ours / GPT-6-sol：从原始 RGB-D 开始，Codex 执行分割、测量重建及 Blender 部件建模。新电钻、组合件的部件候选较差，最终保留未分件网格；夹具仅 2/4 部件获得模型复核支持。

VIGA：Blender 代码及渲染检查。Procedura：OpenSCAD 部件、细化和着色。两者使用 RGB 照片及观测估计的尺度／位姿摘要；其他重建方法使用 RGB-D。BundleSDF 使用相同稀疏照片，尚非连续视频协议；COLMAP 三例初始化失败。各次停止原因保留，有导出不等于通过检查。

视觉列采用 \href{https://github.com/SpatiaOS/P3D-Bench/blob/983866fcbba8a275c0b8731418ef4579e6858aff/p3dbench/metrics/judge.py}{P3D-Bench 评分标准}，范围 1--10：J-Geo（Geometric Shape Similarity）检查形状、比例和位置；J-Sem（Semantic Similarity）检查类别及功能，不是部件正确率；J-Aes（Aesthetics \& Detail）检查细节和表面质量。GPT-6-sol 在固定相机下作一次灰色渲染盲评，因此不测颜色还原，也不是原论文分数。

以上是开发结果，不是统一最终协议。VIGA 的 GPT-5.6-sol 版本用 API、4 轮，GPT-6-sol 版本用账号、3 轮并增加空场景说明；Ours 两版本入口也不同。不能把分数差仅归因于模型。照片来自静态虚拟相机，未在本轮重跑机器人采集。
''')
    pages.append(r'\newpage\pagetitle{表 2　增加观察前后的模型质量}')
    rows=[]
    for obj in ('drill','clamp','mug','cube'):
        pair=[r for r in t2 if r['object']==obj];a,b=pair
        token='/' if int(b['calls_without_usage']) else f'{int(b["recorded_uncached_input_tokens"])/1000:.1f}'
        rows.append([names[obj],a['photos']+' → '+b['photos'],best_pair(f'{float(a["surface_mm"]):.3f}',f'{float(b["surface_mm"]):.3f}','min'),
            best_pair(f'{float(a["coverage_2mm"])*100:.1f}',f'{float(b["coverage_2mm"])*100:.1f}','max'),
            best_pair(f'{float(a["f2"]):.3f}',f'{float(b["f2"]):.3f}','max'),b['cli_decisions'],token,
            {'failed':'/','interrupted':'/','completed':'流程完成'}[b['episode_state']]])
    pages.append(table(['对象','保存照片数','距离 / mm ↓','覆盖 / \% ↑','F@2mm ↑','决策次数','输入千 token','任务状态'],rows))
    pages.append(r'''粗体比较同一对象的初始／最终值，不跨对象排名。任务状态“/”表示流程未完成：电钻、杯子失败，夹具中断；这些任务保留模型的指标已计算，因此数值不删掉。方块的用量“/”表示旧日志未记录。

方法说明：每个对象均比较第一次保存的 RGB-D 观察与该任务最终保留的模型。初始模型是事后用第一张原始照片、深度和原掩码重建的；最终模型来自实际任务。各任务使用的代码版本不同，因此这是发展过程记录，还不是同一最终版本的多对象重复实验。

“输入千 token”仅统计未缓存的模型输入，属于整次任务，不能把前后两阶段重复相加；方块旧日志未保存完整用量。“决策次数”是 Codex CLI 决策数，不是照片数。一次决策可以检查结果、修正掩码或选择动作。

照片保存不等于成功融合。例如杯子保存顶部 6 张、右腕 5 张，最终融合的是顶部 5 张、右腕 0 张；右腕的遮挡、裁切及与已有视角缺少公共表面仍影响配准。不能把这个例子说成双相机都已正确利用。

这张表检查整个流程是否增加了有效信息，不要求主动选择优于同数量的均匀拍摄。若要宣称“更聪明地选视角”，才需另做同预算比较。当前还需用同一最终代码版本补齐多对象任务，保存覆盖、几何、外观及成本，并保留失败。
''')
    pages.append(r'\newpage\pagetitle{表 3　可见部件与局部编辑}')
    variants={'v9 reuse of v4 SAM proposal':('SAM 掩码','1'),
        'v11 explicit regions, 1mm':('直接绘制轮廓','1'),
        'v11 same regions, 0.5mm candidate':('直接绘制轮廓','0.5'),
        'v11 explicit named exclusions, 0.5mm candidate':('轮廓＋排除相邻部件','0.5'),
        'frozen local integration':('原有代码部件','不适用'),
        'v12 ours_regions':('直接绘制轮廓','1'),'v12 ours_sam':('SAM 掩码','1'),
        'v12 viga':('原有代码部件','不适用'),'v12 procedura':('原有代码部件','不适用'),
        'v12 ours_coverage_repair':('轮廓＋补标已有视角','1')}
    rows=[]
    for obj in ('assembly11','drill','clamp'):
        for r in t3:
            if r['object']==obj:rows.append([names[obj],r['method'],r['generator_model'].replace('gpt-','GPT-'),*variants[r['variant']],
                f'{r["supported_units"]}/{r["required_units"]}',f'{r["correct_units_with_four_edits"]}/{r["required_units"]}'])
    current_parts=ROOT/'experiments/uncalibrated_loop_v15/raw_clamp_parts_review/summary.json'
    if current_parts.exists():
        result=json.loads(current_parts.read_text());n=result['required_semantic_units']
        rows.append(['夹具','Ours','GPT-6-sol','Blender 部件程序','1',
            f'{len(result["supported_required_units"])}/{n}',
            f'{len(result["correct_unit_with_four_individual_edit_probes"])}/{n}'])
    repair_parts=ROOT/'experiments/uncalibrated_loop_v16/drill_part_turntable/review/summary.json'
    if repair_parts.exists():
        result=json.loads(repair_parts.read_text());n=result['required_semantic_units']
        rows.append(['电钻','Ours','GPT-6-sol','照片区域修复','1',
            f'{len(result["supported_required_units"])}/{n}',
            f'{len(result["correct_unit_with_four_individual_edit_probes"])}/{n}'])
    mark_best(rows,{5:'max',6:'max'},group_column=0)
    pages.append(table(['对象','方法','语言模型','分组方式','体素 / mm','正确部件数','四种编辑均通过'],rows))
    pages.append(r'''分组方式：SAM 根据提示点划区域；轮廓直接执行 Codex 绘制的边界；补标补充原照片中的漏标区域；排除扣掉相邻部件。体素表示融合网格的采样尺度。先冻结照片中的可见部件清单，再用独立转台检查实际分组。四种编辑为缩放、平移、删除、换色；要求选对部件并保持其他区域不变。

粗体为同一对象的最佳已测值。0/4 是已测零分，“/”才表示未测。共 18 条开发记录，最后两行是原始输入夹具和电钻后续修复；电钻修复从已测网格继续，不是新的完整原始输入试验，且未超过历史 4/7。每个候选在统一转台下作一次模型复核，尚无人工作独立复核。编辑由统一 Blender 程序执行；当前模型 VIGA、Procedura 的部件与原生编辑比较仍缺。
''')
    pages.append(r'\newpage\pagetitle{表 4　具体修改的对照}')
    pairs=[('assembly11','region_execution','SAM','explicit_regions','SAM → 轮廓'),
        ('drill','region_execution','SAM','explicit_regions','SAM → 轮廓'),
        ('clamp','region_execution','SAM','explicit_regions','SAM → 轮廓'),
        ('assembly11','fusion_resolution','1mm','0.5mm','体素 1 → 0.5 mm'),
        ('assembly11','named_ownership_exclusions','off','on','不排除 → 排除相邻部件')]
    rows=[]
    for obj,factor,left,right,label in pairs:
        a=next(r for r in t4 if r['object']==obj and r['factor']==factor and r['condition']==left)
        b=next(r for r in t4 if r['object']==obj and r['factor']==factor and r['condition']==right)
        fmt=lambda k:best_pair(f'{a[k]}/{a["required_units"]}',f'{b[k]}/{b["required_units"]}','max')
        rows.append([names[obj],label,fmt('supported_units'),fmt('correct_units_with_four_edits')])
    pages.append(table(['对象','唯一改动','分对的部件数','四种编辑均通过'],rows))
    pages.append(r'''粗体标出每行两种设置中较好的值，持平时两侧均加粗。SAM → 轮廓：保留同一份部件提议、照片和网格，只换二维区域的执行方式。体素 1 → 0.5 mm：用同一组已估计位姿融合，减小网格采样尺度。排除相邻部件：增加明确的“这一块不属于该部件”标注。

现有结论：轮廓执行在组合件上有改善，在电钻、夹具上没有改善；更细融合只在当前组合件例子上增加了一个通过单元；额外排除标注反而减少了一个通过单元，因此没有把它提升为默认改进。

电钻补标已有视角后由 2/7 变为 4/7，列在表 3。那次同时改了提示与诊断反馈，不属于只改变一个因素的消融，所以没有混进本表。

这些条件共 10 条原始记录，配成 5 组比较；重复引用同一个候选不增加独立样本数。还缺多个对象上的分辨率对照、掩码修正开关，以及相同编辑要求下部件编辑与整体编辑的对照。只补与当前两个研究目标有关的实验，不补已取消的公式收益或记忆准确率收益实验。
''')
    pages.append(r'''\newpage\pagetitle{剩余问题、原因与处理}
1. 整个机器人任务还不够稳定。电钻、杯子有未完成记录，夹具中断；杯子的右腕照片未能进入最终融合。原因包括遮挡、目标被裁切、视角间缺少可配准的共同表面。已修正照片保存、版本检查和取景反馈；接下来需要在最新版本中完成“看反馈、调整取景、再拍、再融合”的整轮多对象验证。

2. 部件没有稳定建好。表 3 的 4/7、0/4、3/5 是历史候选，不是当前原始观测入口的成绩。新入口夹具为 2/4；电钻按空间聚类取部件名，发生串组；组合件生成的部件位置错误，两者都撤回。程序已区分“结束调用”和“交付部件”，并补充从原图定位边界、再检查三维对应的工作规则。规则修改不能代替后续实际验证，缺失表面也不能靠命名补齐。

3. 对照范围还需要扩大。当前账号 VIGA、Procedura 已按三对象执行，保留各自失败和停止原因；它们是本地多图输入集成，不是各论文完整原始协议。BundleSDF 还需要连续 RGB-D 序列比较，COLMAP 的三次稀疏图输入初始化失败也需在适合的采集条件下复查。各方法对同一编辑指令的完整对照仍缺。

4. 评价证据还需补全。现有部件复核来自单次模型判断；不同方法缺少齐全的外观分数、重复实验及独立标注。补齐人工或另一独立标注者核对、多个初始条件和结果波动，并记录失败和用量。不能只报告有利数值，也不能把灰色渲染的美观分数当作颜色质量。

论文所缺的不是再造一个复杂公式，而是用同一版系统、同一套可解释评价，把主动重建和有意义的局部编辑这两个已确定目标验证完整。真机实验另行安排。
''')
    update=ROOT/'experiments/uncalibrated_loop_v13/report_update.tex'
    if (ROOT/'experiments/uncalibrated_loop_v15/report_update.tex').exists():update=ROOT/'experiments/uncalibrated_loop_v15/report_update.tex'
    if (ROOT/'experiments/uncalibrated_loop_v16/report_update.tex').exists():update=ROOT/'experiments/uncalibrated_loop_v16/report_update.tex'
    if update.exists():pages.append(update.read_text().replace('新旧 VIGA 分开列出','VIGA 按语言模型分开列出')
        .replace('新 VIGA','GPT-6-sol 生成的 VIGA'))
    pages.append(r'\end{document}')
    document='\n'.join(pages)
    (OUT/'progress.tex').write_text(document)
    # A table-only PDF can be reviewed without the rest of the progress report.
    preamble=document.split(r'\begin{document}',1)[0]
    start=document.index(r'\newpage\pagetitle{表 1')
    end=document.index(r'\newpage\pagetitle{表 2')
    (OUT/'reconstruction_table.tex').write_text(preamble+r'\begin{document}'+'\n'
        +document[start:end].removeprefix(r'\newpage')+'\n'+r'\end{document}')
    print(OUT/'progress.tex')


if __name__=='__main__':main()
