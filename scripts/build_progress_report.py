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
    current_rows=list(csv.DictReader(current.open())) if current.exists() else []
    if current_rows:
        sources[str(current)]=hashlib.sha256(current.read_bytes()).hexdigest()
        (OUT/'T1_current_VIGA.csv').write_bytes(current.read_bytes())
    excluded_method='DA3 + overlap refinement'
    displayed_t1=[r for r in t1+current_rows if r['method']!=excluded_method]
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
              ROOT/'experiments/uncalibrated_loop_v13/report_tsdf_revision/initial_mesh_audit.json'):
        sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT/'sources.json').write_text(json.dumps(dict(files_sha256=sources,records=dict(zip(files,map(len,datasets))),
        source_version='v12 plus completed v13 VIGA' if current_rows else 'v12',
        T1_displayed_records=len(displayed_t1),T1_omitted_method=excluded_method,
        T1_omitted_records=sum(r['method']==excluded_method for r in t1+current_rows),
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
2026 年 11 月 18 日。独立汇报文件；原论文稿未改动。正文和表格均为 12 磅，英文 Times New Roman，中文宋体。

粗体标出同一对象、同一比较范围内的最佳已测值；按显示精度并列的数值均加粗。表 2、表 4 比较每行箭头两侧。未完成或没有记录的项目用“/”，已测得的零分仍写 0。流程未完成但已有可评测模型时，保留实际测得的数值，并在表下说明。

目前有四张实验汇总表。表 1 按本次要求不再单列重叠表面校正后的 TSDF 对照；表 2--4 的原始数据分别有 8、16、10 条记录。原始实验数据均保留，不把删除展示行等同于删除实验。原论文有五个表位，其中已填数值的是重建结果表；本文件单独汇总现有证据。

表 1：同一批照片下的重建质量。表 2：从第一次观察到最终保留模型的变化。表 3：有意义的部件是否分对、能否单独编辑。表 4：具体修改是否有帮助。

对照实验尚未全部完成。TSDF 和两个模型版本的 VIGA 均有三个对象的结果；Procedura 有三个可评测导出，但流程未完整完成；BundleSDF 三例已完成；COLMAP 三例均未生成重建。完整的同模型对照和编辑比较，以及 AURORA、AIR-Embodied 的完整适配结果仍未齐备。

现有结果支持“补充观察后，保留模型的覆盖和几何指标可以改善”。固定照片下，历史 Ours 的几何结果与配准融合基本持平；部件正确数也没有普遍超过已有方法。尚不足以支持“当前系统在多个对象上稳定完成全部任务”或“我们的部件编辑普遍优于已有方法”。
''']
    if current_rows:
        pages.append('当前表 1 展示 6 类方法，其中 VIGA 有 GPT-5.6-sol、GPT-6-sol 两个版本。每个对象 7 组结果，三个对象共 21 条展示记录；包含 COLMAP 的三个失败，不是 21 次成功或独立重复。未重做的视觉和部件评价不沿用旧分数。')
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
        pages.append(r'''距离：表面的双向平均距离。F@2mm：误差在 2 mm 内的准确率与覆盖率的调和平均。覆盖：参考表面中距重建不超过 2 mm 的比例。尺寸：三个方向包围盒长度误差的绝对值均值。只作旋转、平移对齐，不缩放；参考模型只用于事后评测。

TSDF：使用 DA3 估计的初始相机位姿融合深度，不做额外重叠表面校正。Ours：先校正位姿、融合深度，再由 Codex 检查和编辑。电钻、组合件的这批记录没有执行几何编辑，输出基本保留初始网格；夹具执行两次编辑。因此本表可比较整体流程与基础融合，不能单独证明 Codex 编辑的增益。

VIGA：编写 Blender 代码并检查渲染。Procedura：生成 OpenSCAD 部件并细化、着色。BundleSDF：原程序处理相同稀疏 RGB-D。COLMAP：估计相机位姿和稀疏结构，本组三例均初始化失败。Procedura 完整流程未完成，表中保留其已导出模型的实测成绩。

视觉评分采用 \href{https://github.com/SpatiaOS/P3D-Bench/blob/983866fcbba8a275c0b8731418ef4579e6858aff/p3dbench/metrics/judge.py}{P3D-Bench 的评分标准}，原始范围均为 1--10 分：J-Geo（Geometric Shape Similarity，几何形状相似度）比较轮廓、比例和特征位置；J-Sem（Semantic Similarity，语义相似度）比较物体类别及功能，不是部件正确率；J-Aes（Aesthetics \& Detail，美学与细节）评价模型自身的细节、表面和合理性，不要求具体几何与参考完全相同。J-Sem 低于 4 时，J-Aes 最高为 3。

本地评价由 GPT-6-sol 对同视角的预测／参考灰色渲染作一次盲评；评分模型和相机设置与原基准不同，不能称为原论文结果。灰色渲染不评价颜色还原。BundleSDF 和 GPT-6-sol 生成的 VIGA 尚未完成这三项评分。

两组 VIGA 不是仅换模型：GPT-5.6-sol 使用 API、4 轮建模；GPT-6-sol 使用账号 CLI、3 轮，并增加了初始空场景说明。上游版本、生成／检查系统提示词和首轮函数定义相同，推理强度均为 medium。分数差异不能只归因于模型。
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
    mark_best(rows,{5:'max',6:'max'},group_column=0)
    pages.append(table(['对象','方法','语言模型','分组方式','体素 / mm','正确部件数','四种编辑均通过'],rows))
    pages.append(r'''原来的“条件”混在一起写了分组方式、融合精度和运行状态，现拆开列出。SAM 掩码：模型给提示点，由 SAM 划区域；直接绘制轮廓：直接执行 Codex 给出的区域边界；补标已有视角：补充原照片中漏标的部件区域；排除相邻部件：明确扣除不属于目标部件的区域。体素 0.5 mm 比 1 mm 融合得更细；代码生成的部件不使用此参数。

先只看输入照片列出部件，再检查模型是否覆盖该部件、边界及跨视角身份是否一致。一个单元允许包含多个网格。随后实际执行缩放、平移、删除、换色，并检查无关部件保持不变。“通过”要求对象选对且四项操作都成功，不是只要导出多个分组就算成功。

粗体为同一对象各行的最高已测值，并列均加粗。0/4 表示已经检查、没有部件通过，不能写成尚未评测的“/”。Procedura 评价使用完整流程未完成时保留的网格。每个候选只有一次模型复核，尚无独立人工复核；编辑由统一 Blender 程序执行，并非原生代理编辑能力比较。VIGA 此表只含 GPT-5.6-sol 生成的资产。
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

2. 部件没有分完整。电钻当前 4/7，夹具 0/4，组合件最佳候选 3/5。已定位旧提示限制使用视角、漏标已有表面；补标后电钻增加两个通过单元。夹具仍有两根臂的表面混在一起、接触垫和转轴不完整。下一步要检查深度有效性和跨照片对应，修复实测曲面及部件归属；继续在相同照片上反复改名称不能补出缺失表面。

3. 对照条件还未统一。历史 VIGA、Procedura 使用旧生成模型，当前分组用新模型；原生编辑代理也尚未在相同指令下比较。旧基线入口依赖已经无额度的 API。此次已增加 VIGA 的账号工具决策接入，并用冻结照片完成三个对象的实际建模和几何评测；详细结果见下一页。Procedura 的账号接入和完整着色流程仍需补齐。

4. 评价证据还需补全。现有部件复核来自单次模型判断；不同方法缺少齐全的外观分数、重复实验及独立标注。补齐人工或另一独立标注者核对、多个初始条件和结果波动，并记录失败和用量。不能只报告有利数值，也不能把灰色渲染的美观分数当作颜色质量。

论文所缺的不是再造一个复杂公式，而是用同一版系统、同一套可解释评价，把主动重建和有意义的局部编辑这两个已确定目标验证完整。真机实验另行安排。
''')
    update=ROOT/'experiments/uncalibrated_loop_v13/report_update.tex'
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
