"""Readable standalone development report; never modify manuscript sources."""
from _bootstrap import ROOT
import argparse
import json
from pathlib import Path


def esc(value):
    return str(value).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
    data=json.loads((root/'development10/summary.json').read_text())
    inventory=json.loads((root/'asset_library/inventory.json').read_text())
    test=json.loads((root/'heldout50.json').read_text())
    names={'ycb_035_power_drill':'Drill','ycb_051_large_clamp':'Clamp','fusion_53461_a5942665':'Assembly A',
        'ycb_025_mug':'Mug','ycb_024_bowl':'Bowl','ycb_006_mustard_bottle':'Mustard bottle',
        'ycb_037_scissors':'Scissors','fusion_53438_cbae3473':'Assembly B',
        'fusion_53589_3ddda1f8':'Assembly C','fusion_53728_43e862fe':'Assembly D'}
    methods=[x for x in ('ours','viga','colmap') if x in data['methods']]
    labels={'ours':'Ours','viga':'VIGA','colmap':'COLMAP'}
    def formatted(value,best=None,digits=3):
        if value is None:return '/'
        text=f'{value:.{digits}f}'
        return r'\textbf{'+text+'}' if best is not None and round(value,digits)==round(best,digits) else text
    preamble=r'''\documentclass[12pt,a4paper,landscape]{article}
\usepackage[margin=18mm]{geometry}
\usepackage{fontspec,xeCJK,booktabs,array}
\setmainfont{Times New Roman}
\setsansfont{Times New Roman}
\setmonofont{Times New Roman}
\setCJKmainfont{SimSun}
\setCJKsansfont{SimSun}
\setCJKmonofont{SimSun}
\setlength{\parindent}{0pt}
\setlength{\parskip}{7pt}
\renewcommand{\arraystretch}{1.18}
\setlength{\tabcolsep}{8pt}
\newcommand{\pagetitle}[1]{{\fontsize{18}{23}\selectfont #1}\par\vspace{5pt}}
\begin{document}
\pagetitle{十对象开发评测：同一批照片下的结果}
每个对象使用 12 张 1024 像素的 RGB-D 照片。没有向建模流程提供相机外参、目标网格或真实部件数。以下是开发集结果，50 个测试对象尚未用于方法调试。
'''
    lines=[preamble,r'\begin{center}\begin{tabular}{lrrrrrr}',r'\toprule',
        r'方法 & 有网格 / 总数 & 距离 / mm ↓ & F@2mm ↑ & F@5mm ↑ & 尺寸误差 / mm ↓ & 部件构建导出 \\',r'\midrule']
    meanfields=['surface_mm_available_only','f2_all_objects','f5_all_objects','dimension_mae_mm_available_only']
    def comparable_mean(method,field):
        record=data['methods'][method]
        if field.endswith('_available_only') and record['evaluated_objects']!=record['total_objects']:
            return None
        return record[field]['mean'] if record[field] else None
    best={}
    for field in meanfields:
        values=[comparable_mean(m,field) for m in methods if comparable_mean(m,field) is not None]
        best[field]=(max(values) if field.startswith('f') else min(values)) if values else None
    for method in methods:
        d=data['methods'][method];cells=[labels[method],f"{d['evaluated_objects']}/{d['total_objects']}"]
        for field in meanfields:cells.append(formatted(comparable_mean(method,field),best[field]))
        cells.append(str(d['named_part_files_exported'])+'/10' if method=='ours' else '/')
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\bottomrule\end{tabular}\end{center}',
        '距离是双向表面距离的均值；F@2mm、F@5mm 同时考虑错误表面和缺失表面；尺寸误差是三个方向包围盒尺寸误差的均值。评测只允许平移、旋转对齐，不调整模型大小。',
        '未生成网格时，F 分数按 0 计入全部 10 个对象的均值；距离和尺寸的整批均值记为“/”，有网格对象的数值见下一页。表中的“有网格”不是完整任务成功数，“部件构建导出”也不是分件正确数。',
        'Ours 的尺寸均值仍差于 VIGA：装配体 B、D 留有远处背景碎面，单例包围盒误差约为 290 和 427 mm。已确认这些三角面实际存在；不能把它们当作无效顶点删除出统计，也不能据 F 分数较高宣称全面胜出。',
        r'\begin{center}\begin{tabular}{lrrr}',r'\toprule',r'配对比较 & F@2mm 平均差 & 95\% 区间 & 改善 / 退步 / 持平 \\',r'\midrule']
    for baseline in [x for x in methods if x!='ours']:
        d=data['paired']['ours_minus_'+baseline];m=d['f2'];lo,hi=m['bootstrap_95_percent_interval']
        lines.append(f"Ours − {labels[baseline]} & {m['mean']:.3f} & [{lo:.3f}, {hi:.3f}] & {d['positive_objects']} / {d['negative_objects']} / {d['ties']} "+r'\\')
    lines += [r'\bottomrule\end{tabular}\end{center}',
        '区间按对象重采样计算。开发集被用于查错和改进，这些区间不能当作最终泛化结论。',
        r'\newpage\pagetitle{逐对象结果}',r'\begin{center}\begin{tabular}{lrrrrrr}',r'\toprule',
        r'对象 & Ours 距离 & Ours F@2mm & VIGA 距离 & VIGA F@2mm & COLMAP 距离 & COLMAP F@2mm \\',r'\midrule']
    for obj,label in names.items():
        subset={r['method']:r for r in data['rows'] if r['object']==obj}
        values=[subset[m]['surface_mm'] for m in methods if subset[m]['geometry_evaluated']]
        distance_best=min(values) if values else None
        values=[subset[m]['f2'] for m in methods if subset[m]['geometry_evaluated']]
        f_best=max(values) if values else None
        cells=[label]
        for method in ('ours','viga','colmap'):
            row=subset.get(method)
            if not row or not row['geometry_evaluated']:cells+=['/','/']
            else:cells += [formatted(row['surface_mm'],distance_best),formatted(row['f2'],f_best)]
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\bottomrule\end{tabular}\end{center}',
        '距离单位为 mm；粗体表示同一对象已测数值中的最好结果，并列值同时加粗。“/”表示没有可评测网格。',
        'Ours：Codex 从原始 RGB-D 照片开始，调用分割、深度测量、表面融合和 Blender 构建工具。失败候选可以撤回，最终保留的实际模型参与评测。',
        'VIGA：与 Ours 同用当前账号的 gpt-6-sol，最多三轮生成与检查；共用从上述照片估计的掩码、位姿和尺寸。它未直接获得稠密深度，是本地固定照片对照；不能据此声称超过其官方最多十轮设置。',
        'COLMAP：使用相同照片和掩码，自行估计相机位姿，再做立体匹配和表面重建。传感器深度只用于确定尺度和深度范围，没有用深度融合替代失败结果。',
        r'\newpage\pagetitle{资产规模与论文仍缺的证据}',
        f"资产库共有 {inventory['unique_objects']} 个不同对象：{inventory['by_source']['YCB']} 个 YCB 扫描物体，{inventory['by_source']['Fusion360']} 个 Fusion360 装配体。新增 75 个对象通过了仿真落地检查；这不代表能被机械手可靠操作。",
        f"开发集固定为 10 个对象。另已固定 {test['count']} 个测试对象，其中 30 个扫描物体、20 个装配体；名单、源文件哈希和分组均已保存。测试对象尚未进入模型实验。",
        '静态重建资产按最大边长 160 mm、质量 0.15 kg 设置。机器人子集另有尺寸配置，适配 80 mm 夹爪开口；20 例均通过 CPU 仿真静置检查，实际抓取仍未测。这些不是原物体的真实尺寸与重量。',
        r'\begin{center}\begin{tabular}{p{43mm}p{193mm}}',r'\toprule',r'四类实验表 & 尚缺的最终证据 \\',r'\midrule',
        r'重建质量 & 50 对象的冻结版本对照，当前模型 Procedura、RGB-D 方法 BundleSDF、输入条件与运行预算核查；新模型的外观评分。 \\',
        r'观察前后变化 & 20 对象、每对象 3 个初态的完整机器人过程；初始与最终模型的质量、照片使用情况、时间与成本。 \\',
        r'部件正确与可编辑性 & 20 个结构对象的照片标注、独立复核，以及各方法执行相同局部编辑后的目标正确性和其他部件保留情况。 \\',
        r'机制消融 & 10 个预选对象，同模型、同照片下比较有无检查修复，以及按部件编辑和整体编辑。 \\',
        r'\bottomrule\end{tabular}\end{center}',
        '现有独立进展报告有四类实验表，主要仍是开发证据。原论文只有重建表已经填入数值；本轮没有修改论文正文或结构。',
        '迭代顺序：开发集批量评测，按失败原因修改实现，回归检查，再比较整批变化。消融随机制设计；最终测试集用于验证冻结方法，不用于反复修改到超过基线。']
    repair_path=root/'bowl_coordinate_replay/geometry_comparison.json'
    if repair_path.exists():
        repair=json.loads(repair_path.read_text());old,new=repair['old'],repair['new']
        lines += [r'\newpage\pagetitle{本轮定位并修复的问题}',
            '红碗的分割框使用 0–1 坐标，提示点使用 0–1000 坐标。旧程序只检查范围，没有检查二者一致性，导致 13 次请求都没有拦住单位错误。',
            '以下复算只将错误分割框乘以 1000；照片、提示点、深度、原有多边形删除、估计位姿、融合照片和分辨率保持不变。没有再次调用 Codex，也没有根据真实网格修改提示。',
            r'\begin{center}\begin{tabular}{lrrr}',r'\toprule',
            r'红碗复算 & 表面距离 / mm ↓ & F@2mm ↑ & 覆盖率@2mm ↑ \\',r'\midrule',
            f"原分割框 & {old['symmetric_distance_mm']['mean']:.3f} & {old['fscore_at_2mm']:.3f} & {old['recall_at_2mm']:.3f} "+r'\\',
            '修正坐标单位 & '+formatted(new['symmetric_distance_mm']['mean'],new['symmetric_distance_mm']['mean'])+' & '+formatted(new['fscore_at_2mm'],new['fscore_at_2mm'])+' & '+formatted(new['recall_at_2mm'],new['recall_at_2mm'])+r' \\',
            r'\bottomrule\end{tabular}\end{center}',
            '这是已知开发案例的受控修复结果，单独保存；没有替换前页十对象结果，也不代表具名部件建模已经成功。默认入口现在在运行分割前检查坐标，错误会返回给 Agent 修改；同时返回分割与无效深度各自删除的像素数。',
            '部件覆盖诊断：旧程序只检查 Agent 已标部件的照片，把其他已拍到的表面误报为不可见。现在检查所有已取得且位姿被接受的照片；未标注照片只提供可见性证据，不会凭空决定部件身份。',
            'COLMAP：旧适配代码误把位姿状态的布尔字段当作函数调用。修正后电钻完成了原生相机估计、立体匹配、点云融合和表面重建；其他对象的匹配失败仍保留。']
    lines.append(r'\end{document}')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text('\n'.join(lines)+'\n')
    print(str(a.output))


if __name__=='__main__':main()
