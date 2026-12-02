"""Persist architecture audit and actual comparison results outside the manuscript."""
from _bootstrap import ROOT
import argparse,datetime,json
from pathlib import Path
from build_release_report import collect,read,table,best,number

LABELS={'ycb_025_mug':'Mug','ycb_051_large_clamp':'Clamp','ycb_037_scissors':'Scissors',
        'ycb_035_power_drill':'Drill','fusion_53728_43e862fe':'Assembly D'}


def selected(row):
    g=row.get('geometry',{});s=row.get('semantic',{})
    v=next((x for x in g.get('rows',[]) if x['method'] in ('agent_selected_asset','agent_part_construction')), {})
    return dict(surface_mm=v.get('surface_mm'),f2=v.get('f2'),
        parts=len(s['supported_required_units']) if s else None,
        edits=len(s['correct_unit_with_four_individual_edit_probes']) if s else None,
        required=s.get('required_semantic_units'),state=row.get('state'))


def collect_audit(root):
    older=root.parent/'uncalibrated_loop_v20';main=collect(root.parent/'uncalibrated_loop_v18')
    methods=[]
    for key,name in [('ours','Ours'),('viga','VIGA'),('procedura','Procedura')]:
        mean=main['ours_mean'] if key=='ours' else main['baselines'][key]['mean']
        rows=[r[key] for r in main['parts']]
        if len(rows)!=10 or any(r is None for r in rows):raise ValueError('Main ten-object part results incomplete')
        methods.append(dict(method=name,**mean,parts=sum(r['supported_units'] for r in rows),
            edits=sum(r['editable_units'] for r in rows),required=sum(r['required_units'] for r in rows),
            visual=main['visual_mean']['codex' if key=='ours' else key]))
    program=root/'program_geometry3_continued'
    if not program.exists():program=root/'program_geometry3'
    scores={r['object']:r for r in read(program/'release_evaluation.json',{}).get('objects',[])}
    comparisons=[]
    for item in read(program/'cohort.json',{}).get('objects',[]):
        identity=item['id'];case=program/identity
        previous=older/('raw_v21_continued' if identity=='ycb_025_mug' else 'raw_v23_parts2')
        old=next(r for r in read(previous/'release_evaluation.json')['objects'] if r['object']==identity)
        before=selected(old)
        # v21's frozen asset was re-reviewed with the corrected two-hemisphere packet.
        corrected=main['corrected_part_reviews'].get(identity+'__ours_v21') if identity=='ycb_025_mug' else None
        if corrected:before.update(parts=corrected['supported_units'],edits=corrected['editable_units'],required=corrected['required_units'])
        corrected=main['corrected_part_reviews'].get(identity+'__ours_v23') if identity!='ycb_025_mug' else None
        if corrected:before.update(parts=corrected['supported_units'],edits=corrected['editable_units'],required=corrected['required_units'])
        generation=read(case/'ours_status.json',dict(state='not_started'))
        meta=read(case/'ours/metadata.json',{})
        after=selected(scores.get(identity,{}));corrected=main['corrected_part_reviews'].get(identity+'__program')
        if corrected:after.update(parts=corrected['supported_units'],edits=corrected['editable_units'],required=corrected['required_units'])
        comparisons.append(dict(object=identity,measured=before,program=after,
            generation=generation,metadata=meta,source=str(case),previous_source=str(previous/identity)))
    native=read(older/'bundlesdf_dense_evaluation/status.json',{}).get('objects',[])
    recovered=read(root/'native_texture_recovery/evaluation/result.json')
    native=[recovered if recovered and r['object']==recovered['object'] else r for r in native]
    return dict(updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        audit=read(root/'method_audit.json'),main_methods=methods,main_objects=10,main_photos_each=12,
        main_average_scope='Object-equal geometry and J scores; pooled visible-unit counts for parts and edits',
        main_capture='Static simulated cameras, not active robot acquisition',comparisons=comparisons,
        program_root=str(program),program_evaluation=read(program/'release_evaluation.json',{}),
        native=native,native_recovery=read(root/'native_texture_recovery/output/recovery.json',{}),
        edit_operation_replay=read(root/'edit_scale_replay/status.json',{}),corrected_edit_operations=main['corrected_edit_operations'],
        formal_model_trials=0,manuscript_modified=False)


def ratio(v,key):
    return '/' if v.get(key) is None else f"{v[key]}/{v['required']}"


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    data=collect_audit(a.root.resolve());a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.with_suffix('.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    pre=r'''\documentclass[12pt,a4paper,landscape]{article}
\usepackage[margin=18mm]{geometry}
\usepackage{fontspec,xeCJK,booktabs,array}
\setmainfont{Times New Roman}\setsansfont{Times New Roman}\setmonofont{Times New Roman}
\setCJKmainfont{SimSun}\setCJKsansfont{SimSun}\setCJKmonofont{SimSun}
\pagestyle{empty}\setlength{\parindent}{0pt}\setlength{\parskip}{7pt}
\renewcommand{\arraystretch}{1.15}\setlength{\tabcolsep}{8pt}
\newcommand{\pagetitle}[1]{{\fontsize{17}{21}\selectfont\bfseries #1}\par}
\begin{document}
'''
    pages=[]
    text=r'\pagetitle{方法核查与十对象结果}'+'\n'+f"更新于 {data['updated'][:19].replace('T',' ')}（UTC）。这是独立实验报告，论文原稿未改。\n\n"
    text+='研究要求是 Agent 从原始观测控制测量、构建与检查，Blender 参与资产构建，全部实际步骤计入成本。此前代码却要求先有 TSDF 网格，才能调用 Blender 部件构建。没有对照证据证明这个限制最好；不能把实现习惯当成已经论证的方法选择。\n\n'
    text+='现有 Ours 的主要形状来自实测深度融合的 TSDF 网格。Blender 确实执行构建、分组和修改，但经常只是复制实测表面到命名对象，或在构建变差后撤回测量网格。最终由 Blender 导出，不等于几何由 Blender 程序从照片生成。\n\n'
    text+='Procedura 的公开实现先规划部件与装配关系，再逐件编写 OpenSCAD 模块，由编译器生成几何。渲染、结构检查、修正和材质处理随后进行。它不是先融合 TSDF 再切分。资料：spatiaos.github.io/projects/procedura；github.com/SpatiaOS/Procedura。\n'
    rows=[];methods=data['main_methods']
    for r in methods:
        counts=[r'\textbf{'+str(r[k])+'/45}' if r[k]==max(x[k] for x in methods) else str(r[k])+'/45' for k in ('parts','edits')]
        rows.append([r['method'],best(r['surface_mm'],[x['surface_mm'] for x in methods]),
            best(r['f2'],[x['f2'] for x in methods],False),
            *[best(r['visual'][k],[x['visual'][k] for x in methods],False) for k in ('geometry','semantic','aesthetics')],*counts])
    text+=table(['方法','距离 / mm ↓','F@2mm ↑','J-Geo ↑','J-Sem ↑','J-Aes ↑','正确部件','可编辑部件'],rows,'lrrrrrrr')
    text+='上表是同一批十对象结果，每对象 12 张静态仿真 RGB-D 照片。距离、F 及 J 分数按十对象等权平均；部件列累计十对象的 45 个可见结构单元，不是 45 个资产。三例新试验未混入主表。J 列沿用保存的 P3D 形状、语义、美观提示，采用统一灰模，不衡量颜色还原。\n\n'
    text+='Ours 使用稠密深度；VIGA、Procedura 是当前账号模型的本地多视图接入，使用共享估计预处理但没有稠密深度。该表不是完全相同信息量的对照，也不是两项基线官方实验的原样复现。八视图部件审查已统一，独立人工复核仍缺。\n'
    pages.append(text)
    text=r'\pagetitle{同照片的建模方式比较}'+'\n'
    text+='预先选择 Mug、Clamp、Scissors 三个开发对象，分别作为较简单的对照和两个未解决对象。沿用同一批 12 张照片、同一账号模型、最多六个资产版本，不使用正式测试对象。所有失败和撤回都保留。\n\n'
    text+='TSDF 路线：先融合深度表面，再由 Codex 编写 Blender 部件程序。Blender 路线：Codex 看原始照片，按需查询深度点及点间尺寸，从空场景编写程序创建部件，再看渲染图检查。后者没有提供测量网格、DA3 位姿或目标 CAD。两者的检查反馈有所不同，这是整体建模方式对比，不是单因素消融。\n'
    rows=[]
    for item in data['comparisons']:
        both=[item['measured'],item['program']]
        for name,v in zip(['TSDF','Blender'],both):
            counts=[]
            for key in ('parts','edits'):
                val=ratio(v,key);known=[x[key] for x in both if x.get(key) is not None]
                counts.append(r'\textbf{'+val+'}' if len(known)==2 and v.get(key)==max(known) else val)
            row=[LABELS[item['object']],name]
            for key,lower in [('surface_mm',True),('f2',False)]:
                values=[x.get(key) for x in both]
                row.append(best(v.get(key),values,lower) if all(x is not None for x in values) else number(v.get(key)))
            rows.append([*row,*counts])
    text+=table(['对象','构建方式','距离 / mm ↓','F@2mm ↑','正确部件','可编辑部件'],rows,'llrrrr')
    text+='“/”表示尚无完成的质量评价。没有对照成绩时，不把单边结果加粗或宣布胜出。TSDF 参考来自已完成的 Mug v21、Clamp/Scissors v23，尚不能代表未来统一冻结版本。\n\n'
    for item in data['comparisons']:
        state=item['generation'].get('state');ev=item['program'].get('state')
        desc=('已完成生成和评价' if ev=='completed' else '生成完成，评价未完成' if state=='completed' else
              '生成失败，失败记录保留' if state=='failed' else '执行中' if state=='running' else '尚未执行')
        text+=LABELS[item['object']]+'：'+desc+'。'
    text+='\n\n三例最初均在首次工具执行前发生账号 CLI 路由连接错误，未生成资产。这些尝试属于基础设施失败，不能用于比较建模质量；任务与成本保留后继续。独立账号连接测试成功，实验子进程现与父 IDE 会话标识隔离，并仅启用项目工具。服务端错误的具体原因尚未证实。\n\n'
    text+='最新 TSDF 复测中，夹具约 68\\% 的表面仍没有确定部件归属；剪刀程序遗漏未归属表面后被撤回。几何距离小不等于部件边界、身份和完整性正确。此次直接程序构建检查的是能否减少这种依赖，不预先声称程序构建一定更准确。\n'
    if data['corrected_edit_operations']:
        text+='\n可编辑列已统一修正尺寸操作：旧脚本在倒角前缩放顶点，10\\% 指令会得到约 9.945\\% 的实际变化。现对最终表面执行精确缩放，修改器保留、阈值不变，42 份冻结资产全部复算，没有新增模型调用或改变语义判定。\n'
    pages.append(text)
    text=r'\pagetitle{基线完成情况与下一步实验}'+'\n'
    text+='VIGA、Procedura 的十对象生成及共同评价已结束。完成执行不等于每个资产正确，也不等于正式测试已完成。COLMAP 十例均已尝试，仅一例生成网格，失败必须保留。\n\n'
    text+='BundleSDF 已完成三条 72 帧序列。组合件原先在纹理导出时因 UV 索引步长错误而崩溃；修复后复用保存的几何和位姿完成导出，未重新训练，顶点位置最大差异为 0。原失败及恢复时间均保留。下面是逐对象结果，不与 12 图主表混算。\n'
    rows=[[LABELS[r['object']],72,number(r.get('surface_mm')),number(r.get('f2'))] for r in data['native']]
    text+=table(['BundleSDF 对象','输入帧数','距离 / mm ↓','F@2mm ↑'],rows,'lrrr')
    text+='不同对象不是互相竞争的方法，因此不加粗跨对象的最好数值。AURORA、AIR-Embodied 仍没有本项目可报告的完整适配结果。\n\n'
    text+=table(['当前缺口','原因与下一步'],[
        ['建模方式与可靠部件','完成上页三例比较；检查尺寸、结构和成本，再扩到十开发对象。'],
        ['公平的正式主表','正式 50 对象观测已准备，建模 0/50；先冻结方法、匹配输入信息和成本。'],
        ['C1 完整机器人流程','仍缺同版 20 对象 × 3 初态的初始到最终覆盖、质量、实际用图及成本。'],
        ['C2 结构与实际编辑','仍缺 20 个结构对象的完整比较及独立人工复核；不能只看分组名称。'],
        ['最终机制消融','在固定十对象上分别关闭检查修复、比较整体与部件构建；保持其他条件一致。']], 'p{51mm}p{192mm}')
    text+='当前可以运行开发诊断和有明确单一变量的对照；正式消融需以最终方法为参照。不是必须等全面胜过基线才能做消融，也不能把修复连接或导出错误冒充方法贡献。\n\n'
    text+='论文仍按四类证据组织：重建质量、机器人过程、部件与编辑、机制消融。已有四张进展表不代表四类证据齐全。本轮代码、输出和费用记录独立保存，未改论文正文或结构。\n'
    pages.append(text)
    a.output.write_text(pre+'\n\\newpage\n'.join(pages)+'\n\\end{document}\n')
    print(json.dumps(dict(tex=str(a.output),pages=len(pages),objects=10,formal_model_trials=0)))


if __name__=='__main__':main()
