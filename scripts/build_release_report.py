"""Build a separate progress report from persisted results; never edit the manuscript."""
import argparse,datetime,json,hashlib
from pathlib import Path
from zoneinfo import ZoneInfo
from _bootstrap import ROOT
from runtime.baseline_sources import baseline_case

NAMES=['Drill','Clamp','Assembly A','Mug','Bowl','Mustard bottle','Scissors','Assembly B','Assembly C','Assembly D']


def read(p,default=None):
    import time
    for _ in range(3):
        try:return json.loads(p.read_text()) if p.exists() else default
        except json.JSONDecodeError:time.sleep(.05)
    return default
def number(v,digits=3):return '/' if v is None else f'{v:.{digits}f}'
def best(v,values,lower=True):
    if v is None:return '/'
    eligible=[x for x in values if x is not None]
    text=number(v)
    return r'\textbf{'+text+'}' if v==(min(eligible) if lower else max(eligible)) else text
def table(headers,rows,align):
    return '\\begin{center}\\begin{tabular}{'+align+'}\n\\toprule\n'+' & '.join(headers)+r' \\'+'\n\\midrule\n'+'\n'.join(' & '.join(map(str,r))+r' \\' for r in rows)+'\n\\bottomrule\n\\end{tabular}\\end{center}\n'


def collect(root):
    ours=read(root/'effective10.json')['objects'];baselines={};n=len(ours)
    from runtime.part_review_sources import complete_orientation_reviews,complete_edit_operation_reviews
    corrected=complete_orientation_reviews(root.parent/'uncalibrated_loop_v20')
    corrected_edits=complete_edit_operation_reviews(root.parent/'uncalibrated_loop_v21')
    corrected.update(corrected_edits)
    for item in ours:
        score=corrected.get(item['object']+'__ours')
        if score:item.update(**{k:score[k] for k in ('required_units','supported_units','editable_units')},semantic_score=score['score'])
    raw_continuation=read(root/'raw_plan_continuation.json',{})
    raw_plan_root=Path(raw_continuation['output']) if raw_continuation else root/'raw_plan_development3'
    for method in ('viga','procedura'):
        rows=[]
        for item in ours:
            identity=item['object'];case=baseline_case(root,identity,method)
            value=read(case/(method+'_status.json'),dict(state='not_started'))
            rows.append(dict(**value,source_case=str(case)))
        terminal=sum(r['state'] in ('completed','failed') for r in rows)
        meshes=sum(r.get('geometry_exported',False) for r in rows)
        complete=terminal==n
        baselines[method]=dict(rows=rows,completed=sum(r['state']=='completed' for r in rows),terminal=terminal,meshes=meshes,
            mean={k:sum((r.get(k) or 0) for r in rows)/n if complete and (k in ('f2','f5') or all(r.get(k) is not None for r in rows)) else None for k in ('surface_mm','f2','f5')})
    robot=root/'robot_development/mug_retry';records=read(robot/'unknown_workspace/inputs.json',{}).get('records',[])
    counts={name:sum(r.get('source_camera')==name for r in records) for name in ('top','wrist_right')}
    stages=[]
    for p in sorted((robot/'unknown_workspace').glob('asset_*/report.json')):
        j=read(p)
        if (p.parent/'candidate.ply').exists():stages.append(dict(asset=str(p.parent),views=len(j.get('T_reference_camera',[])),fused_views=len(j.get('fused_view_ids',[]))))
    robot_rows=[]
    episodes=[('Mug',root/'robot_development/mug_retry','v19'),('Bottle',root/'robot_development/bottle_v20','v20')]
    newer=root.parent/'uncalibrated_loop_v20/robot_development/mug_v21'
    if newer.exists():episodes.append(('Mug',newer,'v21'))
    for label,ep,release in episodes:
        obs=read(ep/'unknown_workspace/inputs.json',{}).get('records',[])
        state=read(ep/'status.json',{}).get('state')
        if state is None and label=='Bottle':state=read(root/'robot_development/bottle_v20_schedule.json',{}).get('state','not_started')
        ev=read(ep/'evaluation/final_shape.json');fused=ev.get('fused_sensor_views') if ev else None
        robot_rows.append(dict(object=label,release=release,state=state,counts={camera:sum(r.get('source_camera')==camera for r in obs) for camera in ('top','wrist_right')},
            fused_views=sum(fused.values()) if fused else None,surface_mm=ev['rigid_aligned_shape']['symmetric_distance_mm']['mean'] if ev else None))
    part=[]
    for item in ours:
        row=dict(object=item['object'],ours=dict(required_units=item['required_units'],supported_units=item['supported_units'],editable_units=item['editable_units']))
        for method in ('viga','procedura'):
            value=read(root/'parts_final10'/item['object']/method/'status.json',{})
            fresh=read(root/'parts_completed10'/item['object']/method/'status.json',{})
            if fresh.get('state')=='completed':value=fresh
            current_mesh=baseline_case(root,item['object'],method)/method/'mesh.ply'
            if value.get('state')=='completed' and (not current_mesh.exists() or
                    value.get('source_mesh_sha256')!=hashlib.sha256(current_mesh.read_bytes()).hexdigest()):value={}
            if item['object']=='ycb_006_mustard_bottle' and method=='viga':
                retry=read(root/'viga_bottle_review_retry/review/summary.json')
                if retry and fresh.get('state')!='completed':value=dict(state='completed',required_units=retry['required_semantic_units'],supported_units=len(retry['supported_required_units']),editable_units=len(retry['correct_unit_with_four_individual_edit_probes']))
            # A completed continuation changes the asset; old part scores cannot follow it.
            override=root/'baseline_completion10'/item['object']/(method+'_status.json')
            if override.exists() and fresh.get('state')!='completed':value={}
            row[method]=value if value.get('state')=='completed' else None
            score=corrected.get(item['object']+'__'+method)
            if score and row[method] is not None:row[method].update(score)
        part.append(row)
    captures=[read(p) for p in (root/'test50_capture').glob('*/capture_status.json')]
    visual={m:[] for m in ('codex','viga','procedura')}
    for item in ours:
        value=read(root/'visual_completed10'/item['object']/'all/status.json',{})
        if value.get('state')=='completed':
            for score in value['results']:
                method=score['method']
                mesh=(Path(item['run']).parent/'evaluation/offline_evaluation/codex_aligned.ply' if method=='codex' else
                    baseline_case(root,item['object'],method)/(method+'_evaluation/offline_evaluation')/(method+'_aligned.ply'))
                if mesh.is_file() and score.get('mesh_sha256')==hashlib.sha256(mesh.read_bytes()).hexdigest():
                    visual[method].append(score['scores_1_10'])
    visual_mean={m:{k:sum(s[k] for s in scores)/n if len(scores)==n else None for k in ('geometry','semantic','aesthetics')} for m,scores in visual.items()}
    return dict(timestamp=datetime.datetime.now(ZoneInfo('UTC')).isoformat(),
        ours=ours,ours_mean={k:sum(x[k] for x in ours)/n for k in ('surface_mm','f2','f5','dimension_mae_mm')},visual_mean=visual_mean,visual_completed={k:len(v) for k,v in visual.items()},
        baselines=baselines,parts=part,corrected_part_reviews=corrected,corrected_edit_operations=bool(corrected_edits),
        parts_evidence_version='opposite_hemispheres_v2' if corrected else 'legacy_four_views',repairs=read(root/'conditional_repairs.json',[]),
        test_captures_completed=sum(x['state']=='completed' for x in captures),test_total=50,formal_model_trials=0,
        robot=dict(state=read(robot/'status.json',{}).get('state','/'),counts=counts,stages=stages,evaluation=read(robot/'evaluation/final_shape.json')),robot_rows=robot_rows,
        part_program_trials={name:read(root/(name+'_evaluation/summary.json')) for name in ('scissors_program','scissors_planned_program')},
        raw_plan_development=read(raw_plan_root/'status.json',{}),
        usage=read(root/'usage_summary.json',{}).get('by_task',{}),paper_manuscript_changed=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=a.root.resolve();data=collect(root);a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.with_suffix('.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    pre=r'''\documentclass[12pt,a4paper,landscape]{article}
\usepackage[margin=18mm]{geometry}
\usepackage{fontspec,xeCJK,booktabs,array}
\setmainfont{Times New Roman}
\setsansfont{Times New Roman}
\setmonofont{Times New Roman}
\setCJKmainfont{SimSun}
\setCJKsansfont{SimSun}
\setCJKmonofont{SimSun}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{7pt}
\renewcommand{\arraystretch}{1.18}
\setlength{\tabcolsep}{8pt}
\newcommand{\pagetitle}[1]{{\fontsize{18}{23}\selectfont #1}\par\vspace{5pt}}
\begin{document}
'''
    pages=[];stamp=data['timestamp'][:19].replace('T',' ')
    text=r'\pagetitle{表 1：开发集重建质量}'+'\n'+f'更新于 {stamp}（UTC）。10 个固定开发对象，每个对象 12 张静态仿真采集的原始 RGB-D 照片，不是机械臂主动采集实验。距离、F 分数及 J 评分均为十对象等权平均。建模时没有提供真实网格或相机外参。尚未完成的整批统计用“/”表示。\n'
    m=data['ours_mean'];methods=[dict(name='Ours',progress='10/10',mesh='10/10',**m)]
    for key,label in [('viga','VIGA'),('procedura','Procedura')]:
        b=data['baselines'][key];methods.append(dict(name=label,progress=f"{b['terminal']}/10",mesh=f"{b['meshes']}/10",**b['mean']))
    methods.append(dict(name='COLMAP',progress='10/10',mesh='1/10',surface_mm=None,f2=.05281114,f5=.05933324))
    for row,key in zip(methods,['codex','viga','procedura','colmap']):row.update(data['visual_mean'].get(key,{k:None for k in ('geometry','semantic','aesthetics')}))
    rows=[]
    for r in methods:rows.append([r['name'],r['progress'],r['mesh'],*[best(r[k],[x[k] for x in methods],k=='surface_mm') for k in ('surface_mm','f2','f5','geometry','semantic','aesthetics')]])
    text+=table(['方法','已结束','有网格','距离 / mm ↓','F@2mm ↑','F@5mm ↑','J-Geo ↑','J-Sem ↑','J-Aes ↑'],rows,'lrrrrrrrr')
    text+='表面距离是双向表面距离均值；F@2mm、F@5mm 同时惩罚错误表面和缺失表面。评测仅做平移、旋转对齐，不调整大小。全部尝试结束后，未生成网格的 F 分数按 0 计入；距离不能用少数成功例冒充整批均值。粗体为当前已完整测得的最好数值，不代表最终排名。\n\n'
    visual_count=min(data['visual_completed'].values())
    text+=f'J-Geo、J-Sem、J-Aes 沿用 P3D 的形状、语义和美观评分提示，范围 1–10；使用统一灰模渲染和当前账号模型，评判时隐藏方法名。当前完成 {visual_count}/10 个对象的三方法评分。灰模美观分不衡量颜色还原。\n\n'
    text+='Ours：Codex 从原始观测调用分割、深度测量、表面融合和 Blender 建模工具，所有阶段计入流程。10 例都有网格，但只有 1 例保留了完整的命名部件构建结果；其余仍有退回测量网格或不完整分组的情况。\n\n'
    text+='VIGA：当前账号模型，最多 10 轮。Procedura：当前账号模型，保留规划、代码生成、最多 4 轮修正和着色。二者均是本地多视图接入，使用由同批照片估计的掩码、位姿和尺寸，不直接获得稠密深度；不是与 RGB-D Ours 完全同信息量的比较，也不是官方实验的原样复现。COLMAP 已尝试全部 10 例，9 例未生成网格。\n\n'
    text+='相对上一版 Ours，平均表面距离 4.863 → 2.613 mm，F@2mm 0.714 → 0.709，F@5mm 0.854 → 0.895，尺寸误差 78.647 → 38.039 mm。大块错误减少，细节精度没有一致提高。四次连接中断从原观测继续，原失败与成本均保留。\n'
    text+='同对象照片哈希已逐一核对。距离改善主要来自复杂组合件；十对象配对统计的距离变化 95\\% 区间为 [−6.556, 0.107] mm，仍跨过 0，不能宣称稳定的整体提升。\n'
    pages.append(text)
    robot=data['robot'];ev=robot['evaluation'];stages=robot['stages']
    text=r'\pagetitle{表 2：完整机器人过程}'+'\n'
    text+='下表区分历史试跑与最新 v21 回归。最新 Mug 已保存并融合顶部 4 张、右腕 3 张；后续补拍因连接持续失败而中断，重复把手和缺面仍在。不能把流程退出或网格导出记为完整成功。'
    text+='各版本分开记录。抓取使用顶部与左腕，重建使用顶部与右腕；机械臂动作由 Codex 根据图像、深度查询和执行反馈选择。\n'
    robot_state={'running':'运行中','completed':'流程已结束','failed':'未完成'}.get(robot['state'],robot['state'])
    states={'running':'运行中','completed':'流程已结束','failed':'未完成','waiting_previous_episode':'等待前例结束','not_started':'未开始','source_changed_before_launch':'待核对版本'}
    rows=[[r['object'],r['release'],states.get(r['state'],r['state'] or '/'),r['counts']['top'],r['counts']['wrist_right'],r['fused_views'] if r['fused_views'] is not None else '/',number(r['surface_mm'])] for r in data['robot_rows']]
    text+=table(['对象','版本','流程状态','顶部已保存','右腕已保存','最终融合照片','表面距离 / mm ↓'],rows,'lllrrrr')
    text+='“保存”表示照片和深度已经进入重建清单；“融合”表示它们实际进入当前网格。二者分别检查。流程结束也不等于模型质量合格；只有仿真退出、模型冻结后才读取真实几何进行评测。原先因连接中断而失败的 Mug 试跑保留，本轮是新的开发试跑。\n\n'
    text+='C1 仍缺：固定 20 个测试对象、每对象 3 个初始状态的完整过程，记录初始可用观测、后来新增观测、实际使用的照片、最终覆盖与质量以及时间和模型成本。初始与最终模型必须对应明确的照片清单。当前试跑不能替代这 60 次正式实验。\n\n'
    text+=f"资产库已有 99 个不同对象（51 个 YCB，48 个 Fusion360），固定测试集为 50 个对象。现在完成 {data['test_captures_completed']}/50 个对象的静态原始观测准备；正式模型实验仍为 0/50。测试集建模入口保持锁定，避免边看测试结果边改算法。\n\n"
    text+='全流程尚需解决右腕取景、夹爪遮挡以及跨视角配准。已有更完整的图像与动作反馈，但必须在多个对象上验证；增加照片数量本身不能替代正确利用照片。\n'
    pages.append(text)
    text=r'\pagetitle{表 3：可见部件与单独编辑}'+'\n每个对象先只看原始照片，固定有意义的可见结构单元及允许的划分方式，再检查各方法输出。十对象合计 45 个可见单元，汇总为单元数之和，不是 45 个资产，也不是十个对象正确率的平均。下表每格为“正确单元 / 通过编辑单元”；不是按 CAD 隐藏制造零件计数，也不使用 2 mm 作为语义通过条件。\n'
    if data['corrected_edit_operations']:
        text+='各方法的尺寸编辑已统一重算：对倒角等修改器处理后的实际表面放大 10\\%，仍检查精确比例和无关部件保持不变。原资产、模型判定、阈值均未改；旧脚本会因在倒角前缩放而误报尺寸失败。\n'
    orientation=root.parent/'uncalibrated_loop_v20/orientation_review_protocol.json'
    if data['corrected_part_reviews']:text+='本表已统一使用上下两个半球的八视图证据。37 份预先列出的冻结资产已全部复核，原模型与照片清单未改；旧四视图评分保留在原始记录中。修正评分不等于算法改进，独立人工复核仍缺。\n'
    elif orientation.exists():text+='本表暂保留旧四视图评分。后续发现导出坐标朝向不同、评测图只覆盖上半球，杯底被误认成封住的杯口；现已统一为上下八视图，37 份冻结资产整批复核。修正结果另列迭代报告，不把旧分数作为最终胜负结论。\n'
    rows=[]
    for name,row in zip(NAMES,data['parts']):
        values=[row[m] for m in ('ours','viga','procedura')]; cells=[]
        for value in values:
            if value is None:cells.append('/');continue
            cells.append(' / '.join((r'\textbf{'+str(value[k])+'}' if value[k]==max(x[k] for x in values if x is not None) else str(value[k])) for k in ('supported_units','editable_units')))
        rows.append([name,str(row['ours']['required_units']),*cells])
    text+=table(['对象','所需单元','Ours','VIGA','Procedura'],rows,'lrrrr')
    totals={key:sum(row['ours'][key] for row in data['parts']) for key in ('supported_units','editable_units','required_units')}
    text+=f"Ours 合计正确 {totals['supported_units']}/{totals['required_units']}，完成四类单独编辑检查 {totals['editable_units']}/{totals['required_units']}。编辑包括改尺寸、平移、删除和改材质，并检查无关结构保持不变。这是同模型族的独立上下文检查，仍需人工独立复核；不能称为人工真值。\n\n"
    text+='C2 的主要问题是：同一部件在换角度后被认成另一个部件；一部分表面没有建出来；命名组同时带入了邻近结构。更多三角面有标签或导出更多对象，都不能代替部件正确。最新三例原始观测回归与夹具失败在独立迭代报告中列出，不替换这里的十对象同版本对照。\n'
    text+='\n同一个未改动剪刀模型的重复自动评审出现了 0/6 与 1/6 的差异，可编辑数均为 0。已保留原固定评分，没有把评审波动当作算法收益；正式结果仍需独立人工复核。\n'
    pages.append(text)
    text=r'\pagetitle{表 4：已定位问题的修复复测}'+'\n下列修复从已有开发模型继续，单独报告，不替换表 1 的整轮结果。Codex 根据原始照片和深度选择操作；真实网格只在操作结束后用于评测。\n'
    rows=[]
    for row in data['repairs']:
        if row.get('state')!='evaluated':continue
        name={'cleanup_A_corrected':'Assembly A','cleanup_B':'Assembly B','cleanup_D_plane':'Assembly D'}[row['repair']]
        for key,label in [('before','修复前'),('after','修复后')]:rows.append([name,label,*[best(row[key][k],[row['before'][k],row['after'][k]],k in ('surface_mm','dimension_mae_mm')) for k in ('surface_mm','f2','f5','dimension_mae_mm')]])
    text+=table(['对象','版本','表面距离 / mm ↓','F@2mm ↑','F@5mm ↑','尺寸误差 / mm ↓'],rows,'llrrrr')
    text+='A：掩码留下了远处背景，按照片与相机深度删去后尺寸恢复。D：孔洞里的桌面与物体深度重叠；新增工具根据 Codex 选择的桌面点拟合平面，再从掩码中删除该平面，已实际用于 12 张照片。B：掩码修正改善 2 mm 指标，但 5 mm 指标下降，仍有细碎表面与配准问题。\n\n'
    text+='代码检查：深度、平面删除、跨视图对应与默认工具接入 16 项，baseline 参数与错误归因 2 项，部件名称对应与汇总 12 项，原始观测计划接入 9 项检查通过。修复了 OBJ 空格转下划线导致编辑检查找不到对象的问题，复用了原模型及评审。原图、深度、旧掩码、失败尝试和撤回候选均保留。\n\n'
    raw=data['raw_plan_development'];finished=[r for r in raw.get('objects',[]) if r.get('state')=='completed']
    text+=f"三对象原始观测计划试验已评测 {len(finished)}/3。"
    if finished:
        labels={'ycb_037_scissors':'Scissors','ycb_035_power_drill':'Drill','fusion_53728_43e862fe':'Assembly D'}
        text+='；'.join(f"{labels[r['object']]}：距离 {r['surface_mm']:.3f} mm，正确 {r['supported_units']}/{r['required_units']}、可编辑 {r['editable_units']}/{r['required_units']}" for r in finished)+'。'
    text+='这是新开发候选，没有替换表 1 或表 3。\n\n'
    text+='正式消融仍缺：在预选 10 个测试对象上，以相同模型和观测比较有无检查修复、按部件编辑与整体编辑。正式重建还缺冻结版本的 50 对象对照；部件实验还缺 20 个结构对象与人工独立复核。BundleSDF 的稠密序列输入、AURORA／AIR-Embodied 的完整可复现结果仍未补齐。当前没有全面超过所有 baseline 的结论。\n\n'
    text+='本文件是独立实验进展报告。未修改论文正文、方法章节或结构。\n'
    pages.append(text)
    a.output.write_text(pre+'\n\\newpage\n'.join(pages)+'\n\\end{document}\n')
    print(json.dumps(dict(tex=str(a.output),snapshot=str(a.output.with_suffix('.json')),tables=4,formal_model_trials=0)))


if __name__=='__main__':main()
