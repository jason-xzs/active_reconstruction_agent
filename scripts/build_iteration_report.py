"""Readable separate report for the v20 iteration; never changes manuscript files."""
from _bootstrap import ROOT
import argparse,datetime,json
from pathlib import Path
from zoneinfo import ZoneInfo
from build_release_report import collect,read,table,number,best


def collect_iteration(root):
    release=root.parent/'uncalibrated_loop_v18';previous=collect(release)
    old={r['object']:r for r in previous['ours']};raw=read(root/'raw_v21_continued/release_evaluation.json',{})
    corrected=previous['corrected_part_reviews']
    regression=[]
    for row in raw.get('objects',[]):
        identity=row['object'];g=row.get('geometry',{});s=row.get('semantic',{})
        actual=next((r for r in g.get('rows',[]) if r['method'] in ('agent_selected_asset','agent_part_construction')),None)
        regression.append(dict(object=identity,state=row['state'],before=old[identity],after=dict(
            surface_mm=actual['surface_mm'] if actual else None,f2=actual['f2'] if actual else None,
            supported=len(s['supported_required_units']) if s else None,
            editable=len(s['correct_unit_with_four_individual_edit_probes']) if s else None,
            required=s.get('required_semantic_units'),retained_authored=g.get('selected_agent_authored_parts'))))
        score=corrected.get(identity+'__ours_v21')
        if score:regression[-1]['after'].update(supported=score['supported_units'],editable=score['editable_units'],required=score['required_units'])
    robot=root/'robot_development/mug_v21';records=read(robot/'unknown_workspace/inputs.json',{}).get('records',[])
    geometry=read(robot/'evaluation/final_shape.json',{})
    feedback=[{**read(path,dict(state='not_started')),'object':identity} for identity,path in [
        ('Mug',root/'component_feedback2/ycb_025_mug/status.json'),
        ('Clamp',root/'component_feedback_clamp_continued/status.json')]]
    for item in feedback:
        identity={'Mug':'ycb_025_mug','Clamp':'ycb_051_large_clamp'}[item['object']]
        for variant in ('before','after'):
            score=corrected.get(identity+'__feedback_'+variant)
            if score:item['variants'][variant].update(supported=score['supported_units'],editable=score['editable_units'],required=score['required_units'])
    active=read(root/'native_runtime_active.json',{})
    native=read(Path(active['status']) if active else root/'bundlesdf_native_continued2/status.json',{})
    protocol=read(root/'orientation_review_protocol.json',{})
    audit_shards=[read(root/f'orientation_review{shard}/status.json',{}) for shard in (0,1)]
    audit_rows=[r for shard in audit_shards for r in shard.get('objects',[])]
    expected=len(protocol.get('tasks',[]));completed=sum(r['state']=='completed' for r in audit_rows)
    audit_state=('completed' if expected and completed==expected else
        'partial_failure' if expected and all(s.get('state') in ('completed','partial_failure','failed') for s in audit_shards) else
        'running' if expected else 'not_started')
    orientation=dict(total=expected,completed=completed,failed=sum(r['state']=='failed' for r in audit_rows),results=audit_rows,state=audit_state)
    orientation['aggregate']=[]
    if orientation['state']=='completed':
        for method in ('ours','viga','procedura'):
            selected=[r for r in audit_rows if r['method']==method]
            if len(selected)!=10 or not all(r.get('same_asset') for r in selected):
                raise ValueError('Incomplete or changed-asset orientation audit')
            orientation['aggregate'].append(dict(method=method,objects=len(selected),
                **{key:sum(r[key] for r in selected) for key in ('required','before_supported','after_supported','before_editable','after_editable')}))
    (root/'orientation_review_summary.json').write_text(json.dumps(orientation,indent=2))
    return dict(updated=datetime.datetime.now(ZoneInfo('UTC')).isoformat(),previous=previous,
        raw_state=raw.get('state'),regression=regression,part_pose=read(root/'part_pose3/review_status.json',{}),
        component_feedback=feedback,robot=dict(**read(robot/'status.json',{}),
            cameras={c:sum(r.get('source_camera')==c for r in records) for c in ('top','wrist_right')},evaluation=geometry),
        native_backend=native,native_evaluation=read(root/'bundlesdf_dense_evaluation/status.json',{}),
        native_recovery=read(root.parent/'uncalibrated_loop_v21/native_texture_recovery/evaluation/result.json'),
        orientation_audit=orientation,formal_model_trials=0,manuscript_modified=False,
        raw_v22_clamp=dict(generation=read(root/'raw_v22_clamp/ycb_051_large_clamp/ours_status.json',{}),
            evaluation=read(root/'raw_v22_clamp/release_evaluation.json',{})),
        construction_retention=read(root/'construction_retention_replay/construction.json',{}).get('surface_retention'),
        raw_v23=dict(generation=read(root/'raw_v23_parts2/ours_batch.json',{}),
            objects=[{**read(root/'raw_v23_parts2'/item['id']/'ours_status.json',{}),'object':item['id']}
                     for item in read(root/'raw_v23_parts2/cohort.json',{}).get('objects',[])],
            evaluation=read(root/'raw_v23_parts2/release_evaluation.json',{})),
        allowance=read(root/'account_latest.json',read(root/'account_after.json',read(root/'account_current.json',{}))))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=a.root.resolve();data=collect_iteration(root);save=a.output;save.parent.mkdir(parents=True,exist_ok=True)
    save.with_suffix('.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    (root/'delivery_status.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    pre=r'''\documentclass[12pt,a4paper,landscape]{article}
\usepackage[margin=17mm]{geometry}
\usepackage{fontspec,xeCJK,booktabs,array}
\setmainfont{Times New Roman}\setsansfont{Times New Roman}\setmonofont{Times New Roman}
\setCJKmainfont{SimSun}\setCJKsansfont{SimSun}\setCJKmonofont{SimSun}
\pagestyle{empty}\setlength{\parindent}{0pt}\setlength{\parskip}{7pt}
\newcommand{\pagetitle}[1]{{\fontsize{16}{20}\selectfont\bfseries #1}\par}
\begin{document}
'''
    pages=[];names={'ycb_035_power_drill':'Drill','ycb_025_mug':'Mug','ycb_037_scissors':'Scissors'}
    text=r'\pagetitle{当前方法与本轮整轮回归}'+'\n'+f"更新于 {data['updated'][:16].replace('T',' ')}（UTC）。本文件是独立进展报告，没有修改论文原稿。\n\n"
    text+='Codex 根据图像选择机械臂动作、照片、分割提示、重建及 Blender 程序。Python harness 执行并检查动作与输入版本，抓取和重建分别续接各自的 Codex 对话。抓取看顶部与左腕，重建看顶部与右腕。相机内参和深度可用；已知外参、手眼标定和目标 CAD 不进入在线流程。\n\n'
    text+='实际建模流程：原始 RGB-D → Codex 选分割提示 → SAM 前景 → DA3 估计相对位姿 → 深度融合表面 → 比较原配准与联合几何配准 → Codex 编写 Blender 部件程序 → 检查、修复或继续观察。TSDF 是实测深度融合得到的表面，当前大部分几何由它提供。Blender 实际创建、分组、编辑和导出；不要求把准确表面替换成简单几何体。\n\n'
    text+='以下三对象是 v21 从原始观测开始的完整建模回归，每对象 12 张固定照片；不含机械臂采集。启动路径失败及原成本保留，修复后续接原对话和原轮数。\n'
    rows=[]
    for r in data['regression']:
        b,c=r['before'],r['after'];count=lambda value: (r'\textbf{'+str(value)+'/'+str(b['required_units'])+'}' if value is not None and value==max(b['supported_units'],c['supported'] or 0) else str(value)+'/'+str(b['required_units'])) if value is not None else '/'
        rows.append([names[r['object']],best(b['surface_mm'],[b['surface_mm'],c['surface_mm']]),best(c['surface_mm'],[b['surface_mm'],c['surface_mm']]),
            best(b['f2'],[b['f2'],c['f2']],False),best(c['f2'],[b['f2'],c['f2']],False),
            count(b['supported_units']),count(c['supported'])])
    text+=table(['对象','旧距离 / mm ↓','新距离 / mm ↓','旧 F@2mm ↑','新 F@2mm ↑','旧正确部件','新正确部件'],rows,'lrrrrrr')
    retained=sum(bool(r['after']['retained_authored']) for r in data['regression'])
    text+=f'三例中 {retained} 例保留 Codex 编写的部件构建程序；剪刀撤回较差的程序模型，最终仍是一整块测量网格。几何主要来自更好的测量与配准；保留的部件构建前后表面距离基本不变，不能把配准改善解释成程序本身生成了更准确的形状。剪刀的 F@2mm 略降。'
    text+=('部件列已统一为八视图检查，覆盖两个半球；仍缺独立人工复核。\n' if data['previous']['corrected_part_reviews'] else '表中部件数保留原四视图评审；新发现视角覆盖有偏，统一复核见末页，暂不作为最终部件成绩。\n')
    pages.append(text)
    previous=data['previous'];m=previous['ours_mean'];methods=[dict(name='Ours',surface_mm=m['surface_mm'],f2=m['f2'],visual=previous['visual_mean']['codex'],key='ours')]
    for key,label in [('viga','VIGA'),('procedura','Procedura')]:
        methods.append(dict(name=label,**previous['baselines'][key]['mean'],visual=previous['visual_mean'][key],key=key))
    for row in methods:
        parts=[p[row['key']] for p in previous['parts'] if p[row['key']]]
        row['parts']=sum(p['supported_units'] for p in parts);row['edits']=sum(p['editable_units'] for p in parts)
    text=r'\pagetitle{十对象对照与论文缺口}'+'\n以下保留同一版十对象完整开发结果，不把上页三例新结果替换进去。VIGA 和 Procedura 均已完成 10/10；统一视觉评分和基线部件检查也已补齐。\n'
    rows=[]
    for r in methods:
        rows.append([r['name'],best(r['surface_mm'],[x['surface_mm'] for x in methods]),best(r['f2'],[x['f2'] for x in methods],False),
            *[best(r['visual'][k],[x['visual'][k] for x in methods],False) for k in ('geometry','semantic','aesthetics')],
            *[(r'\textbf{'+str(r[k])+'/45}' if r[k]==max(x[k] for x in methods) else str(r[k])+'/45') for k in ('parts','edits')]])
    text+=table(['方法','距离 / mm ↓','F@2mm ↑','J-Geo ↑','J-Sem ↑','J-Aes ↑','正确部件','可编辑部件'],rows,'lrrrrrrr')
    text+='Ours：Codex 控制的 RGB-D 测量与部件建模。VIGA：代码生成、渲染、检查循环，最多 10 轮。Procedura：结构规划、代码生成、最多 4 轮修正与着色。基线为当前账号模型的本地多视图接入，使用同批照片的估计预处理，但没有稠密深度；这不是完全相同输入信息量的比较，也不是官方实验原样复现。\n\n'
    text+='J-Geo、J-Sem、J-Aes 是保存的 P3D 形状、语义、美观提示在统一灰模上的 1–10 分。灰模美观不测颜色。部件按事先冻结的照片清单检查，再执行改尺寸、移动、删除、改材质。当前为独立上下文模型判断，尚无人工独立复核。'
    text+=('部件列已统一为八视图证据；原四视图成绩单独保留。\n' if previous['corrected_part_reviews'] else '表中部件分来自旧四视图证据，存在视角覆盖问题，正在整批复核；不能直接作为最终胜负结论。\n')
    text+='十对象配对自举 20,000 次：相对 VIGA/Procedura 的平均距离变化 95\\% 区间分别为 [−5.768, −1.176] / [−3.418, −0.478] mm。这是开发集系统比较，仍有输入信息量差异。\n'
    text+=table(['还缺什么','当前证据','仍需完成'],[
        ['正式重建比较','50 对象、600 组静态观测已准备','冻结版本后运行 50 对象；匹配输入与成本'],
        ['完整机器人流程','最新同初态回归中断；冻结输出已评价','20 对象 × 3 初态的质量、覆盖与成本'],
        ['可靠部件建模','十对象与三例新回归仍有错误','修复身份和完整性；20 结构对象及人工复核'],
        ['机制消融','已有配准、固定标注诊断','10 对象检查修复开关、部件与整体编辑对照'],
        ['其他基线','COLMAP 10 例仅 1 例产出网格','BundleSDF 原生运行；其他方法完整适配结果']], 'p{35mm}p{83mm}p{125mm}')
    pages.append(text)
    text=r'\pagetitle{已定位原因与正在验证的修复}'+'\n'
    text+='固定相同部件标注、只换配准几何的六组历史诊断没有改善当时的部件分数；它们使用原四视图检查，不并入下列八视图汇总。更好的几何不会自动修正错误的部件身份。\n\n'
    text+='进一步查明：杯子约 34\\% 的表面未归属；旧检查页只显示已提出的部件组，后续程序将未归属表面整体并入杯身，带入了把手表面。v22 现在直接显示未归属表面与原图对照，包含尚未标部件的照片；这些表面也可单独检查。新规则要求按原图补标或保留不确定性，不按大组名称默认合并。\n'
    state_names={'running':'运行中','completed':'已结束','failed':'失败','not_started':'未开始'};rows=[]
    for r in data['component_feedback']:
        b=r.get('variants',{}).get('before',{});c=r.get('variants',{}).get('after',{})
        cell=lambda x:f"{x['supported']}/{x['required']}" if x else '/'
        status='中断，已评测' if r.get('generation')=='failed' and r['state']=='completed' else state_names.get(r['state'],r['state'])
        cell=lambda x:((r'\textbf{'+str(x['supported'])+'/'+str(x['required'])+'}') if x['supported']==max(b.get('supported',0),c.get('supported',0)) else str(x['supported'])+'/'+str(x['required'])) if x else '/'
        rows.append([{'ycb_025_mug':'Mug','ycb_051_large_clamp':'Clamp'}.get(r['object'],r['object']),status,cell(b),cell(c),
            best(b.get('surface_mm'),[b.get('surface_mm'),c.get('surface_mm')]),best(c.get('surface_mm'),[b.get('surface_mm'),c.get('surface_mm')])])
    text+=table(['对象','修复状态','修复前部件','修复后部件','前距离 / mm ↓','后距离 / mm ↓'],rows,'llrrrr')
    text+='这是从既有分组开始的条件修复，不能替代完整原始观测实验，也不是已经证明效果的单因素消融。'
    text+=('部件数已统一为八视图评分。' if previous['corrected_part_reviews'] else '部件数保留旧四视图评分，正在统一复核。')
    text+='没有向生成模型提供评价清单、CAD、分数或期望答案。\n\n'
    robot=data['robot'];text+=f"最新 Mug 机器人回归：{state_names.get(robot.get('state'),robot.get('state','/'))}；已保存顶部 {robot['cameras']['top']} 张、右腕 {robot['cameras']['wrist_right']} 张。"
    if robot['evaluation']:
        e=robot['evaluation'];m=e['rigid_aligned_shape'];text+=f"离线检查确认七张均实际融合，距离 {m['symmetric_distance_mm']['mean']:.3f} mm，F@2mm {m['fscore_at_2mm']:.3f}。任务因连接持续重试而超时，模型已指出重复把手和缺面，未完成后续补拍修复；不能记为完整成功。"
    else:text+='最终输出冻结前不读目标几何评分。'
    text+='\n\n'
    stages=data['native_backend'].get('stages',[]);last=stages[-1] if stages else {}
    stage_names={'python_packages':'恢复 Python 依赖','pytorch3d_clone':'恢复变换工具','pytorch3d_checkout':'锁定工具版本',
        'cuda_extensions':'编译 CUDA 扩展','full_import':'检查完整运行环境','native_import':'检查跟踪库',
        'renderer_check':'离屏渲染检查','weight_download':'下载并校验权重','weight_downloader_dependencies':'恢复下载工具依赖'}
    stage=stage_names.get(last.get('stage'),last.get('stage','/').replace('_',r'\_'))
    native=data['native_backend'];objects=native.get('objects',[])
    text+='BundleSDF：290 个原版本包全部校验并安装，原生跟踪库已编译并导入通过。当前阶段：'+stage+'（'+state_names.get(last.get('state'),last.get('state','/'))+'）。'
    if data['native_evaluation'].get('state')=='completed':
        values=data['native_evaluation']['objects'];recovered=data['native_recovery']
        values=[recovered if recovered and r['object']==recovered['object'] else r for r in values]
        text+='三条 72 帧序列均已结束，'+str(sum(r.get('surface_mm') is not None for r in values))+' 条已导出并完成几何评价；与 12 图静态表不是同预算。'
        if recovered:text+='组合件原先在纹理导出时发生 UV 下标越界，修复后复用原几何和位姿完成导出，未重新训练；原失败记录保留，恢复后顶点位置未变。'
    elif objects:
        text+='三条 72 帧序列中，'+str(sum(r.get('state')=='completed' and r.get('final_mesh_exists',False) for r in objects))+' 条已导出网格，尚须独立评价；与 12 图静态表不是同预算。'
    else:text+='接着执行三条 72 帧连续序列，不能把安装或编译当作完整基线。'
    if native.get('state')=='failed':text+='当前步骤失败，错误记录保留，尚未完成原生重建。'
    text+='\n\n'
    text+='本轮还修复了嵌套冻结启动的共享路径、VIGA 断线后重复执行编辑的风险、评分图片与相机不一致的缓存、GPU 分配未传到工具的问题。依赖检查提前到模型调用前。原失败、撤回候选及成本全部保留；论文原稿未改。\n'
    follow=data['raw_v22_clamp'];generation=follow['generation'];evaluated=follow['evaluation'].get('objects',[])
    text+='\nv22 的夹具整轮回归：'+state_names.get(generation.get('state'),generation.get('state','未开始'))+'。使用同一批 12 张原始照片、六个资产版本，验证未归属表面反馈是否在默认完整流程起作用。'
    if evaluated and evaluated[0].get('state')=='completed':
        score=evaluated[0]['semantic'];geometry=next(r for r in evaluated[0]['geometry']['rows'] if r['method']=='agent_selected_asset')
        text+=f"八视图评价：正确部件 {len(score['supported_required_units'])}/{score['required_semantic_units']}，距离 {geometry['surface_mm']:.3f} mm。"
        if not generation.get('named_parts_exported'):
            text+='分件程序丢掉约 61\\% 的实测三角面，已撤回，最终保留整体测量网格，部件任务未完成。'
    else:text+='结束后使用冻结照片清单和八视图评价；当前不填入未完成成绩。'
    if data['construction_retention']:
        fraction=data['construction_retention']['reference_to_output']['aggregate']['fraction_within']['2mm']
        text+=f'\n默认 v23 已增加导出表面保留检查，按原始组返回双向距离，不读真值或自动选优。同一失败程序离线回放只覆盖 {fraction*100:.1f}\\% 的参考表面（2 mm）；尚未证明后续模型会修好。'
    text+='\n'
    pages.append(text)
    audit=data['orientation_audit']
    text=r'\pagetitle{评测视角修正：资产未改，统一复查}'+'\n'
    text+='旧部件检查只从模型坐标的正 Z 半球拍四张图，但不同方法的导出坐标朝向不同。逐图检查发现，杯子底部朝向旧相机，审查将杯底误认成封住的杯口。补充相反半球视图后，杯口清楚可见；仍须检查实际孔洞和未归属表面，不能因此自动判全部通过。此次检查由 Agent 完成，尚无独立人工复核。\n\n'
    text+='已修复为上下两个半球共八个视图，保存相机与渲染程序版本，并提醒审查模型不要把坐标上方等同于物体顶部。两项相机覆盖测试通过。只改评测证据，原始照片、部件清单、模型和编辑检查要求不变，旧结果全部保留。\n\n'
    text+=f"预先列出 {audit['total']} 份冻结资产：十对象×三方法，加本轮三份整轮输出和四份条件修复前后输出。当前完成 {audit['completed']}/{audit['total']}，失败 {audit['failed']} 份；全部评价完成前不替换主表汇总，不挑选有利重评分。\n"
    if audit['state']=='partial_failure':text+='本批尝试已结束，失败项保留并待恢复，不标记为仍在运行。\n'
    labels={'ours':'Ours 原版','ours_v21':'Ours v21','viga':'VIGA','procedura':'Procedura','feedback_before':'反馈修复前','feedback_after':'反馈修复后'}
    rows=[]
    for r in audit['results']:
        if r['object']!='ycb_025_mug':continue
        if r['state']=='completed':
            values=[r['before_supported'],r['after_supported']]
            counts=[(r'\textbf{'+str(x)+'/'+str(r['required'])+'}' if x==max(values) else str(x)+'/'+str(r['required'])) for x in values]
            rows.append([labels[r['method']],*counts,'未改'])
        else:rows.append([labels[r['method']],'/','/','未改'])
    text+=table(['Mug 资产','旧四视图评分','新八视图评分','资产几何'],rows,'lrrl')
    if audit['aggregate']:
        rows=[]
        for r in audit['aggregate']:
            cells=[]
            for key in ('before_supported','after_supported','before_editable','after_editable'):
                value=str(r[key])+'/'+str(r['required'])
                cells.append(r'\textbf{'+value+'}' if r[key]==max(x[key] for x in audit['aggregate']) else value)
            rows.append([{'ours':'Ours','viga':'VIGA','procedura':'Procedura'}[r['method']],*cells])
        text+=table(['十对象方法','旧正确部件','新正确部件','旧可编辑部件','新可编辑部件'],rows,'lrrrr')
    text+='这些差异是评测证据修正，不是算法质量提升，也不能把模型重评当作独立人工复核。夹具跨臂串组、接触垫和弹簧表示不完整等实际问题仍需解决。\n'
    pages.append(text)
    if data['raw_v23']['objects']:
        text=r'\pagetitle{默认 v23：完整原始观测复测}'+'\n'
        text+='预先选定仍失败的夹具和剪刀，各使用原来相同的 12 张照片、最多六个资产版本。从原始观测开始，不提供预制网格、掩码、位姿、部件答案或评分。这里只运行开发对象，没有启用正式测试集。\n\n'
        text+='新反馈在代码执行前保存实测参考，导出后逐组返回保留比例及双向距离。表面没有名字时也不能默默丢掉；需要查原图补标，或明确保留未确定归属的表面。此反馈不把背景/夹爪强行保留，也不自动认定部件正确。\n\n'
        text+='另修复混合有无 UV 的网格在 PLY 中导出无效纹理坐标的问题。检查 PLY 使用顶点颜色，OBJ/Blend 仍保留 UV。原失败代码重放核对了逐三角面位置和颜色，均未改变；没有用新模型调用完成此验证。这两项是工程修复，不作为已经隔离变量的消融结论。\n'
        rows=[];evaluated={r['object']:r for r in data['raw_v23']['evaluation'].get('objects',[])}
        for row in data['raw_v23']['objects']:
            identity=row['object'];item=evaluated.get(identity,{});g=item.get('geometry',{});s=item.get('semantic',{})
            selected=next((r for r in g.get('rows',[]) if r['method']=='agent_selected_asset'),{})
            progress=state_names.get(row.get('state'),row.get('state','等待运行'))
            if row.get('state')=='completed':progress='有命名构建' if row.get('named_parts_exported') else '未交付部件'
            count=lambda value: str(len(s[value]))+'/'+str(s['required_semantic_units']) if s else '/'
            rows.append([{'ycb_051_large_clamp':'Clamp','ycb_037_scissors':'Scissors'}[identity],progress,
                number(selected.get('surface_mm')),number(selected.get('f2')),
                count('supported_required_units'),count('correct_unit_with_four_individual_edit_probes')])
        # Different objects are not competing methods: do not bold a cross-object "winner".
        text+=table(['对象','生成状态','距离 / mm ↓','F@2mm ↑','正确部件','可编辑部件'],rows,'llrrrr')
        text+='评价使用固定照片清单、统一八视图和四类实际编辑检查。所有失败和撤回都保留，生成结束不等于部件合格；尚未测得的数值显示“/”。完成后仍需更多对象回归与独立人工复核，不以两例结果直接替换十对象主表。\n'
        pages.append(text)
    save.write_text(pre+'\n\\newpage\n'.join(pages)+'\n\\end{document}\n')
    print(json.dumps(dict(tex=str(save),pages=len(pages),raw_state=data['raw_state'],formal_model_trials=0)))


if __name__=='__main__':main()
