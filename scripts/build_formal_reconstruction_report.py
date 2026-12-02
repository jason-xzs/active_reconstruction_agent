"""Summarize the entire frozen test denominator, including absent outputs."""
from _bootstrap import ROOT
import argparse,json,os,shutil,subprocess
from pathlib import Path
import numpy as np
from project_paths import WORKSPACE
from run_development_cohort import save
from build_depth_baseline_report import table

NAMES={'codex':'Ours','viga':'VIGA','procedura':'Procedura','estimated_tsdf':'TSDF'}


def aggregate(rows,expected):
    complete=len(rows)==expected and all(r.get('f2') is not None for r in rows)
    distances=[r['surface_mm'] for r in rows if r.get('surface_mm') is not None]
    return dict(total=expected,scored=len(rows),meshes=sum(bool(r.get('mesh_exported')) for r in rows),
        surface_mm=float(np.mean(distances)) if complete and distances else None,
        f2=float(np.mean([r['f2'] for r in rows])) if complete else None,
        f5=float(np.mean([r['f5'] for r in rows])) if complete else None,
        evaluator_errors=sum(r.get('state')=='evaluation_failed' for r in rows),
        distance_denominator=len(distances),fscore_denominator=expected if complete else None)


def collect(root):
    protocol=json.loads((root/'protocol.json').read_text())
    p=root/'geometry_results.json';results=json.loads(p.read_text()) if p.exists() else dict(state='not_started',objects=[])
    rows=results['objects'];ids=protocol['test_object_ids'];means={method:aggregate([r for r in rows if r['method']==method],len(ids)) for method in NAMES}
    strata={group:{method:aggregate([r for r in rows if r['method']==method and r['source']==group],sum(i.startswith('ycb_')==(group=='YCB') for i in ids)) for method in NAMES} for group in ('YCB','Fusion360')}
    comparisons={};ours={r['object']:r for r in rows if r['method']=='codex'}
    for method in ('viga','procedura','estimated_tsdf'):
        theirs={r['object']:r for r in rows if r['method']==method}
        if len(ours)!=len(ids) or len(theirs)!=len(ids) or any(ours[i].get('f2') is None or theirs[i].get('f2') is None for i in ids):continue
        differences=np.array([ours[i]['f2']-theirs[i]['f2'] for i in ids]);rng=np.random.default_rng(20261121)
        bootstrap=differences[rng.integers(0,len(ids),(10000,len(ids)))].mean(1)
        common=[i for i in ids if ours[i].get('surface_mm') is not None and theirs[i].get('surface_mm') is not None]
        comparisons[method]=dict(f2_difference=float(differences.mean()),f2_paired_bootstrap_95=np.quantile(bootstrap,[.025,.975]).tolist(),
            f2_wins=int((differences>0).sum()),f2_losses=int((differences<0).sum()),f2_ties=int((differences==0).sum()),
            distance_common_output_count=len(common),distance_wins=sum(ours[i]['surface_mm']<theirs[i]['surface_mm'] for i in common),
            scope='Paired by frozen object; F-score includes missing meshes as zero. No test-set model selection.')
    return dict(state=results['state'],objects=len(ids),methods=means,strata=strata,paired_comparisons=comparisons,
        source_protocol=str(root/'protocol.json'),source_results=str(p),reference_scope='Static observations, not robot acquisition; method inputs differ in depth access',
        manuscript_modified=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--no-compile',action='store_true');a=p.parse_args();root=a.root.resolve()
    data=collect(root);save(root/'summary.json',data)
    def number(value,peers,low=True):
        if value is None:return '/'
        defined=[x for x in peers if x is not None];label=f'{value:.3f}'
        return r'\textbf{'+label+'}' if abs(value-(min(defined) if low else max(defined)))<1e-8 else label
    text=r'''\documentclass[12pt,a4paper,landscape]{article}
\usepackage[margin=18mm]{geometry}
\usepackage{fontspec,xeCJK,booktabs,array}
\setmainfont{Times New Roman}\setsansfont{Times New Roman}
\setCJKmainfont{SimSun}\setCJKsansfont{SimSun}
\pagestyle{empty}\setlength{\parindent}{0pt}\setlength{\parskip}{8pt}
\renewcommand{\arraystretch}{1.15}
\begin{document}
{\Large\bfseries 正式五十对象：冻结方法后的重建测试}\par
预先保留的 30 个 YCB 对象与 20 个 Fusion360 对象，每对象 12 张原始 RGB-D 观测。对象名单不按重建成绩替换，失败保留。
'''
    means=data['methods'];rows=[]
    for method in NAMES:
        row=means[method];rows.append([NAMES[method],f"{row['scored']}/{row['total']}",f"{row['meshes']}/{row['total']}" if row['scored']==row['total'] else '/',
            number(row['surface_mm'],[x['surface_mm'] for x in means.values()]),number(row['f2'],[x['f2'] for x in means.values()],False),
            number(row['f5'],[x['f5'] for x in means.values()],False)])
    text+=table(['方法','已评分','有网格','距离 / mm ↓','F@2mm ↑','F@5mm ↑'],rows)
    text+='距离为双向平均表面误差；F@2mm、F@5mm 为相应距离内准确率与覆盖率的调和平均。无网格时 F 分数计 0；距离无法计算，均值与有网格数一起报告。评分程序错误另记，不能改记成方法失败。未完成用 / 表示。\n\n'
    text+='Ours：从原始 RGB-D 出发，由 Codex 测量并编写 Blender 部件程序，最多六个资产版本。VIGA：原始生成、验证、记忆及 Blender 工具流程，最多十轮。Procedura：官方 OpenSCAD 建模、细化与着色流程，最多四轮细化。三者使用同一账号模型 gpt-6-sol、medium。TSDF：独立传感器分割、相对位姿估计及深度融合。\n\n'
    text+='VIGA 和 Procedura 使用与 Ours 逐字节相同的十二张原始 RGB，并得到独立估计的尺度和相机位姿；不依赖 Ours 的重建输出。它们的原始建模工具不查询稠密深度，因此深度使用方式不同。预处理时间计入各方法成本，原生迭代上限分别保留，不能声称等计算量或把全部差异归因于 Agent。\n\n'
    text+='所有生成结束并冻结输出后才读取目标几何评分，只允许评测刚体对齐、不拟合尺寸。单次运行、失败不剔除，不根据正式测试成绩改方法或重抽资产。本文档只更新独立结果文件，原论文不改。\n'
    text+='\n\\newpage\n{\\Large\\bfseries 按来源分别统计}\\par\n'
    for group in ('YCB','Fusion360'):
        text+=group+'\n';means=data['strata'][group];rows=[]
        for method,row in means.items():
            rows.append([NAMES[method],f"{row['scored']}/{row['total']}",number(row['surface_mm'],[x['surface_mm'] for x in means.values()]),
                number(row['f2'],[x['f2'] for x in means.values()],False),number(row['f5'],[x['f5'] for x in means.values()],False)])
        text+=table(['方法','已评分','距离 / mm ↓','F@2mm ↑','F@5mm ↑'],rows)
    text+='原始逐对象结果、失败原因、实际成本及同对象配对统计保存在 JSON。上述实验只评固定照片建模；机器人探索过程、可见部件与人工复核、最终机制消融分别完成，不能用本表代替。\n\\end{document}\n'
    (root/'results.tex').write_text(text)
    destination=WORKSPACE/'demo_1118/active_reconstruction/report';destination.mkdir(parents=True,exist_ok=True)
    shutil.copy2(root/'results.tex',destination/'formal_50.tex');shutil.copy2(root/'summary.json',destination/'formal_50.json')
    if not a.no_compile:
        env=dict(os.environ,LD_LIBRARY_PATH=str(WORKSPACE/'omnisugar/envs/isaac/lib'),
            FONTCONFIG_FILE=str(WORKSPACE/'code/active_reconstruction_agent/experiments/uncalibrated_loop_v15/report_fontconfig.conf'),
            XDG_CACHE_HOME=str(WORKSPACE/'omnisugar/software/tex-cache'))
        with (root/'report_compile.log').open('w') as log:
            subprocess.run([str(WORKSPACE/'omnisugar/software/tectonic/tectonic'),str(root/'results.tex'),'--keep-logs'],env=env,stdout=log,stderr=log,check=True)
        shutil.copy2(root/'results.pdf',destination/'formal_50.pdf')
    print(json.dumps(dict(state=data['state'],methods=data['methods'])))


if __name__=='__main__':main()
