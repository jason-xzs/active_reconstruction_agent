"""Apply the existing pinned P3D rubric to this release's terminated outputs."""
from _bootstrap import ROOT
import argparse
import json
from pathlib import Path
import shutil

from evaluate_development_release import terminal
from evaluate_frozen_visual_judge import prepare,judge
from run_development_cohort import save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve();out=root/'visual10';out.mkdir(exist_ok=True)
    benchmark=out/'benchmark';benchmark.mkdir(exist_ok=True);rows=[]
    sources=ROOT/'experiments/uncalibrated_loop_v7/sources'
    for item in json.loads((root/'development10/cohort.json').read_text())['objects']:
        identity=item['id'];case=benchmark/identity;case.mkdir(exist_ok=True)
        source=root/'development10'/identity;baseline=root/'baseline10'/identity
        terminal(source/'release_evaluation_status.json')
        for name in ('viga','procedura'):terminal(baseline/(name+'_status.json'))
        shutil.copy2(source/'source_selection.json',case/'source_selection.json')
        target=case/'offline_evaluation';target.mkdir(exist_ok=True);methods=[]
        for method,path in [('codex',source/'evaluation/offline_evaluation/codex_aligned.ply'),
                            ('viga',baseline/'viga_evaluation/offline_evaluation/viga_aligned.ply'),
                            ('procedura',baseline/'procedura_evaluation/offline_evaluation/procedura_aligned.ply')]:
            if path.is_file():
                link=target/(method+'_aligned.ply')
                if not link.exists():link.symlink_to(path)
                methods.append(method)
        row=dict(object=identity,state='running',methods=methods,missing_methods=sorted(set(('codex','viga','procedura'))-set(methods)))
        save(out/(identity+'_status.json'),row)
        try:
            if not methods:raise ValueError('No frozen aligned output to judge')
            packet=out/identity;packet.mkdir(exist_ok=True)
            manifest=prepare(benchmark,packet,sources,[identity],methods)
            judge(manifest,packet,sources)
            row.update(state='completed',results=json.loads((packet/'results.json').read_text()))
        except Exception as error:row.update(state='failed',error=f'{type(error).__name__}: {error}')
        save(out/(identity+'_status.json'),row);rows.append(row);save(out/'status.json',dict(state='running',objects=rows))
        print(json.dumps({k:v for k,v in row.items() if k!='results'}),flush=True)
    save(out/'status.json',dict(state='completed',objects=rows,GT_only_after_generation=True,
        labels=['P3D J-Geo','P3D J-Sem','P3D J-Aes'],clay_render_not_colour_fidelity=True,human_review=False))


if __name__=='__main__':main()
