"""Controlled part diagnostic: identical image labels with original/joint geometry."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
from run_development_cohort import save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--release',type=Path,required=True)
    p.add_argument('--joint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);release=a.release.resolve();joint=a.joint.resolve()
    effective={x['object']:x for x in json.loads((release/'effective10.json').read_text())['objects']}
    ids=['ycb_035_power_drill','ycb_051_large_clamp','ycb_037_scissors'];rows=[]
    save(out/'protocol.json',dict(objects=ids,variants=['original','joint'],
        selection='First authored image-region grouping in each original run, selected before any new review.',
        frozen_semantic_hypotheses=True,new_generator_or_SAM_calls=0,GT_online=False,formal_test=False,
        hypothesis='Improved multi-view geometry may improve ownership when the original image masks are held fixed.'))
    env=dict(os.environ,LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
    def run(command,log):
        with log.open('w') as f:subprocess.run(list(map(str,command)),stdout=f,stderr=f,env=env,check=True)
    for identity in ids:
        workspace=Path(effective[identity]['run'])/'unknown_workspace'
        source=next(p for p in sorted(workspace.glob('asset_*')) if (p/'part_masks').is_dir())
        for variant in ['original','joint']:
            case=out/identity/variant;case.mkdir(parents=True)
            row=dict(object=identity,variant=variant,state='running',frozen_groups=str(source));rows.append(row)
            save(out/'status.json',dict(state='running',objects=rows,total=6))
            try:
                asset=source if variant=='original' else joint/identity/'joint_geometry/estimated_tsdf'
                if not (asset/'candidate.ply').is_file():raise ValueError('Missing declared replay geometry')
                package=case/'inputs'
                run([sys.executable,ROOT/'scripts/prepare_estimated_pose_package.py','--asset',asset,
                    '--native-inputs',workspace/'inputs.json','--output',package],case/'inputs.log')
                part=case/'partition'
                run([sys.executable,ROOT/'scripts/group_observed_components.py','--inputs',package,'--mesh',asset/'candidate.ply',
                    '--reuse-masks-from',source,'--allow-changed-estimated-poses','--output',part],case/'group.log')
                for path in asset.iterdir():
                    if path.is_file() and (path.name in ('report.json','candidate.ply','processed_depths.npz') or path.name.startswith('input_')):
                        shutil.copy2(path,part/path.name)
                run(['/share/personal/xiangzishang/omnisugar/software/blender-4.5.3-linux-x64/blender','-b','-t','4','--python-exit-code','3',
                    '--python',ROOT/'scripts/blender_unknown_asset.py','--','--directory',part,'--partition'],case/'blender.log')
                data=json.loads((part/'partition.json').read_text())
                row.update(state='completed',partition=str(part),assigned_faces=data['assigned_faces'],unresolved_faces=data['unresolved_faces'],
                    observed_faces=data['observed_faces'],unresolved_reasons=data['unresolved_reasons'],source_geometry_sha256=hashlib.sha256((asset/'candidate.ply').read_bytes()).hexdigest())
            except Exception as error:row.update(state='failed',error=type(error).__name__+': '+str(error))
            save(case/'status.json',row)
    save(out/'status.json',dict(state='completed',objects=rows,total=6,all_failures_retained=True,model_calls=0))


if __name__=='__main__':main()
