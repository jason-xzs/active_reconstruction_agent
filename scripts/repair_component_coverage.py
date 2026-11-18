"""One bounded coverage-aware correction; evaluator inventory never enters proposal."""
from _bootstrap import ROOT
import argparse,json,shutil,subprocess,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','prior','inventory','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    def run(script,tag,*args):
        with (a.output/(tag+'.log')).open('w') as f:
            subprocess.run([sys.executable,str(ROOT/'scripts'/script),*map(str,args)],stdout=f,stderr=subprocess.STDOUT,check=True)
    def group(proposal,name):
        run('replay_component_regions.py',name,'--asset',a.source/'estimated_tsdf',
            '--inputs',a.source/'sensor_inputs/inputs.json','--proposal',proposal,'--output',a.output/name)
        return Path(json.loads((a.output/name/'result.json').read_text())['asset'])
    prior=group(a.prior/'proposal.json','coverage_replay')
    package=prior.parent/'group_inputs_02'
    from group_observed_components import propose
    folder=a.output/'proposal';folder.mkdir()
    views=json.loads((package/'cameras.json').read_text())['views']
    records={i:r for i,r in enumerate(json.loads((package/'rgbd_calibration.json').read_text())['color_observations'])}
    propose(package,views,folder,records,crop_foreground=True,repair_packet=prior/'component_review')
    candidate=group(folder/'proposal.json','candidate')
    packet=a.output/'turntables'
    run('package_group_turntables.py','turntables','--partition',candidate,'--output',packet)
    review=a.output/'review';review.mkdir()
    for file in a.inventory.glob('photo_inventory*'):shutil.copy2(file,review/file.name)
    run('evaluate_semantic_parts.py','review','--inputs',package,'--partition',candidate,
        '--review-packet',packet,'--output',review,'--include-detail',
        '--protocol',ROOT/'configs/evaluation/semantic_parts_v2.json')
    (a.output/'result.json').write_text(json.dumps(dict(object=a.source.name,candidate=str(candidate),
        summary=json.loads((review/'summary.json').read_text()),
        scope='One development correction after diagnosis. Not an independent object or a one-factor ablation. Original mesh and photographs unchanged; no GT or evaluator inventory supplied to generator.'),indent=2))


if __name__=='__main__':main()
