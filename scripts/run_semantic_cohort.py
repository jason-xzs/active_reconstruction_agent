"""Extend the frozen visible-unit diagnostic to new objects, retaining failures.

Generation and review have separate contexts. Every method uses the same
photo-only inventory. Historical authored baselines retain their original
model/version and phase status; this is not a matched-model ranking.
"""
from _bootstrap import ROOT
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--objects', nargs='+', default=['drill', 'clamp'])
    p.add_argument('--methods',nargs='+',choices=['ours_regions','ours_sam','viga','procedura'],default=['ours_regions','ours_sam','viga','procedura'])
    p.add_argument('--inventory-source',type=Path,help='Reuse completed photo-only inventories after an interrupted cohort; image hashes are revalidated')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    from group_observed_components import propose
    protocol = ROOT / 'configs/evaluation/semantic_parts_v2.json'
    results = []

    def run(script, log, *args):
        cmd = [sys.executable, str(ROOT / 'scripts' / script), *map(str, args)]
        with log.open('w') as stream:
            subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)

    for name in a.objects:
        case = a.output / name
        case.mkdir()
        source = a.source / name
        package = case / 'observations'
        run('prepare_estimated_pose_package.py', case / 'package.log',
            '--asset', source / 'estimated_tsdf', '--native-inputs', source / 'sensor_inputs/inputs.json',
            '--output', package)
        inventory = case / 'inventory'
        if a.inventory_source:
            previous=a.inventory_source/name/'inventory'
            if (previous/'photo_inventory.json').exists():
                inventory.mkdir()
                for file in previous.glob('photo_inventory*'):
                    shutil.copy2(file,inventory/file.name)
        # Required prediction arguments are intentionally nonexistent: inventory-only
        # must finish before any candidate is prepared or seen by this request.
        run('evaluate_semantic_parts.py', case / 'inventory.log', '--inputs', package,
            '--partition', case / 'not_created', '--review-packet', case / 'not_created',
            '--output', inventory, '--inventory-only', '--protocol', protocol)
        proposal_dir = case / 'proposal'
        proposal_dir.mkdir()
        views = json.loads((package / 'cameras.json').read_text())['views']
        records = {i:r for i,r in enumerate(json.loads((package / 'rgbd_calibration.json').read_text())['color_observations'])}
        if any(method.startswith('ours') for method in a.methods):
            propose(package, views, proposal_dir, records, crop_foreground=True)
        for method in a.methods:
            job = case / method
            job.mkdir()
            row = dict(object=name, method=method, status='running', job=str(job))
            results.append(row)
            (a.output / 'runs.json').write_text(json.dumps(results, indent=2))
            try:
                if method.startswith('ours'):
                    proposal = json.loads((proposal_dir / 'proposal.json').read_text())
                    if method == 'ours_sam':
                        for part in proposal['parts']:
                            for view in part['views']:
                                view['include_polygons_xy_1000'] = []
                                view['exclude_polygons_xy_1000'] = []
                    (job / 'proposal.json').write_text(json.dumps(proposal, indent=2))
                    run('replay_component_regions.py', job / 'build.log',
                        '--asset', source / 'estimated_tsdf', '--inputs', source / 'sensor_inputs/inputs.json',
                        '--proposal', job / 'proposal.json', '--output', job / 'build')
                    partition = Path(json.loads((job / 'build/result.json').read_text())['asset'])
                    row.update(generator_model='gpt-6-sol', generation_status='completed',
                               same_geometry_as= str(source / 'estimated_tsdf/candidate.ply'))
                else:
                    partition = job / 'partition'
                    run('prepare_authored_part_diagnostic.py', job / 'build.log',
                        '--source', source / method, '--kind', method,
                        '--inputs', source / method / 'inputs', '--output', partition)
                    old = json.loads((source / method / 'metadata.json').read_text())
                    row.update(generator_model=old['model'], generation_status=old['episode_status'])
                packet = job / 'turntables'
                run('package_group_turntables.py', job / 'turntables.log',
                    '--partition', partition, '--output', packet)
                review = job / 'review'
                review.mkdir()
                for file in inventory.glob('photo_inventory*'):
                    shutil.copy2(file, review / file.name)
                run('evaluate_semantic_parts.py', job / 'review.log', '--inputs', package,
                    '--partition', partition, '--review-packet', packet, '--output', review,
                    '--include-detail', '--protocol', protocol)
                row.update(status='completed', partition=str(partition),
                           summary=json.loads((review / 'summary.json').read_text()))
            except Exception as error:
                row.update(status='failed', error=str(error))
            (a.output / 'runs.json').write_text(json.dumps(results, indent=2))
            print(json.dumps({k:v for k,v in row.items() if k!='summary'}), flush=True)
    (a.output / 'status.json').write_text(json.dumps(dict(
        state='completed' if all(r['status']=='completed' for r in results) else 'partial_failure',
        scope='Multi-object development diagnostic; historical baseline generations, current common judge. Not a matched-model ranking.'), indent=2))


if __name__ == '__main__':
    main()
