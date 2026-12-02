"""Import a predeclared source-only expansion, without reconstruction-based selection."""
from _bootstrap import ROOT
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def select(output):
    if output.exists():
        raise ValueError('Selection already frozen; use its existing manifest')
    old = json.loads((ROOT / 'experiments/uncalibrated_loop_v16/asset_library/inventory.json').read_text())
    exposed = {r['identity'] for r in old['objects']}
    index = (ROOT / 'experiments/uncalibrated_loop_v17/ycb_source_index.html').read_text()
    names = sorted(set(re.findall(r'([0-9]{3}_[a-z0-9_]+)_google_16k\.tgz', index)))
    # The deformable chain and sponge are outside the current rigid simulation task.
    ycb = [x for x in names if 'ycb_' + x not in exposed and x not in ('059_chain', '026_sponge')]
    prefixes = {x.removeprefix('fusion_').split('_')[0] for x in exposed if x.startswith('fusion_')}
    candidates = []
    rejected = []
    for source in sorted((ROOT / 'data/benchmarks/fusion360_pilot/metadata').glob('*/assembly.json')):
        name = source.parent.name
        family = name.split('_')[0]
        properties = json.loads(source.read_text())['properties']
        count = properties['body_count']
        box = properties['bounding_box']
        edges = [box['max_point'][k] - box['min_point'][k] for k in 'xyz']
        if family in prefixes or not 4 <= count <= 20:
            continue
        if min(edges) <= 0 or min(edges) / max(edges) * 160 < 6:
            rejected.append(dict(id=name, reason='minimum normalized bounding-box thickness below 6 mm'))
            continue
        prefixes.add(family)
        candidates.append(dict(id=name, split='candidate_unexposed', body_count=count,
            normalized_bbox_mm=[v/max(edges)*160 for v in edges],
            source_json_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        if len(candidates) == 40:
            break
    if len(candidates) < 40:
        raise ValueError('Insufficient distinct eligible CAD designs')
    plan = dict(name='Source-only expansion v17', original_unique_objects=len(exposed),
        exposed_or_not_audited_ids=sorted(exposed), ycb_ids=ycb,
        fusion_objects=candidates, rejected_before_generation=rejected,
        selection_rule='All previously unimported available YCB Google 16k scans except chain/sponge; first 40 lexical Fusion360 shard04 families with 4..20 bodies and normalized minimum bbox >=6 mm, excluding previous design families.',
        selection_uses_reconstruction_results=False, target_development_count=10,
        target_test_count=50, formal_test_ready=False,
        normalization='160 mm longest bounding-box edge; mass 0.15 kg; controlled simulation assumptions, not native object sizes.',
        test_policy='Freeze test identities and hashes after source import/physics checks, before reconstruction. Keep model failures in denominators. No outcome-based replacement.',
        source_urls=['https://ycb-benchmarks.s3.amazonaws.com/index.html',
            'https://github.com/AutodeskAILab/Fusion360GalleryDataset'])
    save(output, plan)
    print(json.dumps(dict(ycb_new=len(ycb), fusion_new=len(candidates), manifest=str(output))))


def download_ycb(plan, root):
    root.mkdir(parents=True, exist_ok=True)
    def one(name):
        url=f'https://ycb-benchmarks.s3.amazonaws.com/data/google/{name}_google_16k.tgz'
        archive=root/(name+'.tgz')
        try:
            if not archive.exists():
                temporary=archive.with_suffix('.partial')
                with urllib.request.urlopen(url, timeout=90) as response, temporary.open('wb') as stream:
                    size=0
                    while block := response.read(1024*1024):
                        size += len(block)
                        if size > 100_000_000:
                            raise ValueError('Unexpected package size')
                        stream.write(block)
                temporary.replace(archive)
            with tarfile.open(archive) as tar:
                if any(m.issym() or m.islnk() or not (root/m.name).resolve().is_relative_to(root.resolve()) for m in tar.getmembers()):
                    raise ValueError('Unsafe archive member')
                tar.extractall(root, filter='data')
            if not (root/name/'google_16k/textured.obj').is_file():
                raise ValueError('Missing official textured mesh')
            return dict(id=name,url=url,status='downloaded',bytes=archive.stat().st_size,
                sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),split='candidate_unexposed')
        except Exception as error:
            return dict(id=name,url=url,status='failed',error=str(error),split='candidate_unexposed')
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(one, name) for name in plan['ycb_ids']]
        for job in as_completed(jobs):
            row=job.result();rows.append(row);save(root/'download_report.json', sorted(rows,key=lambda r:r['id']))
            print(json.dumps({k:v for k,v in row.items() if k not in ('url','sha256')}),flush=True)
    save(root/'protocol.json',dict(name=plan['name'],formal_test_ready=False,selection_uses_reconstruction_results=False))
    subprocess.run([sys.executable,str(ROOT/'scripts/prepare_ycb_pilot.py'),'--root',str(root)],check=True)


def extract_fusion(plan, root):
    root.mkdir(parents=True, exist_ok=True)
    old=ROOT/'data/benchmarks/fusion360_pilot'
    save(root/'selection.json',dict(objects=plan['fusion_objects'],formal_test=False,
        selection_rule=plan['selection_rule']))
    shutil.copy2(old/'LICENSE.md',root/'LICENSE.md')
    targets=[]
    for item in plan['fusion_objects']:
        target=root/'metadata'/item['id'];target.mkdir(parents=True,exist_ok=True)
        shutil.copy2(old/'metadata'/item['id']/'assembly.json',target/'assembly.json')
        targets.append(item['id']+'/*.obj')
    listing=root/'extract_list.txt';listing.write_text('\n'.join(targets)+'\n')
    seven=ROOT.parents[1]/'omnisugar/software/7zip-local/7zz'
    archive=old/'a1.0.0_04.7z'
    save(root/'source.json',dict(url='https://fusion-360-gallery-dataset.s3-us-west-2.amazonaws.com/assembly/a1.0.0/a1.0.0_04.7z',
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),license=str(root/'LICENSE.md')))
    subprocess.run([str(seven),'x',str(archive),'-o'+str(root/'metadata'),'-i@'+str(listing),'-y'],check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/prepare_fusion360_pilot.py'),'--dataset-root',str(root)],check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['select','ycb','fusion'])
    p.add_argument('--plan',type=Path,required=True)
    a=p.parse_args()
    if a.stage=='select':
        select(a.plan.resolve());return
    plan=json.loads(a.plan.read_text())
    if a.stage=='ycb':download_ycb(plan,ROOT/'data/benchmarks/ycb_expansion_v17')
    else:extract_fusion(plan,ROOT/'data/benchmarks/fusion360_expansion_v17')


if __name__=='__main__':main()
