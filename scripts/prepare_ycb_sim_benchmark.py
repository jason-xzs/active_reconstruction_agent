"""Download the predefined YCB split and retain immutable raw asset hashes."""
from _bootstrap import ROOT
import argparse,hashlib,json,tarfile,urllib.request
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/experiments/ycb_sim_v1.json');a=p.parse_args()
    config=json.loads(a.config.read_text());root=ROOT/'data/benchmarks/ycb_sim_v1';root.mkdir(parents=True,exist_ok=True)
    report=[]
    for name in config['development_ids']+config['reserved_test_ids']:
        url=f'https://ycb-benchmarks.s3.amazonaws.com/data/google/{name}_google_16k.tgz'
        destination=root/name
        if name in config['development_ids']:
            original=ROOT/'data/benchmarks/ycb_pilot'/name
            if not destination.exists():destination.symlink_to(original,target_is_directory=True)
            old=next(r for r in json.loads((original.parent/'download_report.json').read_text()) if r['id']==name)
            report.append(dict(old,split='development',raw_directory=str(destination)));continue
        archive=root/(name+'.tgz')
        try:
            if not archive.exists():
                with urllib.request.urlopen(url,timeout=60) as response,archive.with_suffix('.partial').open('wb') as stream:
                    total=0
                    while block:=response.read(1024*1024):
                        total+=len(block)
                        if total>100_000_000:raise ValueError('Unexpectedly large asset package')
                        stream.write(block)
                archive.with_suffix('.partial').rename(archive)
            with tarfile.open(archive) as tar:
                if any(m.issym() or m.islnk() or not (root/m.name).resolve().is_relative_to(root.resolve()) for m in tar.getmembers()):raise ValueError('Unsafe asset archive')
                tar.extractall(root,filter='data')
            row=dict(id=name,url=url,bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),status='downloaded',split='reserved_test',raw_directory=str(destination))
        except Exception as e:row=dict(id=name,url=url,status='failed',error=str(e),split='reserved_test')
        report.append(row);(root/'download_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(row),flush=True)
    (root/'protocol.json').write_text(json.dumps(config,indent=2));(root/'download_report.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
