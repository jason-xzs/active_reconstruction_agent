"""Resume checksum-verified package downloads, then restore the persistent backend."""
from _bootstrap import ROOT
import argparse,concurrent.futures,hashlib,json,os,shutil,subprocess,sys,threading
from pathlib import Path
from project_paths import WORKSPACE


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);cache=a.cache.resolve();cache.mkdir(parents=True,exist_ok=True)
    source=WORKSPACE/'code/active_reconstruction_agent/experiments/uncalibrated_loop_v11/bundlesdf_native_environment.json';rows=json.loads(source.read_text())['conda_packages'];results=[];lock=threading.Lock()
    def sha(path):
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''):digest.update(block)
        return digest.hexdigest()
    def download(row):
        dist=f"{row['name']}-{row['version']}-{row['build']}";expected=row['sha256']
        try:
            for extension in ('.conda','.tar.bz2'):
                dest=cache/(dist+extension);existing=Path('/root/miniforge/pkgs')/dest.name
                if dest.exists() and sha(dest)==expected:return dict(package=dist,path=str(dest),state='completed',sha256=expected,cached=True)
                if existing.exists() and sha(existing)==expected:
                    shutil.copy2(existing,dest);return dict(package=dist,path=str(dest),state='completed',sha256=expected,cached=True)
            for extension in ('.conda','.tar.bz2'):
                dest=cache/(dist+extension);partial=dest.with_suffix(dest.suffix+'.partial');url=row['channel'].rstrip('/')+'/'+dest.name
                for attempt in range(4):
                    if partial.exists() and sha(partial)==expected:
                        partial.replace(dest);return dict(package=dist,path=str(dest),state='completed',sha256=expected,cached=False)
                    # Large CUDA packages were repeatedly truncated near 128MB.
                    # Resume the retained bytes; never restart the whole file
                    # after every network failure, and verify the original hash.
                    with (out/(dist+extension+'.log')).open('a') as log:
                        rc=subprocess.call(['curl','--fail','--location','--continue-at','-',
                            '--connect-timeout','15','--max-time','300','--output',str(partial),url],stdout=log,stderr=log)
                    if partial.exists() and sha(partial)==expected:
                        partial.replace(dest);return dict(package=dist,path=str(dest),state='completed',sha256=expected,cached=False)
                    if rc in (22,33):break  # Missing file or unsupported range.
            return dict(package=dist,state='failed',reason='Download failed or original SHA256 differs; package was not installed')
        except Exception as exc:return dict(package=dist,state='failed',reason=type(exc).__name__+': '+str(exc))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(download,row) for row in rows]
        for future in concurrent.futures.as_completed(futures):
            result=future.result()
            results.append(result)
            temp=out/'status.tmp';temp.write_text(json.dumps(dict(state='downloading',completed=sum(r['state']=='completed' for r in results),total=len(rows),packages=results),indent=2));temp.replace(out/'status.json')
    failures=[r for r in results if r['state']!='completed']
    if failures:
        (out/'status.json').write_text(json.dumps(dict(state='failed',packages=results,failures=failures,completed_packages_reusable=True),indent=2));raise SystemExit(1)
    # Conda's explicit package cache lookup does not decode %21 in x264's
    # version. These absolute paths contain no whitespace; retain literal '!'.
    explicit=out/'explicit_local_packages.txt';explicit.write_text('@EXPLICIT\n'+'\n'.join('file://'+Path(r['path']).as_posix() for r in results)+'\n')
    (out/'status.json').write_text(json.dumps(dict(state='restoring',completed=len(results),total=len(rows),all_original_sha256_verified=True,packages=results),indent=2))
    result=subprocess.call([sys.executable,str(ROOT/'scripts/restore_bundlesdf_runtime.py'),'--output',str(out/'native_build'),'--runtime',str(a.runtime),'--offline-lock',str(explicit)])
    (out/'status.json').write_text(json.dumps(dict(state='native_library_ready' if result==0 else 'build_failed',exit_code=result,all_original_sha256_verified=True,packages=results),indent=2))
    if result:raise SystemExit(result)


if __name__=='__main__':main()
