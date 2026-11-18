"""Read saved-account allowance through the installed official Codex CLI."""
import argparse,datetime,json,selectors,shutil,subprocess,time
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();binary=shutil.which('codex')
    if not binary:raise RuntimeError('Codex CLI is not on PATH')
    process=subprocess.Popen([binary,'app-server','--listen','stdio://'],stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    try:
        def send(value):process.stdin.write(json.dumps(value)+'\n');process.stdin.flush()
        send(dict(id=1,method='initialize',params=dict(clientInfo=dict(name='reconstruction_usage_audit',version='1.0'),capabilities=dict(experimentalApi=True))))
        selector=selectors.DefaultSelector();selector.register(process.stdout,selectors.EVENT_READ)
        deadline=time.monotonic()+40;result=None
        while time.monotonic()<deadline:
            if not selector.select(timeout=1):continue
            line=process.stdout.readline()
            if not line:break
            try:row=json.loads(line)
            except ValueError:continue
            if row.get('id')==1:
                if 'error' in row:raise RuntimeError(row['error'])
                send(dict(method='initialized'))
                send(dict(id=2,method='account/rateLimits/read',params=dict(excludeResetCreditDetails=True)))
            if row.get('id')==2:
                if 'error' in row:raise RuntimeError(row['error'])
                result=row['result'];break
        if result is None:raise RuntimeError('Account allowance read timed out')
        report=dict(queried_at_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            source='Official Codex account/rateLimits/read; no model request or credential export',
            ordinary_usage_allowed=result.get('ordinaryUsageAllowed'),rate_limits=result.get('rateLimits'),
            limits_by_id=result.get('rateLimitsByLimitId'))
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2))
        print(json.dumps(report))
    finally:
        process.terminate()
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:process.kill();process.wait()


if __name__=='__main__':main()
