"""Keep a terminal record and stop the owned process group on interruption."""
import json,os,signal,subprocess,time
from pathlib import Path


def run_recorded(command,output,log,env,cwd):
    output=Path(output);child=None;received=None;stop_time=None
    def record(name,data):
        path=output/name;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)
    def stop(signum,frame):
        nonlocal received,stop_time
        if received is None:received=signum;stop_time=time.monotonic()
        record('status.json',dict(state='interrupted',signal=received,workflow_verified=False,asset_quality_accepted=None))
        if child is not None and child.poll() is None:
            try:os.killpg(child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    previous={s:signal.getsignal(s) for s in (signal.SIGTERM,signal.SIGINT)}
    for s in previous:signal.signal(s,stop)
    try:
        if received is not None:return subprocess.CompletedProcess(command,128+received),received
        child=subprocess.Popen(command,stdout=log,stderr=log,env=env,cwd=cwd,start_new_session=True)
        record('process_launch.json',dict(pid=child.pid,process_group=child.pid,launcher_pid=os.getpid(),started_unix=time.time()))
        if received is not None:stop(received,None)
        while True:
            try:code=child.wait(timeout=.5);break
            except subprocess.TimeoutExpired:
                if received is not None and time.monotonic()-stop_time>20:
                    try:os.killpg(child.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
        record('process_terminal.json',dict(pid=child.pid,process_wait_completed=True,returncode=code,interruption_signal=received))
        return subprocess.CompletedProcess(command,code),received
    finally:
        for s,handler in previous.items():signal.signal(s,handler)
