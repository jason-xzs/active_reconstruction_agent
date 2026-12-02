"""Record job termination and reap owned descendants, including new CLI sessions."""
import json,os,signal,subprocess,time,uuid
from pathlib import Path
import psutil


OWNER_ENV='HARNESS_RUN_OWNERS'


def owned_processes(owner):
    """An inherited unique marker survives reparenting; never match by name."""
    found=[]
    for process in psutil.process_iter():
        try:
            if owner in process.environ().get(OWNER_ENV,'').split(',') and process.status()!=psutil.STATUS_ZOMBIE:
                found.append(process)
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    return found


def stop_owned(owner,timeout=10):
    processes=owned_processes(owner);records=[]
    for process in processes:
        try:
            records.append(dict(pid=process.pid,created_unix=process.create_time(),name=process.name()))
            process.terminate()  # psutil checks PID identity before signalling.
        except psutil.NoSuchProcess:pass
    _,alive=psutil.wait_procs(processes,timeout=timeout)
    for process in alive:
        try:
            if process.status()!=psutil.STATUS_ZOMBIE:process.kill()
        except psutil.NoSuchProcess:pass
    psutil.wait_procs(alive,timeout=2)
    return records


def reconciled_state(job,reported=None):
    """A waited terminal process takes precedence over stale nested status."""
    path=Path(job)/'process_terminal.json'
    if path.exists():
        record=json.loads(path.read_text())
        if record.get('process_wait_completed'):
            if record.get('interruption_signal') or record.get('returncode',0)<0:return 'interrupted'
            if record.get('returncode')!=0:return 'failed'
            # A coordinator may exit cleanly after pausing dispatch because the
            # provider is unavailable. Process success is not task completion.
            return 'stopped' if reported=='running' else reported or 'completed'
    return reported


def run_recorded(command,output,log,env,cwd):
    output=Path(output);child=None;received=None;owner=uuid.uuid4().hex
    child_env=dict(env);child_env[OWNER_ENV]=','.join(filter(None,[env.get(OWNER_ENV,''),owner]))
    def record(name,data):
        path=output/name;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)
    def stop(signum,frame):
        nonlocal received
        if received is None:received=signum
        record('status.json',dict(state='interrupted',signal=received,workflow_verified=False,asset_quality_accepted=None))
    previous={s:signal.getsignal(s) for s in (signal.SIGTERM,signal.SIGINT)}
    for s in previous:signal.signal(s,stop)
    try:
        if received is not None:return subprocess.CompletedProcess(command,128+received),received
        child=subprocess.Popen(command,stdout=log,stderr=log,env=child_env,cwd=cwd,start_new_session=True)
        record('process_launch.json',dict(pid=child.pid,process_group=child.pid,launcher_pid=os.getpid(),started_unix=time.time(),owner_id=owner))
        cleaned=[]
        while True:
            if received is not None:
                cleaned=stop_owned(owner);code=child.wait(timeout=5);break
            try:code=child.wait(timeout=.5);break
            except subprocess.TimeoutExpired:pass
        cleaned+=stop_owned(owner)
        record('process_terminal.json',dict(pid=child.pid,process_wait_completed=True,returncode=code,interruption_signal=received,
            owned_descendants_stopped=cleaned,owned_processes_remaining=[p.pid for p in owned_processes(owner)]))
        return subprocess.CompletedProcess(command,code),received
    finally:
        for s,handler in previous.items():signal.signal(s,handler)
