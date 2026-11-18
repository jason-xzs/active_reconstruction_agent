"""Detached job supervisor; credentials are inherited in memory, never serialized."""
from __future__ import annotations

from _bootstrap import ROOT

import argparse
import getpass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import time
import tempfile
import uuid
import re
import shutil

DEFAULT_JOBS = ROOT / "outputs"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(job: Path, state: dict) -> None:
    temporary = job / "status.tmp"
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(job / "status.json")


def process_identity(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return fields[19] if fields[0] != "Z" else None  # Linux starttime, field 22
    except (FileNotFoundError, ProcessLookupError):
        return None


def start(jobs: Path, command: list[str], wait_key: bool = False, name: str = "cube", replace: bool = False, resume: bool = False) -> Path:
    jobs.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}", name):
        raise RuntimeError("Use a descriptive run name containing letters, digits, underscores or hyphens")
    job = jobs / name
    if job.exists():
        state_path = job / "status.json"
        old = json.loads(state_path.read_text()) if state_path.exists() else {}
        # If process identity is unavailable, refuse to overwrite an active
        # state rather than guessing that a sandbox-hidden worker has died.
        if ((old.get('process_start') and process_identity(old.get('pid',-1))==old['process_start'])
                or (old.get('state') in ('queued','running','waiting_key') and not old.get('process_start'))):
            raise RuntimeError("This named run is still active")
        if not replace and not resume:
            raise RuntimeError(f"outputs/{name} already exists; use --replace to replace it, or --name <meaningful-name>")
        if job.is_symlink():
            raise RuntimeError("Refusing to replace a symlink")
        if resume:
            if replace or not (job/'final.scad').is_file() or not any(Path(a).name=='resume_procedura_paint.py' for a in command):
                raise RuntimeError('Resume requires an existing Procedura final.scad and the paint-resume runner')
            attempts=jobs/'_control'/'attempts'/name
            attempts.mkdir(parents=True,exist_ok=True)
            backup=attempts/f'attempt_{len(list(attempts.iterdir()))+1:03d}'
            backup.mkdir()
            for filename in ('status.json','metadata.json','failure.json','source_manifest.json','source_snapshot.zip','preflight.json'):
                if (job/filename).exists():shutil.copy2(job/filename,backup/filename)
            (job/'failure.json').unlink(missing_ok=True)
        else:
            shutil.rmtree(job)
    elif resume:
        raise RuntimeError('No existing Procedura run to resume')
    job.mkdir(mode=0o700,exist_ok=resume)
    save(job, {"state": "queued", "created_at": now(), "job_dir": str(job)})
    # stdout/stderr and stdin are detached before this launcher returns. The
    # supervisor has no controlling TTY and ignores SIGHUP (nohup semantics).
    with (job / "run.log").open("ab", buffering=0) as log:
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "_supervise", str(job),
             *(["--wait-key"] if wait_key else []), "--", *command],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            start_new_session=True, close_fds=True,
        )
    latest = jobs / (".latest-" + uuid.uuid4().hex)
    latest.write_text(str(job) + "\n")
    latest.replace(jobs / "latest")
    watcher_env = {name: value for name, value in os.environ.items()
                   if name not in ("GPT6_ASTRA_API_KEY", "OPENAI_API_KEY")}
    with (job / "supervision.log").open("ab", buffering=0) as log:
        watcher = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("supervise_run.py")), "--job", str(job)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=watcher_env,
            start_new_session=True, close_fds=True,
        )
    (job / "supervisor.json").write_text(json.dumps({"pid": watcher.pid, "process_start": process_identity(watcher.pid)}) + "\n")
    print(f"后台任务已提交：{job.name}\n日志：{job / 'run.log'}\n状态：{job / 'status.json'}", flush=True)
    return job


def receive_key(job: Path, state: dict, stopped) -> str | None:
    """One-use local IPC; the secret stays in process memory, never on disk."""
    # Use /tmp to stay within AF_UNIX's pathname length limit. The private
    # directory and same-UID peer check restrict access to the current user.
    with tempfile.TemporaryDirectory(prefix="astra-key-", dir="/tmp") as tmp:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            address = str(Path(tmp) / "key.sock")
            server.bind(address)
            os.chmod(address, 0o600)
            server.listen(1)
            server.settimeout(0.25)
            state.update(state="waiting_key", key_socket=address)
            save(job, state)
            print("[job] waiting_key: use ./run.sh --key " + job.name, flush=True)
            while not stopped():
                try:
                    connection, _ = server.accept()
                except socket.timeout:
                    continue
                with connection:
                    _, uid, _ = struct.unpack("3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                    if uid != os.getuid():
                        continue
                    connection.settimeout(5.0)
                    try:
                        payload = bytearray()
                        while len(payload) <= 16384:
                            chunk = connection.recv(4096)
                            if not chunk:
                                break
                            payload.extend(chunk)
                        key = payload.decode("utf-8").strip()
                        if not key or len(payload) > 16384 or any(c in key for c in "\r\n\x00"):
                            connection.sendall(b"invalid")
                            continue
                        connection.sendall(b"accepted")
                        return key
                    except (OSError, UnicodeError):
                        continue
            return None


def provide_key(job: Path) -> None:
    state = json.loads((job / "status.json").read_text())
    if state["state"] != "waiting_key" or process_identity(state["pid"]) != state["process_start"]:
        raise RuntimeError("This job is not waiting for a key")
    # getpass only, never a command-line argument or a chat message.
    if not sys.stdin.isatty():
        raise RuntimeError("Run --key in your interactive terminal")
    key = getpass.getpass("AI2RobCoWork API key（隐藏输入）: ")
    if not key.strip():
        raise RuntimeError("Empty key")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(10.0)
        client.connect(state["key_socket"])
        client.sendall(key.encode("utf-8"))
        client.shutdown(socket.SHUT_WR)
        if client.recv(128) != b"accepted":
            raise RuntimeError("Key was not accepted")
    print("Key 已通过本机内存通道交给后台任务；未写入文件。可以关闭终端。")


def supervise(job: Path, command: list[str], wait_key: bool = False) -> int:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    stopped = False

    def request_stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    state = json.loads((job / "status.json").read_text())
    state.update(state="running", started_at=now(), pid=os.getpid(),
                 process_start=process_identity(os.getpid()))
    save(job, state)
    child = None
    try:
        if wait_key:
            key = receive_key(job, state, lambda: stopped)
            state.pop("key_socket", None)
            if key is None:
                state.update(state="stopped", finished_at=now())
                save(job, state)
                return 0
            os.environ["GPT6_ASTRA_API_KEY"] = key
            del key
            state.update(state="running", started_at=now())
            save(job, state)
        replacements = {"{job_results}": str(job), "{job_dir}": str(job)}
        command = [replacements.get(arg, arg) for arg in command]
        # Every Python API subprocess inherits one ledger, including preflight,
        # perception, actions, each VIGA cycle and local part-grounding tools.
        os.environ.setdefault('AGENT_BUDGET_FILE',str(job.parent/'_control/api_budget.json'))
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
        # Only the simulation child needs the credential after spawn.
        os.environ.pop("GPT6_ASTRA_API_KEY", None)
        state["child_pid"] = child.pid
        save(job, state)
        while child.poll() is None and not stopped:
            time.sleep(0.25)
        if stopped and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
        if stopped:
            # The shell/preflight parent can exit while Kit is still stuck in
            # teardown. Stop the whole dedicated job group before releasing
            # ownership; otherwise it holds deleted NFS logs and the GPU.
            try:os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:pass
        code = child.wait()
        state.update(state="stopped" if stopped else ("completed" if code == 0 else "failed"), exit_code=code)
    except Exception as exc:
        # Exception text can contain user inputs; store only the class.
        state.update(state="failed", error_type=type(exc).__name__)
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    state["finished_at"] = now()
    save(job, state)
    print(f"[job] {state['state']} exit_code={state.get('exit_code')}", flush=True)
    return 0


def resolve_job(jobs: Path, value: str) -> Path:
    from runtime.result_paths import resolve_result
    if value == "latest":
        marker=jobs/'latest'
        result=resolve_result(marker.resolve() if marker.is_symlink() else Path(marker.read_text().strip()),jobs)
    else:
        candidate = Path(value)
        result=candidate.resolve() if candidate.is_dir() else resolve_result(jobs / value,jobs)
    # Status/log operations need the complete original job, not a view export.
    if (result/'curated_manifest.json').is_file():
        history=json.loads((result/'curated_manifest.json').read_text())['full_history']
        original=(jobs.parent/history).resolve()
        if not original.is_relative_to((jobs.parent/'archive').resolve()):
            raise ValueError('Curated history escapes archive')
        if original.is_dir():result=original
    return result


def show_status(job: Path) -> None:
    state = json.loads((job / "status.json").read_text())
    if state["state"] in ("running", "waiting_key") and process_identity(state["pid"]) != state["process_start"]:
        state["state"] = "interrupted"  # e.g. SIGKILL or host restart; never claim success
    print(json.dumps(state, ensure_ascii=False, indent=2))
    print(f"日志：{job / 'run.log'}")
    if (job / "preflight.json").exists():
        preflight = json.loads((job / "preflight.json").read_text())
        print("API 启动检查：" + json.dumps(preflight, ensure_ascii=False))
    for metadata in [job / "metadata.json"] if (job / "metadata.json").exists() else []:
        meta = json.loads(metadata.read_text())
        print(f"产物：{metadata.parent}")
        if meta.get("framework") == "VIGA":
            print(f"框架：VIGA；API 有效返回={meta.get('agent_api_successes', '运行中')}；"
                  f"后处理={meta.get('postprocess_status', '无')}。几何精度请查看 metrics.json。")
            continue
        print(f"API 请求={meta.get('agent_calls', 0)}，有效返回={meta.get('agent_api_successes', '未记录')}，"
              f"失败={meta.get('agent_api_failures', '未记录')}，回退={meta.get('agent_fallbacks', '未记录')}")
    if state["state"] == "completed":
        print("completed 表示程序正常退出；抓取和重建质量请查看 metadata.json、metrics.json。")


def main() -> int:
    # Internal worker invocation does not pass the credential on the command line.
    if len(sys.argv) > 1 and sys.argv[1] == "_supervise":
        separator = sys.argv.index("--", 3)
        return supervise(Path(sys.argv[2]), sys.argv[separator + 1:], "--wait-key" in sys.argv[3:separator])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs-dir", type=Path, default=DEFAULT_JOBS)
    sub = parser.add_subparsers(dest="action", required=True)
    launch = sub.add_parser("start")
    launch.add_argument("--wait-key", action="store_true")
    launch.add_argument("--name", default="cube")
    launch.add_argument("--replace", action="store_true")
    launch.add_argument("--resume", action="store_true", help="Resume the approved Procedura paint stage, preserving geometry and earlier attempt evidence")
    launch.add_argument("command", nargs=argparse.REMAINDER)
    for name in ("status", "logs", "stop", "key", "retry"):
        p = sub.add_parser(name)
        p.add_argument("job", nargs="?", default="latest")
    args = parser.parse_args()
    jobs = args.jobs_dir.resolve()
    try:
        if args.action == "start":
            command = args.command[1:] if args.command[:1] == ["--"] else args.command
            if not command:
                parser.error("start requires a command")
            start(jobs, command, wait_key=args.wait_key, name=args.name, replace=args.replace, resume=args.resume)
            return 0
        job = resolve_job(jobs, args.job)
        if args.action == "status":
            show_status(job)
        elif args.action == "logs":
            os.execvp("tail", ["tail", "-n", "60", "-f", str(job / "run.log")])
        elif args.action == "key":
            provide_key(job)
        elif args.action == "retry":
            state = json.loads((job / "status.json").read_text())
            preflight = json.loads((job / "preflight.json").read_text())
            if (state["state"] != "running" or preflight.get("state") != "waiting_retry"
                    or process_identity(state["pid"]) != state["process_start"]):
                raise RuntimeError("Job is not waiting for a preflight retry")
            (job / "retry_preflight").touch(mode=0o600)
            print("已请求重新验证 API；沿用后台内存中的 key。")
        else:
            state = json.loads((job / "status.json").read_text())
            if state["state"] in ("running", "waiting_key") and process_identity(state["pid"]) == state["process_start"]:
                os.kill(state["pid"], signal.SIGTERM)
                print("已请求停止任务；请用 --status 检查退出状态。")
            else:
                print("任务未运行。")
        return 0
    except FileNotFoundError:
        print("未找到后台任务；请先运行 ./run.sh --object cube", file=sys.stderr)
        return 1
    except (RuntimeError, ConnectionError, TimeoutError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
