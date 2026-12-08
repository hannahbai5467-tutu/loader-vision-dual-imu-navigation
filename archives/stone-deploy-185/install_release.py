import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile


root = Path.home() / "projects/loader-vision-xy-single-frame"
python = Path.home() / "stone_env/bin/python"
files = ("core.py", "stone_task.py", "scoop_model.json", "scoop_feasibility.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status():
    key = json.loads((root / "runtime.json").read_text())["key"]
    req = urllib.request.Request("http://127.0.0.1:8771/api/status", headers={"X-Control-Key": key})
    with urllib.request.urlopen(req, timeout=5) as response:
        return json.load(response)


def ensure_idle():
    j = status()
    n = j["navigation"]
    if (n["phase"] not in ("planned", "idle", "arrived", "stopped", "done", "fault")
            or j["mission"].get("authorized") or any(n["axes"]) or any(n["command"])
            or n["controller"]["state"] not in ("ready", "disconnected", "fault")):
        raise RuntimeError("当前任务仍在运行，暂缓切换版本")
    return n.get("output")


def atomic_copy(src, dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        shutil.copy2(src, tmp)
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def stage(folder):
    with zipfile.ZipFile(Path(sys.argv[1])) as z:
        manifest = json.loads(z.read("manifest.json"))
        for name, expected in manifest["baseline"].items():
            if digest(root/name) != expected:
                raise RuntimeError("版本不符 " + name)
        for p in root.iterdir():
            if p.name in ("runs", "backups", "__pycache__", "runtime.json"):
                continue
            if p.name in files:
                shutil.copy2(p, folder/p.name)
            else:
                (folder/p.name).symlink_to(p, target_is_directory=p.is_dir())
        subprocess.run(["patch", "--batch", "-p0"], input=z.read("changes.diff"), cwd=folder, check=True)
        for name in ("scoop_model.json", "scoop_feasibility.py", "check_release.py"):
            (folder/name).write_bytes(z.read(name))
    for name in files:
        if digest(folder/name) != manifest["result"][name]:
            raise RuntimeError("校验失败 " + name)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join([str(folder), str(folder/"tests"), "/usr/lib/python3/dist-packages"]))
    subprocess.run([python, "check_release.py"], cwd=folder, env=env, check=True)
    return manifest


def serve(env, args, backup, tag):
    log = backup / (tag + ".log")
    with os.fdopen(os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "ab") as stream:
        return subprocess.Popen(args, env=env, cwd=root, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=stream, start_new_session=True)


def install(folder, manifest):
    pid = int(sys.argv[2])
    proc = Path("/proc")/str(pid)
    args = [os.fsdecode(v) for v in (proc/"cmdline").read_bytes().split(b"\0") if v]
    if (proc/"cwd").resolve() != root or "server.py" not in args or "8771" not in args:
        raise RuntimeError("导航进程已变化")
    env = dict(os.fsdecode(v).split("=", 1) for v in (proc/"environ").read_bytes().split(b"\0") if v)
    backup = root/"backups"/time.strftime("before_parking_185_%Y%m%d_%H%M%S")
    backup.mkdir(parents=True, mode=0o700)
    for name in files:
        shutil.copy2(root/name, backup/name)
    old_run = ensure_idle()
    print("BACKUP", backup, flush=True)
    os.kill(pid, signal.SIGTERM)
    end = time.monotonic() + 25
    while proc.exists() and (proc/"stat").read_text().split()[2] != "Z":
        if time.monotonic() >= end:
            raise RuntimeError("原进程仍在，部署文件尚未替换")
        time.sleep(.2)
    child = None
    try:
        for name in files:
            atomic_copy(folder/name, root/name)
        child = serve(env, args, backup, "updated")
        end = time.monotonic() + 95
        while time.monotonic() < end:
            if child.poll() is not None:
                raise RuntimeError("新进程退出")
            try:
                n = status()["navigation"]
                log_dir = Path(n["output"])
                health = log_dir/"timing.jsonl"
                if (str(log_dir) != old_run and health.exists()
                        and any('"system_health"' in line for line in health.open())):
                    for name in files:
                        if digest(root/name) != manifest["result"][name]:
                            raise RuntimeError("运行文件校验失败")
                    print("LIVE_OK", child.pid, n["phase"], log_dir, "system_health", flush=True)
                    return
            except (OSError, KeyError, ValueError):
                pass
            time.sleep(1)
        raise RuntimeError("新服务或健康日志验证超时")
    except Exception:
        if child and child.poll() is None:
            child.terminate()
            child.wait(timeout=20)
        for name in files:
            atomic_copy(backup/name, root/name)
        restored = serve(env, args, backup, "rollback")
        print("ROLLBACK_PID", restored.pid, flush=True)
        raise


with tempfile.TemporaryDirectory(prefix="stone-185-") as tmp:
    staged = Path(tmp)
    manifest = stage(staged)
    if len(sys.argv) > 2:
        install(staged, manifest)
