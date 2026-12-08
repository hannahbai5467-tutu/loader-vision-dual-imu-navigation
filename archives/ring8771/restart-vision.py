"""Manually restart the loopback 8771 navigation server on the Raspberry Pi."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent


def runtime():
    return json.loads((ROOT / 'runtime.json').read_text())


def navigation(cfg):
    req = Request('http://127.0.0.1:8771/api/status', headers={'X-Control-Key': cfg['key']})
    with urlopen(req, timeout=4) as response:
        return json.load(response)['navigation']


def restart():
    if (ROOT / 'runtime.json').exists():
        old = runtime()
        proc = Path('/proc') / str(int(old['pid']))
        if proc.exists():
            args = (proc / 'cmdline').read_bytes().split(b'\0')
            if (proc / 'cwd').resolve() != ROOT or not {b'server.py', b'8771', b'--vision-xy'} <= set(args):
                raise SystemExit('运行记录与当前进程不符，请核对 8771 服务。')
            with open_pid(old['pid']) as handle:
                nav = navigation(old)
                if (nav['phase'] not in {'planned','stopped','idle','done','completed','arrived','fault','failed'}
                        or nav['controller']['state'] not in {'ready','disconnected','fault'}
                        or any(nav['axes']) or any(nav['command'])):
                    raise SystemExit('请先在网页停车并取消使能，再执行重启。')
                signal.pidfd_send_signal(handle.fileno(), signal.SIGTERM)
                import select
                if not select.select([handle], [], [], 20)[0]:
                    raise SystemExit('旧服务尚未退出。')
    log = ROOT / 'runs' / 'restart-8771.log'
    with log.open('ab') as out:
        child = subprocess.Popen(['bash', str(ROOT/'start-vision.sh')], cwd=ROOT,
                                 stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)
    for _ in range(100):
        if child.poll() is not None:
            raise SystemExit(f'启动失败，请查看 {log}')
        try:
            cfg = runtime()
            if cfg['pid'] == child.pid and navigation(cfg):
                print(f"8771 已启动。网页地址（本机转发端口按实际替换）\n{cfg['url']}")
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(.25)
    raise SystemExit(f'尚未收到新版服务的响应，请查看 {log}')


def open_pid(pid):
    return os.fdopen(os.pidfd_open(pid), 'rb', buffering=0)


if __name__ == '__main__':
    restart()
