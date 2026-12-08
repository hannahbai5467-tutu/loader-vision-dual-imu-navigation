"""Run the deployed real mission from the Raspberry Pi terminal."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from terminal_test import Client, Session

ROOT = Path(__file__).resolve().parent
PORT = 8770


def online():
    with socket.socket() as s:
        s.settimeout(.5)
        return s.connect_ex(('127.0.0.1', PORT)) == 0


def client_for_server():
    runtime = json.loads((ROOT/'runtime.json').read_text())
    if runtime['port'] != PORT:
        raise RuntimeError('runtime.json 的端口与导航服务不一致')
    return Client(f'http://127.0.0.1:{PORT}', runtime['key']), runtime['pid']


def idle(status):
    n = status['navigation']
    return (not status['mission']['active'] and n['phase'] in ('idle','stopped','arrived','failed','fault')
            and n['controller']['state'] in ('disconnected','ready'))


def wait_for(client, predicate, timeout, field):
    deadline = time.monotonic()+timeout
    detail = ''
    while time.monotonic()<deadline:
        status = client.request('status')
        if predicate(status):
            return status
        detail = field(status)
        time.sleep(.25)
    raise RuntimeError('等待超时：'+str(detail))


def ready_server():
    if online():
        client, pid = client_for_server()
        status = client.request('status')
        if not idle(status):
            raise RuntimeError('已有任务或控制器未空闲：'+status['navigation']['phase'])
        return client
    log = ROOT/'runs'/f'mission_server_{time.time_ns()}.log'
    with open(os.open(log,os.O_WRONLY|os.O_EXCL|os.O_CREAT,0o600),'w') as f:
        p = subprocess.Popen([sys.executable,'server.py','--host','127.0.0.1','--port',str(PORT)],
                             cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                             start_new_session=True)
    for _ in range(150):
        if p.poll() is not None:
            break
        if online():
            client, pid = client_for_server()
            if pid == p.pid:
                return client
        time.sleep(.1)
    raise RuntimeError('导航服务启动失败，请查看 '+str(log))


def run():
    client = ready_server()
    camera = wait_for(client,lambda s:s['control_ports'],15,lambda s:'等待 G431 串口')
    ports = [p['path'] for p in camera['control_ports']]
    if len(ports)!=1:
        raise RuntimeError('需要唯一的 G431 控制器，实际枚举为 '+str(ports))
    print('自动记录起点，请保持车辆静止、铲斗在测量姿态',flush=True)
    client.request('mode',{'mode':'real'})
    if camera['navigation']['controller']['state']!='ready':
        client.request('connect',{'port':ports[0]})
        wait_for(client,lambda s:s['navigation']['controller']['state']=='ready',15,
                 lambda s:s['navigation']['controller'])
    previous_round=camera['vision'].get('collection_start')
    client.request('mission',{})
    def planned(s):
        if not s['vision'].get('collection_requested') or s['vision'].get('collection_start')==previous_round:
            return False
        if s['navigation']['phase'] in ('failed','fault','stopped'):
            raise RuntimeError(s['navigation']['reason'])
        return s['navigation']['phase']=='planned'
    wait_for(client,planned,90,lambda s:s['navigation']['reason'])
    session = Session(client)
    done = False
    try:
        print('路径已就绪，开始实车全流程。Ctrl+C 停车。',flush=True)
        session.start()
        last = None
        while True:
            s = client.request('status')
            phase = s['mission']['state']
            if phase!=last:
                print(phase,flush=True)
                last = phase
            if phase=='DONE':
                done = True
                break
            if session.error or phase=='CANCELLED' or s['navigation']['phase'] in ('fault','failed','stopped'):
                raise RuntimeError(session.error or s['navigation']['reason'])
            time.sleep(.25)
    finally:
        if done:
            session.owns=False
        session.stop(explicit=not done)


if __name__=='__main__':
    try:
        # Single terminal owns preparation, the live heartbeat, and completion.
        import fcntl
        with (ROOT/'runs'/'.real_mission.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
    except KeyboardInterrupt:
        print('已中断')
        sys.exit(130)
    except Exception as e:
        sys.exit(str(e))
