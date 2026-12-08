#!/usr/bin/env python3
"""Portable terminal client for the existing navigation server (stdlib only).
Default/status/watch are read-only. shell requires explicit commands to move.
"""
import argparse
import json
import shlex
import threading
import time
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError

ROOT=Path(__file__).resolve().parent

class Client:
    def __init__(self,base,key):self.base=base.rstrip('/');self.key=key
    def request(self,action,body=None):
        data=None if body is None else json.dumps(body).encode()
        req=Request(self.base+'/api/'+action,data=data,headers={'X-Control-Key':self.key,'Content-Type':'application/json'})
        try:
            with urlopen(req,timeout=2.) as response:return json.load(response)
        except HTTPError as exc:
            try:message=json.load(exc).get('error',str(exc))
            except (ValueError,AttributeError):message=str(exc)
            raise RuntimeError(message) from exc

def summary(data):
    n=data.get('navigation',{});m=data.get('mission',{});loc=n.get('localization',{});v=data.get('vision',{})
    return dict(mode=n.get('mode'),phase=n.get('phase'),reason=n.get('reason'),pose=n.get('pose'),
        mission=m.get('state'),manual_stage=m.get('manual_stage'),mission_reason=m.get('reason'),return_goal=m.get('return_goal'),controller=n.get('controller',{}).get('state'),
        localization=loc.get('lifecycle'),position_source=loc.get('navigation_position_source'),
        imu_valid=data.get('imu',{}).get('data_valid',data.get('imu',{}).get('state_valid')),
        pose_valid=data.get('imu',{}).get('state_valid'),vision_age_s=v.get('localization_age_s'),
        ports=[p.get('path') for p in data.get('control_ports',[])])

class Session:
    def __init__(self,client):
        self.client=client;self.owns=False;self.halt=threading.Event();self.thread=None;self.error=None
    def start(self):
        if self.owns:raise ValueError('本终端任务已启动；请先 stop')
        self.client.request('start',{})
        self.keep_heartbeat()

    def select_stage(self, stage):
        if self.halt.is_set() and self.owns:
            self.stop()
        try:
            self.client.request('manual-stage', {'stage':stage})
        except Exception:
            self.stop(explicit=True)
            raise
        if not self.owns:
            self.keep_heartbeat()

    def keep_heartbeat(self):
        self.owns=True;self.halt.clear();self.error=None
        self.thread=threading.Thread(target=self.heartbeat,daemon=True);self.thread.start()
    def heartbeat(self):
        while not self.halt.wait(.2):
            try:self.client.request('pulse',{})
            except Exception as exc:
                self.error=str(exc);self.halt.set()
                try:self.client.request('stop',{})
                except Exception:pass
                return
    def stop(self,explicit=False):
        self.halt.set()
        if self.thread:self.thread.join(timeout=2.5)
        if self.owns or explicit:
            try:self.client.request('stop',{})
            finally:self.owns=False

HELP='''status / ports       查看状态、控制器端口（只读）
real / simulation    选择原程序模式
connect <端口>        连接实际枚举的G431控制器并回中
plan                 规划石堆作业，第二目标为本次启动位置
1                    导航到本轮目标，抵达停车
2                    下降卸载3秒 → 前进1秒 → 高位装载3秒
3                    返回本轮出发位置并停车
4                    高位卸载，完成后停车
执行中输入其他编号并回车可切换任务。
start                启动已规划任务并维持原程序心跳
stop                 停车并取消任务
reference stationary 确认车已物理静止后建立ESKF基准（需已填标定配置）
quit                 退出；若本终端启动过任务，发送停车
help                 显示帮助'''

def shell(client):
    session=Session(client);print(HELP,flush=True)
    try:
        while True:
            try:
                if session.error:print('心跳失败，已尝试停车：'+session.error,flush=True);session.error=None
                parts=shlex.split(input('loader> '))
                if not parts:continue
                cmd=parts[0]
                if cmd in ('quit','exit'):break
                if cmd=='help':print(HELP);continue
                if cmd in ('status','ports'):
                    data=client.request('status');print(json.dumps(data.get('control_ports',[]) if cmd=='ports' else summary(data),ensure_ascii=False,indent=2));continue
                if cmd=='stop':session.stop(explicit=True)
                elif len(parts)==1 and cmd in ('1','2','3','4'):session.select_stage(int(cmd))
                elif cmd=='start':session.start()
                elif cmd in ('real','simulation'):
                    session.stop();client.request('mode',{'mode':cmd})
                elif cmd=='connect' and len(parts)==2:client.request('connect',{'port':parts[1]})
                elif cmd=='plan':
                    session.stop();client.request('mission',{})
                elif parts==['reference','stationary']:client.request('localization/reference',{'stationary_confirmed':True})
                else:raise ValueError('未知命令，输入 help')
                print('OK',flush=True)
            except (EOFError,KeyboardInterrupt):break
            except Exception as exc:print('错误：'+str(exc),flush=True)
    finally:
        try:session.stop()
        except Exception as exc:print('停车请求未确认：'+str(exc)+'；原通信看门狗仍生效',flush=True)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',nargs='?',default='status',choices=('status','watch','shell','serve'))
    p.add_argument('--runtime',type=Path,default=ROOT/'runtime.json',help='同一导航服务生成的runtime.json')
    p.add_argument('--url',help='例如 http://127.0.0.1:8770；默认读取runtime端口')
    p.add_argument('--seconds',type=float,default=10.)
    p.add_argument('--output',type=Path,help='watch输出JSONL（新建，不覆盖）')
    p.add_argument('--no-camera',action='store_true',help='仅serve离线检查时使用')
    a=p.parse_args(argv)
    if a.command=='serve':
        from server import main as serve
        return serve(['--host','127.0.0.1']+(['--no-camera'] if a.no_camera else []))
    try:
        runtime=json.loads(a.runtime.read_text(encoding='utf-8'))
        client=Client(a.url or 'http://127.0.0.1:'+str(runtime['port']),runtime['key'])
        if a.command=='shell':shell(client);return 0
        if a.command=='status':print(json.dumps(summary(client.request('status')),ensure_ascii=False,indent=2));return 0
        if not 0<a.seconds<86400:raise ValueError('--seconds必须在0到86400之间')
        log=None
        try:
            if a.output:log=a.output.open('x',encoding='utf-8')
            end=time.monotonic()+a.seconds
            while time.monotonic()<end:
                data=client.request('status');print(json.dumps(summary(data),ensure_ascii=False),flush=True)
                if log:log.write(json.dumps({'time':time.time(),'status':data},ensure_ascii=False)+'\n');log.flush()
                time.sleep(.5)
        finally:
            if log:log.close()
        return 0
    except KeyboardInterrupt:return 130
    except Exception as exc:print('错误：'+str(exc));return 1

if __name__=='__main__':raise SystemExit(main())
