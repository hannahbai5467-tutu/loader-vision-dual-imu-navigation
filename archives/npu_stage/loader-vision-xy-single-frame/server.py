"""Manual-goal simulation and real loader navigation web test entry."""
from __future__ import annotations
import argparse,json,os,secrets,signal,threading,time
from datetime import datetime,timezone
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
from core import Engine
from system_health import start_health
from localization.heading_reference import HeadingReferenceView
from vision_runtime import CameraVision
from mission import MissionRuntime
from web_runtime import Receipts, StatusCache, collect_for_plan
ROOT=Path(__file__).resolve().parent

def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--host',default='0.0.0.0');parser.add_argument('--port',type=int,default=8770)
    parser.add_argument('--no-camera',action='store_true',help='Software test only; never a substitute for real vision')
    parser.add_argument('--vision-xy',action='store_true',help='Use camera-only WORLD position and dual IMU headings for this run')
    args=parser.parse_args(argv)
    if args.vision_xy and args.no_camera:
        parser.error('--vision-xy requires the camera')
    settings=json.loads((ROOT/'config/live.json').read_text(encoding='utf-8'))
    settings['vision_xy_only']=args.vision_xy
    output=ROOT/'runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');output.mkdir(parents=True)
    health_recorder=start_health(output, ROOT)
    vision=CameraVision(output,enabled=not args.no_camera)
    health_recorder.vision_pid=getattr(vision.process, "pid", None)
    engine=Engine(vision,None,settings,output/'navigation')
    heading_reference=HeadingReferenceView(settings['imu_max_age_s'])
    mission=MissionRuntime(engine,json.loads((ROOT/'config/work_mission.json').read_text(encoding='utf-8')))
    token=secrets.token_urlsafe(24)
    instance=secrets.token_hex(8)
    receipts=Receipts()
    ports=[]
    scanned=0.
    def collect():
        nonlocal ports,scanned
        if time.monotonic()-scanned>=3.:
            import serial.tools.list_ports
            ports=[{'path':p.device,'name':p.description,'vid':p.vid,'pid':p.pid}
                   for p in serial.tools.list_ports.comports() if p.vid==0x0483 and p.pid==0x5740]
            scanned=time.monotonic()
        return {'navigation':engine.snapshot(),'vision':vision.health(),'imu':engine.imu.snapshot(),
                'control_ports':ports,'mission':mission.snapshot(),'heading_reference':heading_reference.snapshot()}
    class Handler(BaseHTTPRequestHandler):
        def auth(self):
            query=parse_qs(urlsplit(self.path).query)
            supplied=self.headers.get('X-Control-Key') or query.get('key',[''])[0]
            return secrets.compare_digest(supplied,token)
        def json(self,status,value):
            body=json.dumps(value,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/':
                body=(ROOT/'page.html').read_bytes();self.send_response(200)
                self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(body)))
                self.send_header('Referrer-Policy','no-referrer');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body);return
            if not self.auth():self.json(403,{'error':'请使用启动时提供的带key地址打开页面'});return
            if path=='/api/status':
                sampled,duration,body=cache.entry
                if body is None:
                    self.json(503,{'error':'正在等待状态采集'});return
                self.send_response(200)
                self.send_header('Content-Type','application/json; charset=utf-8')
                self.send_header('Content-Length',str(len(body)))
                self.send_header('Cache-Control','no-store')
                self.send_header('X-Sample-Age-Ms',str(round(1000*(time.monotonic()-sampled))))
                self.send_header('X-Collect-Ms',str(round(1000*duration)))
                self.send_header('X-Service-Instance',instance)
                self.end_headers();self.wfile.write(body);return
            if path=='/api/receipt':
                self.json(200,receipts.lookup(parse_qs(urlsplit(self.path).query).get('id',[''])[0]));return
            if path=='/stream':
                raw=parse_qs(urlsplit(self.path).query).get('raw',['0'])[0]=='1'
                self.send_response(200);self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame');self.send_header('Cache-Control','no-store');self.end_headers()
                try:
                    last=None
                    delay=.35
                    while not engine.stop_event.wait(delay):
                        jpeg=vision.jpeg(raw)
                        delay=.35
                        if jpeg and jpeg!=last:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+b'\r\n\r\n'+jpeg+b'\r\n');self.wfile.flush()
                            last=jpeg
                            delay=max(.35,len(jpeg)/(120*1024))
                except (OSError,ConnectionError):pass
                return
            self.json(404,{'error':'not found'})
        def do_POST(self):
            if not self.auth():self.json(403,{'error':'unauthorized'});return
            origin=self.headers.get('Origin')
            if origin and urlsplit(origin).netloc!=self.headers.get('Host'):self.json(403,{'error':'origin rejected'});return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<=length<=8192:raise ValueError('请求过大')
                body=json.loads(self.rfile.read(length) or b'{}');action=urlsplit(self.path).path
                if action in ('/api/goal','/api/stone-goal','/api/mission','/api/start','/api/manual-stage'):
                    def dispatch():
                        with engine.lock:
                            if 'expected_epoch' in body and body['expected_epoch']!=engine.epoch:
                                raise ValueError('任务已改变，请核对最新状态后再操作')
                            if action=='/api/start':mission.start()
                            elif action=='/api/manual-stage':mission.select_stage(body.get('stage'))
                            else:
                                collect_for_plan(engine,mission,action.rsplit('/',1)[1],body)
                                mission.reset_scene()
                    key=self.headers.get('X-Request-Id')
                    if key is None:dispatch()
                    else:
                        result=receipts.execute(key,action,body,dispatch)
                        self.json(400 if result['state']=='failed' else 200,result);return
                elif action=='/api/pulse':engine.pulse()
                elif action=='/api/mode':
                    with engine.lock:
                        if engine.phase=='collecting':
                            vision.collection_start.value=0.
                            engine.localization.cancel_acquisition()
                        mission.cancel('mode changed');engine.select_mode(body['mode']);mission.reset_scene()
                elif action=='/api/localization/reference':engine.localization.request_reference(body.get('stationary_confirmed'))
                elif action=='/api/stop':
                    with engine.lock:
                        if engine.phase=='collecting':
                            vision.collection_start.value=0.
                            engine.localization.cancel_acquisition()
                        mission.cancel('页面停车');engine.stop('页面停车')
                elif action=='/api/record':vision.record(body['record'])
                elif action=='/api/connect':
                    import serial.tools.list_ports
                    choices={p.device for p in serial.tools.list_ports.comports() if p.vid==0x0483 and p.pid==0x5740}
                    if body['port'] not in choices:raise ValueError('请选择实际枚举到的G431 USB串口')
                    engine.driver.connect(body['port'])
                else:raise ValueError('未知动作')
                self.json(200,{'ok':True})
            except Exception as e:self.json(400,{'error':str(e)})
        def log_message(self,*args):pass
    httpd=ThreadingHTTPServer((args.host,args.port),Handler)
    address={'port':args.port,'key':token,'url':'http://127.0.0.1:'+str(args.port)+'/?key='+token,'pid':os.getpid()}
    private=ROOT/'runtime.json';private.write_text(json.dumps(address));private.chmod(0o600)
    print(json.dumps(address),flush=True)
    def terminate(*_):threading.Thread(target=httpd.shutdown,daemon=True).start()
    signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGINT,terminate)
    heading_reference.start()
    cache=StatusCache(collect)
    try:httpd.serve_forever(poll_interval=.2)
    finally:
        cache.close()
        heading_reference.close()
        try:
            mission.close();engine.close();vision.close();httpd.server_close()
        finally:
            health_recorder.close()
    return 0

if __name__=='__main__':raise SystemExit(main())
