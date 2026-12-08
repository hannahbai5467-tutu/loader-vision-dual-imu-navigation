#!/home/admin/stone_env/bin/python
"""Browser preview for camera 0 and the two deployed vision models."""
import json
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from vision_runtime import LocalCameraVision

PAGE = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>装载车视觉预览</title><style>body{background:#14171b;color:#eee;font:16px sans-serif;margin:1rem}img{display:block;max-width:100%;height:auto}</style><h2>相机 0 · 装载车与石堆识别</h2><p id="status">正在启动相机和识别模型…</p><img id="view" alt="" hidden><script>
let previous=-1;
async function refresh(){const status=document.querySelector('#status'),view=document.querySelector('#view');try{const r=await fetch('/status',{cache:'no-store'});const s=await r.json();status.textContent='相机 '+s.camera+' · 模型 '+s.models+' · 已识别帧 '+(s.frame??'—')+' · 车辆 '+(s.loader_count??'—')+(s.stone_count?' · 已锁定有效石堆 '+s.stone_count:' · 正在寻找有效石堆世界坐标')+(s.error?' · '+s.error:'');if(s.ready && s.frame!==previous){const img=new Image();img.src='/frame.jpg?t='+Date.now();await img.decode();view.src=img.src;view.hidden=false;previous=s.frame}}catch(e){status.textContent='预览暂不可用：'+e.message}finally{setTimeout(refresh,1000)}}refresh();</script></html>'''.encode()

class Preview(BaseHTTPRequestHandler):
    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/':
            body,kind=PAGE,'text/html; charset=utf-8'
        elif path=='/status':
            s=vision.health()
            with vision.lock:
                s.update(frame=vision.payload.get('frame_id'), ready=vision.annotated_jpeg is not None)
            body,kind=json.dumps(s).encode(),'application/json'
        elif path=='/frame.jpg':
            with vision.lock:
                body=vision.annotated_jpeg
            if not body:
                self.send_error(503,'Waiting for first detection');return
            kind='image/jpeg'
        else:
            self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers()
        try:self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass
    def log_message(self,*args):pass

if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',8780),Preview) as httpd, tempfile.TemporaryDirectory(prefix='loader-preview-') as output:
        vision=LocalCameraVision(output)
        print('Vision preview: http://127.0.0.1:8780/   Ctrl+C to stop',flush=True)
        try:httpd.serve_forever()
        except KeyboardInterrupt:pass
        finally:vision.close()
