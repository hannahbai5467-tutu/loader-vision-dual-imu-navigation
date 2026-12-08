"""Pi SPI receiver: python -m localization.receiver --gpiochip 0 --log raw.jsonl.
Run only one owner of this radio. Supplies every validated A6 packet, not headings.
"""
import argparse
from contextlib import nullcontext
import json
import threading
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
from .raw_stream import PacketBroker
from .spi_radio import Radio,gpio_inventory,select_gpiochip

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8766)
    p.add_argument('--gpiochip',type=int);p.add_argument('--log',help='Optional new raw JSONL recording')
    a=p.parse_args(argv)
    import lgpio,spidev,fcntl
    broker=PacketBroker();stop=threading.Event();radio=spi=handle=None;claimed=False
    lock=open('/tmp/imu-nrf24-spi0.0.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                query=parse_qs(urlsplit(self.path).query)
                if urlsplit(self.path).path!='/api/raw':self.send_error(404);return
                after=int(query.get('after',['0'])[0]);body=json.dumps(broker.batch(after)).encode()
                self.send_response(200);self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except (ValueError,KeyError):self.send_error(400)
        def log_message(self,*args):pass
    httpd=ThreadingHTTPServer((a.host,a.port),Handler)
    thread=threading.Thread(target=httpd.serve_forever,daemon=True);thread.start()
    try:
        chip=select_gpiochip(gpio_inventory(lgpio),a.gpiochip);handle=lgpio.gpiochip_open(chip)
        lgpio.gpio_claim_output(handle,25,0);claimed=True
        spi=spidev.SpiDev();spi.open(0,0);spi.max_speed_hz=1000000;spi.mode=0
        radio=Radio(spi,lambda value:lgpio.gpio_write(handle,25,value))
        print(json.dumps(radio.configure(60,bytes.fromhex('3443101001'),'2m','fixed32')),flush=True)
        with (open(a.log,'x',encoding='utf-8',buffering=1) if a.log else nullcontext()) as log:
            radio.ce(1)
            while not stop.is_set():
                payload=radio.read_payload()
                if payload is None:stop.wait(.001);continue
                stamp=time.monotonic()
                valid=broker.publish(payload,stamp)
                if log:
                    log.write(json.dumps(dict(wire_hex=payload.hex(),host_received_monotonic_s=stamp,valid=valid,session=broker.session))+'\n')
    except KeyboardInterrupt:pass
    finally:
        if radio:radio.stop()
        if spi:spi.close()
        if claimed:lgpio.gpio_free(handle,25)
        if handle is not None:lgpio.gpiochip_close(handle)
        httpd.shutdown();httpd.server_close();lock.close()
    return 0

if __name__=='__main__':raise SystemExit(main())
