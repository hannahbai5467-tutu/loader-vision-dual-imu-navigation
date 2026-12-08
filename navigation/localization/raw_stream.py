"""Loss-visible, cursor-based full-rate raw packet transport. No motion IO."""
from collections import deque
import json
import threading
import time
import uuid
from urllib.request import urlopen
from .imu_adapter import decode_radio


class PacketBroker:
    def __init__(self, capacity=8192):
        self.rows=deque(maxlen=capacity);self.cursor=0;self.session=uuid.uuid4().hex
        self.lock=threading.Lock();self.bad_packets=0

    def publish(self,payload,received_monotonic_s=None):
        stamp=time.monotonic() if received_monotonic_s is None else received_monotonic_s
        try:decode_radio(payload,stamp)
        except ValueError:
            with self.lock:self.bad_packets+=1
            return False
        with self.lock:
            self.cursor+=1;self.rows.append({'cursor':self.cursor,'payload_hex':payload.hex(),'received_monotonic_s':stamp})
        return True

    def batch(self,after=0,limit=512):
        with self.lock:
            oldest=self.rows[0]['cursor'] if self.rows else self.cursor+1
            return dict(session=self.session,clock='receiver_monotonic',origin='live_spi_telemetry',
                oldest_cursor=oldest,latest_cursor=self.cursor,overflow=after<oldest-1,
                bad_packets=self.bad_packets,packets=[dict(r) for r in self.rows if r['cursor']>after][:min(512,limit)])


class RawBatchClient:
    def __init__(self,url,on_packet,on_discontinuity,receiver_to_local_offset_s):
        if receiver_to_local_offset_s is None:raise ValueError('Receiver/local clock mapping required (0 only on same host)')
        self.url=url;self.on_packet=on_packet;self.on_discontinuity=on_discontinuity
        self.offset=float(receiver_to_local_offset_s);self.cursor=0;self.session=None;self.error=None
        self.count=0;self.started=time.monotonic();self.stop_event=threading.Event()
        self.thread=None

    def consume(self,batch):
        if batch.get('origin')!='live_spi_telemetry' or batch.get('clock')!='receiver_monotonic':raise ValueError('Unknown raw source/timebase')
        if self.session is not None and batch['session']!=self.session:
            self.session=batch['session'];self.cursor=0;self.on_discontinuity('receiver session changed');return
        self.session=batch['session']
        if batch['overflow']:
            self.cursor=batch['oldest_cursor']-1;self.on_discontinuity('raw packet buffer overflow')
        for row in batch['packets']:
            if row['cursor']<=self.cursor:continue
            if row['cursor']!=self.cursor+1:raise ValueError('Non-contiguous raw batch')
            packet=decode_radio(bytes.fromhex(row['payload_hex']),row['received_monotonic_s']+self.offset)
            self.on_packet(packet);self.cursor=row['cursor'];self.count+=1

    def start(self):
        self.thread=threading.Thread(target=self.run,daemon=True,name='continuous raw IMU');self.thread.start()

    def run(self):
        while not self.stop_event.is_set():
            try:
                with urlopen(self.url+('?after=' if '?' not in self.url else '&after=')+str(self.cursor),timeout=1.) as response:
                    batch=json.load(response)
                self.consume(batch);self.error=None
                if len(batch['packets'])<512:self.stop_event.wait(.02)
            except Exception as exc:
                self.error=str(exc);self.stop_event.wait(.2)

    def close(self):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=2)

    def status(self):return dict(packets=self.count,cursor=self.cursor,session=self.session,error=self.error,
                                 receive_hz=self.count/max(.001,time.monotonic()-self.started))
