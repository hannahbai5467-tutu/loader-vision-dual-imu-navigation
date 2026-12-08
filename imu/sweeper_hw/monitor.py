"""Desktop monitor for the independent articulated car. No target writes/reset/flash."""
import argparse
import ctypes
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading
import time

from .monitor_state import MonitorState, display_sample
from .f103_diagnostic import decode_snapshot
from .telemetry import Packet

ROOT = Path(__file__).resolve().parents[1]
LOCAL_ARCHIVE = ROOT/'captures/f103_radio_20261105/power_cycle_recovery/rx.jsonl'
ARCHIVE = LOCAL_ARCHIVE if LOCAL_ARCHIVE.exists() else ROOT/'validation/2026-11-05/f103_radio_20261105/power_cycle_recovery/rx.jsonl'


from .imu_logger import LegacyRecorder as Recorder
from .imu_session import ImuSession


class Hardware:
    def __init__(self, state, record, port):
        self.state,self.record,self.port=state,record,port
        self.stop = threading.Event()
        self.swd_enabled = threading.Event();self.swd_enabled.set()
        self.usb_enabled = threading.Event();self.usb_enabled.set()
        self.threads=[threading.Thread(target=self.serial_loop,daemon=True),threading.Thread(target=self.swd_loop,daemon=True)]

    def start(self):
        for t in self.threads:t.start()

    def serial_loop(self):
        import serial
        while not self.stop.is_set():
            if not self.usb_enabled.is_set():self.state.connection('usb',False,'接收已暂停');self.stop.wait(.2);continue
            port=serial.Serial(port=None,baudrate=9600,timeout=.1,exclusive=True,xonxoff=False,rtscts=False,dsrdtr=False)
            port.dtr=port.rts=False;port.port=self.port
            try:
                port.open();self.state.connection('usb',True)
                self.record.event('usb_connected',{'host_monotonic_s':time.monotonic(),'port':self.port})
                while not self.stop.is_set() and self.usb_enabled.is_set():
                    data=port.read(min(port.in_waiting or 1,4096))
                    if not data:continue
                    now=time.monotonic();self.record.bytes(data)
                    for row in self.state.usb_bytes(data,now):self.record.event('radio_sample',row)
            except (serial.SerialException,OSError) as e:
                self.state.connection('usb',False,str(e));self.stop.wait(2)
            finally:port.close();self.state.connection('usb',False)

    def swd_loop(self):
        from tools.f103_swd import load_reader
        lib=None;handle=None
        try:
            while not self.stop.is_set():
                if not self.swd_enabled.is_set():
                    if handle:lib.capture_close(handle);handle=None
                    self.state.connection('swd',False,'STM32 诊断已暂停');self.stop.wait(.2);continue
                try:
                    if lib is None:lib=load_reader()
                    if handle is None:
                        handle=lib.capture_open(b'33FF72064243323456261357')
                        if not handle:raise RuntimeError('ST-Link 未连接、被其他工具占用或目标未识别')
                    data=(ctypes.c_uint8*256)();rc=lib.capture_snapshot(handle,data)
                    if rc<0:raise RuntimeError('ST-Link 读取失败')
                    if rc==0:
                        with self.state.lock:self.state.swd['busy_reads']+=1
                    else:
                        decoded=decode_snapshot(bytes(data));now=time.monotonic()
                        self.state.diagnostic(decoded,now);self.state.connection('swd',True)
                        self.record.event('mcu_diagnostic',{'host_monotonic_s':now,'raw_snapshot_hex':bytes(data).hex(),**decoded})
                    self.stop.wait(.4)
                except (RuntimeError,OSError,ValueError) as e:
                    self.state.connection('swd',False,str(e))
                    if handle:lib.capture_close(handle);handle=None
                    self.stop.wait(2)
        finally:
            if handle:lib.capture_close(handle)

    def close(self):
        self.stop.set()
        for t in self.threads:t.join(timeout=5)
        return not any(t.is_alive() for t in self.threads)


def load_replay(path):
    from .imu_inputs import load_records
    result,quality=load_records(path)
    if quality['parse_errors']:raise ValueError('Replay parse errors: '+str(quality['parse_errors'][:3]))
    if not result:raise ValueError('回放文件没有有效无线数据')
    previous=None
    for row in result:
        stamp=row['host_received_monotonic_s']
        if stamp is None or not math.isfinite(stamp) or (previous is not None and stamp<previous):
            raise ValueError('回放接收时间顺序无效或缺失')
        previous=stamp
    return [display_sample(row) for row in result]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',default=None)
    p.add_argument('--offline',action='store_true',help='Never open serial or ST-Link; explicit recorded playback only')
    p.add_argument('--replay',type=Path,default=ARCHIVE)
    p.add_argument('--output',type=Path)
    p.add_argument('--screenshot',type=Path,help='Offline rendering check; capture only this application window')
    p.add_argument('--imu-config',type=Path,default=ROOT/'configs/imu_phase1.json')
    p.add_argument('--calibration',type=Path,default=ROOT/'config/imu_calibration.json')
    p.add_argument('--imu-log-root',type=Path,default=ROOT/'data/logs/imu')
    p.add_argument('--no-swd',action='store_true',help='Only USB RX; do not access ST-Link')
    p.add_argument('--headless',action='store_true',help='Receive/log without opening a GUI')
    p.add_argument('--seconds',type=float,default=0.,help='Headless duration; 0 until Ctrl+C')
    args=p.parse_args(argv)
    if not math.isfinite(args.seconds) or args.seconds<0:p.error('--seconds must be finite and nonnegative')
    if args.headless and args.offline:p.error('Use tools/replay_imu.py for headless offline replay')
    if args.screenshot and not args.offline:p.error('--screenshot requires --offline')
    if args.screenshot:
        from PIL import ImageGrab  # Rendering QA only; normal monitor needs no Pillow.
    import tkinter as tk
    from .monitor_view import MonitorView
    phase1=None if args.offline else ImuSession(ROOT,config_path=args.imu_config,calibration_path=args.calibration,log_root=args.imu_log_root)
    state=MonitorState(phase1=phase1);record=None;hardware=None
    folder=args.output or ROOT/'captures/monitor'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    if not args.offline:
        port=args.port or json.loads((ROOT/'configs/usb_radio_host.json').read_text())['rx']['path']
        record=Recorder(folder);record.event('session',{'created_utc':datetime.now(timezone.utc).isoformat(),'mode':'live; read-only','port':port})
        hardware=Hardware(state,record,port)
        if args.no_swd:hardware.swd_enabled.clear()
    if args.headless:
        started=time.monotonic();hardware.start()
        try:
            while args.seconds==0 or time.monotonic()-started<args.seconds:
                phase1.snapshot(time.monotonic());time.sleep(.1)
        except KeyboardInterrupt:pass
        finally:
            complete=hardware.close()
            if complete:record.close()
            phase1.close()
        print(json.dumps({'phase1':phase1.snapshot(time.monotonic()),'hardware_threads_closed':complete},ensure_ascii=False))
        return 0 if complete else 2
    root=tk.Tk()
    try:archive=load_replay(args.replay);archive_error=None
    except (OSError,ValueError,KeyError) as e:archive=[];archive_error=str(e)
    phase_config=json.loads(args.imu_config.read_text(encoding='utf-8-sig'))
    try:phase_calibration=json.loads(args.calibration.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):phase_calibration=None
    view=MonitorView(root,state,hardware,folder,archive,args.offline,archive_error,
                     phase_config=phase_config,phase_calibration=phase_calibration)
    root.after(100,root.lift)
    if hardware:hardware.start()
    if args.screenshot:
        root.attributes('-topmost',True)
        def screenshot():
            try:
                root.update_idletasks()
                x,y=root.winfo_rootx(),root.winfo_rooty();w,h=root.winfo_width(),root.winfo_height()
                args.screenshot.parent.mkdir(parents=True,exist_ok=True)
                ImageGrab.grab(bbox=(x,y,x+w,y+h),xdisplay=root.winfo_screen()).save(args.screenshot)
            finally:root.destroy()
        root.after(8000,screenshot)
    try:root.mainloop()
    finally:
        if hardware:
            complete=hardware.close()
            if complete:record.close()
        if phase1:phase1.close()
    if args.screenshot and not args.screenshot.exists():raise RuntimeError('Rendering screenshot was not created')
    return 0


if __name__=='__main__':raise SystemExit(main())
