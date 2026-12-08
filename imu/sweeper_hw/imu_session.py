"""Stage-1 orchestration. Only measured RX packets enter live state/logs."""
from __future__ import annotations
from collections import deque
from datetime import datetime,timezone
import copy
import json
import math
import shutil
import uuid
from pathlib import Path
import threading
import time
from .imu_inputs import normalise
from .imu_logger import ImuLogger
from .imu_state_estimator import ImuStateEstimator
from .imu_planar import reanchor

class ImuSession:
    def __init__(self,root,*,config_path=None,calibration_path=None,log_root=None,simulation=False):
        self.root=Path(root)
        self.config=json.loads(Path(config_path or self.root/'configs/imu_phase1.json').read_text(encoding='utf-8-sig'))
        self.calibration_path=Path(calibration_path or self.root/'config/imu_calibration.json')
        self.logger=ImuLogger(log_root or self.root/'data/logs/imu',self.config['logging'])
        self.lock=threading.RLock()
        self.simulation=bool(simulation)
        self.estimator=ImuStateEstimator(self.config,allow_synthetic=self.simulation)
        self.latest={};self.health={};self.arrivals={n:deque(maxlen=128) for n in ('front','rear')}
        self.history=deque(maxlen=1800)
        self.last_state_key=None
        self.connection_states={}
        self.current_boot=None
        self.reload_calibration()

    def reload_calibration(self):
        with self.lock:
            try:
                calibration=json.loads(self.calibration_path.read_text(encoding='utf-8-sig'))
                self.estimator.load_calibration(calibration)
                reason=self.estimator.calibration_error
            except (OSError,ValueError) as e:
                self.estimator.load_calibration(None)
                reason=str(e)
            self.last_state_key=None
            self.history.clear()
            self.logger.event('calibration_loaded' if reason is None else 'calibration_unavailable',
                              path=str(self.calibration_path),reason=reason)

    def capture_manual_reference(self,heading_deg,conditions_confirmed):
        if not conditions_confirmed:raise ValueError('请先确认车辆静止、水平且前后车架机械对齐')
        if not math.isfinite(heading_deg):raise ValueError('参考航向必须是有限角度')
        now=time.monotonic()
        with self.lock:
            if not self.estimator.connected:raise ValueError('USB RX未连接')
            if any(n not in self.latest or not 0<=now-self.latest[n]['host_received_monotonic_s']<=self.config['runtime']['stale_after_s'] for n in ('front','rear')):
                raise ValueError('需要两路新鲜IMU数据')
            samples=[r for rows in self.estimator.buffers.values() for r in rows]
            updated=reanchor(self.estimator.calibration,samples,heading_deg,now)
            directory=self.root/'data/calibration'/('reanchor_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:6])
            directory.mkdir(parents=True,exist_ok=False)
            reference=self.root/'config/imu_reference_pose.json'
            (directory/'reference_samples.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
            for path,value in [(self.calibration_path,updated),(reference,updated['manual_reference'])]:
                if path.exists():shutil.copy2(path,directory/('previous_'+path.name))
                temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
                temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');temp.replace(path)
            self.estimator.load_calibration(updated);self.history.clear();self.last_state_key=None
            self.logger.event('manual_reference_captured',heading_deg=heading_deg,boot_id=self.current_boot,report=str(directory))
            return '人工WORLD基准已保存：前后航向 %.1f°，机械铰接角0°；等待新配对数据。'%heading_deg

    def connection(self,kind,connected,error=None,now=None):
        with self.lock:
            changed=self.connection_states.get(kind)!=(connected,error)
            self.connection_states[kind]=(connected,error)
            if kind=='usb':self.estimator.connection(connected)
            if changed:self.logger.event('connection' if connected else 'disconnection',transport=kind,error=error)

    def packet(self,wire,now,accepted_row,classification):
        sample=normalise({'wire_hex':wire.hex(),'host_received_monotonic_s':now})
        sample.update(timestamp_utc=datetime.now(timezone.utc).isoformat(),accepted=accepted_row is not None,
                      classification=classification,sequence_gap=(accepted_row or {}).get('sequence_gap'),simulated=self.simulation)
        with self.lock:
            self.logger.raw(sample)
            if accepted_row is None:
                self.logger.event('packet_rejected',sensor_id=sample['sensor_id'],classification=classification)
                return
            name=sample['sensor']
            if self.current_boot is not None and self.current_boot!=sample['boot_id']:
                self.latest.clear();self.health.clear()
                for times in self.arrivals.values():times.clear()
                self.logger.event('mcu_boot_changed',boot_id=sample['boot_id'])
            self.current_boot=sample['boot_id']
            if self.health.get(name) is False:self.logger.event('sensor_recovered',sensor_id=sample['sensor_id'])
            if sample['sequence_gap']:
                self.logger.event('source_sequence_gap',sensor_id=sample['sensor_id'],count=sample['sequence_gap'],
                                  rf_loss_count=None,note='includes deliberate source decimation')
            self.latest[name]=sample;self.health[name]=True
            self.arrivals[name].append(now)
            self.estimator.update(sample)
            self.snapshot(now)

    def invalid_packet(self,wire,now):
        with self.lock:
            self.logger.raw({'timestamp_utc':datetime.now(timezone.utc).isoformat(),
                             'host_received_monotonic_s':now,'packet_valid':False,'crc_valid':False,
                             'accepted':False,'wire_hex':wire.hex(),'classification':'invalid_crc_or_format'})
            self.logger.event('invalid_packet',wire_hex=wire.hex(),reason='CRC_or_format')

    def snapshot(self,now):
        with self.lock:
            state=self.estimator.snapshot(now)
            for name,sample in self.latest.items():
                fresh=0<=now-sample['host_received_monotonic_s']<=self.config['runtime']['stale_after_s']
                if self.health.get(name) is True and not fresh:
                    self.health[name]=False
                    self.logger.event('sensor_interrupted',sensor_id=sample['sensor_id'],age_s=now-sample['host_received_monotonic_s'])
            state['data_origin']='synthetic_test_transport' if self.simulation else 'live_usb_telemetry'
            key=(state['timestamp_monotonic'],state['state_valid'],state['reason'],state['calibration_status'])
            if key!=self.last_state_key:
                self.logger.state(state);self.last_state_key=key
                if state['state_valid']:
                    self.history.append((state['timestamp_monotonic'],{
                        'front_yaw_deg':[math.degrees(state['front_yaw_world'])],
                        'rear_yaw_deg':[math.degrees(state['rear_yaw_world'])],
                        'articulation_deg':[math.degrees(state['articulation_angle'])],
                        'articulation_rate_deg_s':[math.degrees(state['articulation_rate'])],
                        'boot_id':self.estimator.boot_id}))
            rates={}
            for name,times in self.arrivals.items():
                recent=[t for t in times if now-t<=15]
                rates[name]=(len(recent)-1)/(recent[-1]-recent[0]) if len(recent)>1 and recent[-1]>recent[0] else None
            return copy.deepcopy({'state':state,'history':list(self.history),'receive_hz':rates,
                                  'logger':{'prefix':self.logger.prefix,**self.logger.metrics},
                                  'calibration_error':self.estimator.calibration_error})

    def close(self):
        self.logger.event('session_closed')
        return self.logger.close()
