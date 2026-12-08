"""Localization lifecycle, independent of existing navigation stop/recovery FSM."""
from collections import deque
from dataclasses import asdict
import json
import math
import threading
import time
import numpy as np
from .contracts import VisualObservation
from .eskf import DualImuESKF
from .provider import WorldPositionProvider
from .time_alignment import SourceClock
from .raw_stream import RawBatchClient
from loader_selector import LoaderSelector


def visual_observation(vision,marker_offset_m,wall_now,mono_now,selector=None,polygon=None,world_headings=None):
    if vision.get('status')!='running' or vision.get('world_units')!='m':raise ValueError('WORLD visual data unavailable')
    candidates=[x for x in vision.get('loaders',[]) if x.get('position',{}).get('valid')]
    loader=(selector or LoaderSelector()).select(candidates,vision.get('capture_epoch',0.),polygon)
    if world_headings is None:
        heading=loader.get('frame_heading',{})
        if not heading.get('valid'):
            from vision.frame_heading import estimate_frame_heading
            heading=estimate_frame_heading(loader.get('keypoints',[]))
        if not heading.get('valid'):raise ValueError('Visual front/rear headings unavailable')
        rear=float(heading['rear_heading_rad']);front=float(heading['front_heading_rad'])
    else:
        front,rear=world_headings
    xy=np.asarray(loader['position']['ground_xy_m'],float)-marker_offset_m*np.array([math.cos(rear),math.sin(rear)])
    capture=float(vision['capture_epoch'])-wall_now+mono_now
    if not np.isfinite(np.r_[xy,rear,front,capture]).all() or capture>mono_now:raise ValueError('Invalid visual timestamp/pose')
    return VisualObservation(capture,mono_now,(float(xy[0]),float(xy[1]),0.),front,rear,str(vision['capture_epoch']))


class LocalizationRuntime(WorldPositionProvider):
    def __init__(self,path,vision,settings,output=None):
        super().__init__();self.loader_selector=LoaderSelector();self.lifecycle='WAITING_CONFIG';self.vision_feed=vision;self.settings=settings
        self.raw=None;self.clock=None;self.samples=deque(maxlen=8192);self.observations=deque(maxlen=512)
        self.last_frame=None;self.reason=None;self.pending_initialization=False;self.last_zupt=None
        self.stop_event=threading.Event();self.worker=None;self.output=output;self.event_log=None
        self.config=json.loads(path.read_text(encoding='utf-8'))
        if output:
            output.mkdir(parents=True,exist_ok=True);self.event_log=(output/'localization.jsonl').open('a',encoding='utf-8',buffering=1)
        try:
            self.configure()
        except (ValueError,KeyError,TypeError) as exc:self.reason=str(exc)

    def configure(self):
        if not self.config.get('enabled'):raise ValueError('Localization not enabled; measured parameters remain unfilled')
        self.clock=SourceClock(self.config['mcu_to_host_clock_mapping']['offset_s'])
        source=self.config['raw_source']
        self.raw=RawBatchClient(source['url'],self.receive,self.discontinuity,source['receiver_to_local_offset_s'])
        self.attach_backend(DualImuESKF());self.transition('WAITING_RAW','waiting for continuous dual IMU packets')

    def transition(self,state,reason):
        if self.lifecycle!=state:
            self.lifecycle=state
            if self.event_log:self.event_log.write(json.dumps(dict(time=time.monotonic(),state=state,reason=reason),ensure_ascii=False)+'\n')
        self.reason=reason

    def start(self):
        if self.raw is None:return
        self.raw.start()
        self.worker=threading.Thread(target=self.run,daemon=True,name='localization lifecycle');self.worker.start()

    def discontinuity(self,reason):
        with self.lock:
            self.reference=None;self.last_estimate=None;self.samples.clear();self.observations.clear();self.last_frame=None
            self.pending_initialization=False;self.transition('WAITING_REFERENCE',reason)
            # A fixed MCU offset cannot be silently reused across a source reboot.
            self.clock=None

    def receive(self,sample):
        with self.lock:
            if self.clock is None:return
            try:
                aligned=self.clock.align(sample);self.samples.append(aligned)
                if self.reference is not None:self.ingest_imu(aligned)
                elif self.lifecycle=='WAITING_RAW' and {s.sample.sensor for s in self.samples}=={'front','rear'}:
                    self.transition('WAITING_REFERENCE','confirm simultaneous stationary WORLD reference')
            except ValueError as exc:
                self.error=str(exc)
                if self.clock.requires_realign:self.discontinuity(str(exc))
                elif 'Duplicate/out-of-order' not in str(exc):
                    self.reference=None;self.transition('WAITING_REFERENCE',str(exc))

    def request_reference(self,stationary_confirmed):
        if stationary_confirmed is not True:raise ValueError('Confirm physical stationary vehicle before reference capture')
        with self.lock:
            if self.raw is None:raise ValueError(self.reason or 'Configure raw input first')
            if self.clock is None:raise ValueError('Update clock calibration for this source session and restart localization')
            self.pending_initialization=True;self.transition('INITIALIZING','waiting for IMU samples bracketing current visual frame')

    def tick(self,vision,now_wall,now_mono):
        with self.lock:
            if self.raw is None:return
            try:
                obs=visual_observation(vision,self.settings['marker_offset_m'],now_wall,now_mono,self.loader_selector,self.settings.get('field_polygon_m'))
                if now_mono-obs.capture_time_host_s>self.settings['vision_max_age_s']:raise ValueError('visual observation expired')
            except (KeyError,ValueError,TypeError) as exc:
                self.reason=str(exc)
                if self.reference is not None:self.transition('INERTIAL_PREDICTION',str(exc))
                return
            if obs.frame_id!=self.last_frame:
                self.observations.append(obs);self.last_frame=obs.frame_id
                if self.reference is not None:
                    try:self.ingest_visual(obs)
                    except ValueError as exc:self.error=str(exc)
            if self.pending_initialization:
                # Freeze no historic manual confirmation across unrelated long windows.
                window=self.config.get('reference_window_s')
                if window is None:raise ValueError('reference_window_s must be configured')
                eligible=[s for s in self.samples if obs.capture_time_host_s-window<=s.time_host_s]
                if not eligible:return
                for name in ('front','rear'):
                    group=[s for s in eligible if s.sample.sensor==name]
                    if not group or group[0].time_host_s>obs.capture_time_host_s or group[-1].time_host_s<obs.capture_time_host_s:return
                self.initialize(obs,eligible,True,self.config)
                if self.output:
                    (self.output/'world_reference.json').write_text(json.dumps(dict(reference=asdict(self.reference),
                        calibration=self.config),ensure_ascii=False,indent=2),encoding='utf-8')
                for sample in eligible:
                    if sample.time_host_s>obs.capture_time_host_s:self.ingest_imu(sample)
                self.pending_initialization=False;self.transition('FUSED','visual WORLD reference established')
            if self.reference is not None:
                estimate=self.backend.estimate()
                if estimate is not None and 0<=now_mono-estimate.time_host_s<=self.settings['imu_max_age_s']:
                    self.transition('FUSED','continuous inertial prediction with capture-time vision updates')
                else:self.transition('VISION_FALLBACK','raw IMU has not advanced within the existing age limit')
                evidence=self.stationary_evidence()
                if evidence and self.last_zupt!=obs.frame_id:
                    self.observe_stationary(obs.capture_time_host_s,evidence);self.last_zupt=obs.frame_id

    def stationary_evidence(self):
        c=self.config.get('stationary_detection') or {}
        keys=('window_s','gyro_max_rad_s','accel_spread_m_s2','visual_motion_m')
        if any(c.get(k) is None for k in keys):return None
        if not self.observations or not self.samples:return None
        end=self.observations[-1].capture_time_host_s;start=end-c['window_s']
        obs=[o for o in self.observations if start<=o.capture_time_host_s<=end]
        if len(obs)<2 or obs[0].capture_time_host_s>start+.1*c['window_s']:return None
        if max(np.linalg.norm(np.array(o.pivot_world_m)-obs[0].pivot_world_m) for o in obs)>c['visual_motion_m']:return None
        for name in ('front','rear'):
            rows=[s for s in self.samples if s.sample.sensor==name and start<=s.time_host_s<=end]
            if len(rows)<2 or rows[0].time_host_s>start+.1*c['window_s']:return None
            bias=np.array(self.reference.gyro_static_mean_sensor_rad_s[name])
            if max(np.linalg.norm(np.array(r.sample.gyro_sensor_rad_s)-bias) for r in rows)>c['gyro_max_rad_s']:return None
            a=np.array([r.sample.accel_sensor_m_s2 for r in rows])
            if np.max(np.linalg.norm(a-a.mean(axis=0),axis=1))>c['accel_spread_m_s2']:return None
        return dict(physical_stationary=True,source='dual_raw_imu_and_visual_motion',window_end=end)

    def run(self):
        while not self.stop_event.wait(.05):
            try:self.tick(self.vision_feed.snapshot(),time.time(),time.monotonic())
            except Exception as exc:
                with self.lock:
                    self.error=str(exc);self.pending_initialization=False
                    if self.reference is None:self.transition('WAITING_REFERENCE',str(exc))

    def resolve(self,existing_result,now_mono,imu_snapshot):
        # Reuse the original age threshold rather than compare source time with dashboard poll time.
        with self.lock:
            stamp=now_mono-self.settings['imu_max_age_s']
            result=super().resolve(existing_result,now_mono,dict(imu_snapshot,sample_monotonic_s=stamp))
            if result is existing_result and self.reference is not None:self.transition('VISION_FALLBACK',self.error)
            return result

    def status(self):
        with self.lock:
            result=super().status();result.update(stage='implemented',lifecycle=self.lifecycle,reason=self.reason,
                raw_stream=None if self.raw is None else self.raw.status(),pending=[] if self.reference else ['measured_calibration_and_stationary_reference'])
            return result

    def attitude_snapshot(self,now_mono):
        """Same legacy heading contract, with source sample time and corrected rates.
        Original pose validation/age and controller logic remain the consumers.
        """
        with self.lock:
            if self.reference is None:return None
            estimate=self.backend.estimate()
            if estimate is None or not estimate.valid or not 0<=now_mono-estimate.time_host_s<=self.settings['imu_max_age_s']:return None
            channels={}
            for i,name in enumerate(('front','rear')):
                s=self.backend.states[i];R=s['R'];x,y=R[:2,0];den=x*x+y*y
                if den<1e-10:return None
                from .joint_eskf import skew
                yaw_rate=float(np.array([-y/den,x/den,0.])@(-R@skew([1,0,0]))@(self.backend.held[i][1]-s['bg']))
                channels[name]={'heading_deg':math.degrees(math.atan2(y,x)),'heading_rate_deg_s':math.degrees(yaw_rate)}
            return dict(state_valid=True,reason='连续原始IMU：视觉基准后的ESKF姿态',
                data_origin='live_spi_eskf',sample_monotonic_s=estimate.time_host_s,channels=channels,
                articulation_deg=math.degrees(estimate.navigation_state()[3]),alignment_source_delay_s=0.,warnings=[])

    def close(self):
        self.stop_event.set()
        if self.raw:self.raw.close()
        if self.worker:self.worker.join(timeout=2)
        if self.event_log:self.event_log.close()


class FusedImuView:
    """Drop-in read-only feed; no extra serial owner and no modified stop checks."""
    def __init__(self,legacy,runtime):self.legacy=legacy;self.runtime=runtime
    def snapshot(self):
        current=self.runtime.attitude_snapshot(time.monotonic())
        return self.legacy.snapshot() if current is None else current
