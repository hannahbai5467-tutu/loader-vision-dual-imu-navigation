"""Measured-state adapter and navigation runner; reused planner/MPC and G431 protocol."""
from __future__ import annotations
import copy,csv,json,math,queue,sys,threading,time,urllib.request
from collections import deque
from functools import lru_cache
from pathlib import Path
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'g431'))
from transport import SerialWorker
from protocol import target_voltage
from artic_nav.goal_region import HomeRegion, P3Region, StoneRegion
from artic_nav.planner import HybridAStar, PlanningError
from planner_process import PlannerProcess, ProcessSearch, PlannerUnavailable
from replan_guard import ReplanGuard, VisionPositionUnavailable
from artic_nav.controller import MPC
from artic_nav.geometry import advance,footprint,wrap,within_boundary
from navigation_timing import TimingLog
from loader_selector import LoaderSelector
from stone_task import point as stone_point
from stone_task import StoneTaskMixin, StoneVisionUnavailable, StoneTargetUnavailable, bucket_tip
from localization import WorldPositionProvider
from localization.runtime import LocalizationRuntime, FusedImuView
from localization.spi_navigation import SpiNavigation
from localization.visual_delay import VisualDelay
from motion_guard import MotionGuardMixin, ZERO

STONE_GOAL_ARRIVAL_M = StoneRegion.goal_arrival_m

def inside_polygon(points,polygon,margin=.02):
    polygon=np.asarray(polygon,float);points=np.asarray(points,float)
    crosses=[]
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        d=b-a;crosses.append((d[0]*(points[:,1]-a[1])-d[1]*(points[:,0]-a[0]))/np.linalg.norm(d))
    values=np.asarray(crosses)
    return bool(np.all(values>=margin) or np.all(values<=-margin))

@lru_cache(maxsize=8)
def steering_voltage_choices(low,high,sign):
    # Keep the quantized DAC request inside the requested voltage band.
    choices=tuple((sign*i,target_voltage(1,sign*i)) for i in range(1,1001)
                  if low<=target_voltage(1,sign*i)<=high)
    if not choices:raise ValueError('转向电压区间没有可用DAC输出')
    return choices

@lru_cache(maxsize=8)
def reverse_voltage_choices(low,high):
    if not np.isfinite([low,high]).all() or not target_voltage(0,0)<low<=high<=3.3:
        raise ValueError('后退电压范围必须高于中位且不超过3.3V')
    choices=tuple((-i,target_voltage(0,-i)) for i in range(1,1001)
                  if low<=target_voltage(0,-i)<=high)
    if not choices:raise ValueError('后退电压区间没有可用DAC输出')
    return choices


@lru_cache(maxsize=8)
def pulse_steering_axis(voltage):
    if not math.isfinite(voltage) or not 0<=voltage<=3.3:raise ValueError('停车转向脉冲电压超出DAC范围')
    return min(range(-1000,1001),key=lambda axis:abs(target_voltage(1,axis)-voltage))

def axes_from_command(command,config,stopped_turn=False):
    drive,steer=np.clip(np.asarray(command,float),-1,1)
    if not np.isfinite([drive,steer]).all():raise ValueError('Nonfinite control')
    # Existing positive drive=forward, negative logical steer=left.
    if drive>=0:
        d=config['forward_axis'] if drive > 0 else 0
    else:
        # Reverse demand scales within its working band; zero remains neutral.
        low,high=config['drive_voltage']['reverse_v']
        desired=low+abs(drive)*(high-low)
        d=min(reverse_voltage_choices(low,high),key=lambda item:abs(item[1]-desired))[0]
    if abs(steer)<1e-9:s=0
    elif stopped_turn:
        if drive!=0:raise ValueError('停车转向脉冲必须保持行走指令为零')
        pulse=config['stop_turn_pulse']
        s=pulse_steering_axis(float(pulse['left_voltage_v' if steer>0 else 'right_voltage_v']))
    else:
        bands=config['steering_voltage'];low,high=bands['left_v' if steer>0 else 'right_v']
        desired=high-abs(steer)*(high-low) if steer>0 else low+abs(steer)*(high-low)
        s=min(steering_voltage_choices(low,high,-1 if steer>0 else 1),key=lambda item:abs(item[1]-desired))[0]
    return (d,s,0,0)

def vision_motion_model(cfg, settings):
    """Invert the actual drive map. All positive commands use one forward setting."""
    def drive_fraction(axis):
        if axis >= 0:
            return float(axis > 0)
        low, high = settings['drive_voltage']['reverse_v']
        if high == low:
            return -1.
        return -max(0., min(1., (target_voltage(0, axis)-low)/(high-low)))
    return VisualDelay(cfg['geometry'], cfg['navigation']['nominal_drive_speed'], drive_fraction)

def right_turn_coasts_to_target(command, target_rad, alpha_rad, imu):
    drive, steer = command
    if drive == 0 or steer >= 0 or target_rad is None or target_rad >= 0:
        return False
    channels = imu['channels']
    rate = math.radians(channels['front']['heading_rate_deg_s']
                        - channels['rear']['heading_rate_deg_s'])
    # Dec 3: 8.3 degrees of residual travel at 23.3 deg/s after reversal.
    # Include the 50 ms output tick in the coast prediction.
    return rate < 0 and alpha_rad + rate * 0.40 <= target_rad

def left_turn_coasts_to_target(command,target_rad,alpha_rad,imu,now,coast_s=.30):
    if command[1]<=0 or target_rad is None:
        return False
    stamp=imu.get('sample_monotonic_s')
    if stamp is None or not 0.<=now-stamp<=.2:
        return False
    channels=imu['channels']
    rate=math.radians(channels['front']['heading_rate_deg_s']
                      -channels['rear']['heading_rate_deg_s'])
    residual=min(math.radians(6.),rate*coast_s)
    return rate>0. and alpha_rad+residual>=target_rad


def vision_position_details(vision):
    loaders=vision.get('loaders',[])
    return {'frame_id':vision.get('frame_id'),'capture_epoch':vision.get('capture_epoch'),
        'detected_count':len(loaders),'valid_position_count':sum(bool(x.get('position',{}).get('valid')) for x in loaders),
        'loaders':[{'position_valid':l.get('position',{}).get('valid'),
            'position_reason':l.get('position',{}).get('reason'),
            'keypoints_11_12':[{'id':p.get('id'),'valid':p.get('valid'),'confidence':p.get('confidence')}
                 for p in l.get('keypoints',[]) if p.get('id') in (11,12)]} for l in loaders]}

class VisionPositionAmbiguous(ValueError):
    def __init__(self,message,details):
        super().__init__(message);self.details=details

def pose_from_measurements(vision,imu,now_wall,now_mono,settings,selector=None):
    if vision.get('status')!='running' or vision.get('source')!='0':raise ValueError('等待相机0的实时视觉结果')
    age=now_wall-vision.get('capture_epoch',0)
    if age>settings['vision_max_age_s']:
        detail=vision_position_details(vision)
        detail.update(issue='localization_expired',localization_age_s=age,
                      maximum_age_s=settings['vision_max_age_s'])
        raise VisionPositionUnavailable('视觉定位过期，已停车',detail)
    if vision.get('world_units')!='m':raise ValueError('视觉坐标单位必须为m')
    loaders=[v for v in vision.get('loaders',[]) if v.get('position',{}).get('valid')]
    if not loaders:
        detail=vision_position_details(vision)
        raise VisionPositionUnavailable('视觉有效位置暂时丢失（检测%d辆，有效位置0）；检查11/12号定位点'%detail['detected_count'],detail)
    if len(loaders)>1:
        polygon=settings.get('field_polygon_m')
        if polygon is not None:
            in_field=[]
            for loader in loaders:
                xy=np.asarray(loader.get('position',{}).get('ground_xy_m'),float)
                if xy.shape==(2,) and np.isfinite(xy).all() and inside_polygon([xy],polygon,margin=0.):in_field.append(loader)
            detail=vision_position_details(vision)
            detail.update(in_field_count=len(in_field),excluded_outside_count=len(loaders)-len(in_field))
            loaders=in_field
            if not loaders:raise VisionPositionUnavailable('场内没有有效车辆，场外检测不参与控制',detail)
        else:detail=vision_position_details(vision)
    loaders=[(selector or LoaderSelector()).select(loaders,vision.get('capture_epoch',0.))]
    if not imu.get('state_valid'):raise ValueError('IMU姿态无效：'+str(imu.get('reason')))
    stamp=imu.get('sample_monotonic_s')
    if stamp is None or not 0<=now_mono-stamp<=settings['imu_max_age_s']:raise ValueError('IMU数据过期，已停车')
    front=imu['channels']['front'];rear=imu['channels']['rear']
    if not all(isinstance(c.get(k),(int,float)) and math.isfinite(c[k]) for c in (front,rear) for k in ('heading_deg','heading_rate_deg_s')):
        raise ValueError('IMU缺少可信航向或航向角速度')
    yaw=math.radians(front['heading_deg']);alpha=math.radians(imu['articulation_deg'])
    # Keep finite measured angles even beyond the model's nominal joint range.
    # Planning/steering retain their configured mechanical constraints.
    marker=np.asarray(loaders[0]['position']['ground_xy_m'],float)
    # Existing coordinate_frames.yaml: visual 11/12 midpoint is +0.015m along rear X from joint.
    pivot=marker-.015*np.array([math.cos(yaw-alpha),math.sin(yaw-alpha)])
    state=np.array([*pivot,yaw,alpha])
    if not np.isfinite(state).all():raise ValueError('定位数据非有限值')
    return state,loaders[0],front,rear

class ImuFeed:
    """Share the running IMU dashboard; never reopen or interrupt its serial port."""
    def __init__(self,url):
        self.url=url;self.lock=threading.Lock();self.value={'state_valid':False,'reason':'等待IMU页面'}
        self.stop_event=threading.Event();self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    def run(self):
        while not self.stop_event.is_set():
            try:
                with urllib.request.urlopen(self.url,timeout=.5) as response:value=json.load(response)
                if value.get('data_origin')!='live_usb_telemetry':raise ValueError('拒绝模拟IMU数据用于实车')
            except Exception as e:value={'state_valid':False,'reason':str(e)}
            with self.lock:self.value=value
            self.stop_event.wait(.2)
    def snapshot(self):
        with self.lock:return copy.deepcopy(self.value)

class Driver:
    OUTPUT_TIMEOUT = '界面长时间无响应，已请求停止'
    def __init__(self):
        self.travel_observer=None
        self.timed_tx=False
        self.worker=None;self.state={'state':'disconnected'};self.error=None
        self.write_timeout_at=None
        self.first_fault=None;self.events=deque(maxlen=80)
        self.reset_pending = self.other_fault = False
        self.reset_message = ''
    def connect(self,port,factory=None):
        if self.worker and self.worker.is_alive():raise ValueError('控制串口已连接')
        self.error=None;self.first_fault=None
        self.write_timeout_at=None
        self.reset_pending = self.other_fault = False
        self.reset_message = ''
        self.worker=SerialWorker(port,factory=factory)
        self.worker.timed_tx = self.timed_tx
        self.state={'state':'handshake'};self.worker.start()
    def can_reset_timeout(self):
        return (self.first_fault == self.OUTPUT_TIMEOUT and not self.other_fault
                and not self.reset_pending and self.state.get('state') == 'ready')

    def request_neutral_reset(self, port):
        self.poll()
        if not self.worker or not self.worker.is_alive() or self.worker.port_name != port:
            raise ValueError('控制串口已更改，请刷新状态')
        if self.reset_pending:
            return
        if not self.can_reset_timeout():
            raise ValueError('当前没有可通过回中复位的控制输出超时')
        self.reset_pending = True
        self.reset_message = '正在等待本次 STOP 和四路中位回执'
        self.worker.neutral_check.set()

    def poll(self):
        if not self.worker:return
        while True:
            try:kind,value=self.worker.messages.get_nowait()
            except queue.Empty:break
            if self.travel_observer is not None:
                self.travel_observer(kind,value)
            if kind in ('reset','error','rx','io_error','close_result','neutral_reset_result'):
                self.events.append({'time':time.monotonic(),'kind':kind,'value':value})
            if kind=='reset' and value not in ('已请求停止回中','使能前四路回中'):
                if self.first_fault is None:self.first_fault=str(value)
                if value != self.OUTPUT_TIMEOUT:self.other_fault = True
            if kind=='error' and self.first_fault is None:self.first_fault=str(value)
            if kind=='io_error' and self.first_fault is None and not self.other_fault:
                if value.get('operation')=='write' and value.get('error','').startswith('SerialTimeoutException:'):
                    self.write_timeout_at=value.get('started_s')
            if self.first_fault and not self.first_fault.startswith('SerialTimeoutException:'):
                self.write_timeout_at=None
            if kind in ('error','io_error','closed'):
                self.other_fault = True
                if self.reset_pending:self.reset_message = '串口通讯中断，未完成回中复位'
                self.reset_pending = False
            if kind=='neutral_reset_result' and self.reset_pending:
                self.reset_pending = False
                if value and self.first_fault == self.OUTPUT_TIMEOUT and not self.other_fault:
                    self.first_fault = None
                    self.reset_message = '本次回中已确认，超时故障已解除'
                else:
                    self.reset_message = '回中复位未完成，请检查控制器状态'
            if kind=='state':self.state=value
            elif kind=='error':self.error=value;self.state={'state':'fault','reason':value}
            elif kind=='closed':self.state={'state':'disconnected','reason':self.error or self.first_fault or '串口已关闭',
                'output_known':False,'port':self.worker.port_name}
    def zero(self,disarm=False):
        if self.worker:
            self.worker.update((0,0,0,0))
            if disarm:self.worker.request('stop')
    def close(self):
        if self.worker:self.worker.shutdown();self.worker.join(timeout=2)

def path_distance(position,path,index=0):
    """Distance to remaining path segments, not just their sampled vertices."""
    points=np.asarray(path,float)[max(0,index-1):,:2]
    if len(points)==0:return float('inf')
    if len(points)==1:return float(np.linalg.norm(np.asarray(position)-points[0]))
    starts=points[:-1];vectors=points[1:]-starts
    lengths=np.sum(vectors*vectors,axis=1)
    ratios=np.clip(np.sum((np.asarray(position)-starts)*vectors,axis=1)/np.maximum(lengths,1e-20),0,1)
    return float(np.min(np.linalg.norm(starts+ratios[:,None]*vectors-position,axis=1)))


class Engine(StoneTaskMixin, MotionGuardMixin, ReplanGuard):
    def __init__(self,vision,imu,settings,output):
        self.vision,self.imu,self.settings=vision,imu,settings
        self.localization=WorldPositionProvider()
        self.loader_selector=LoaderSelector()
        self.cfg=yaml.safe_load((ROOT/'config/navigation.yaml').read_text(encoding='utf-8'))
        self.cfg['navigation']['boundary_mode']=settings.get('boundary_mode','pivot_path')
        self.cfg['navigation']['boundary_polygon_m']=copy.deepcopy(settings['field_polygon_m'])
        self.cfg['navigation']['keep_moving_while_tracking']=settings.get('keep_moving_while_tracking',False)
        self.cfg['navigation']['stop_before_turn']=settings.get('stop_before_turn',False)
        self.cfg['navigation']['allow_moving_turn']=settings.get('allow_moving_turn',False)
        for key in ('stop_turn_trigger_deg','stop_turn_complete_deg'):
            if key in settings:self.cfg['navigation'][key]=float(settings[key])
        self.cfg['navigation']['stop_turn_settle_s']=settings.get('stop_turn_settle_s',.3)
        self.cfg['navigation']['stop_turn_confirm_stop']=settings.get('stop_turn_confirm_stop',True)
        self.cfg['navigation']['stop_turn_max_speed_m_s']=settings.get('stop_turn_max_speed_m_s',.01)
        self.cfg['navigation']['stop_turn_timeout_s']=settings.get('stop_turn_timeout_s',15.)
        self.cfg['navigation']['stop_turn_pulse']=copy.deepcopy(settings.get('stop_turn_pulse',{}))
        self.polygon=np.asarray(settings['field_polygon_m']);self.lock=threading.RLock();self.epoch=0
        self.mode='simulation';self.phase='idle';self.reason='请点选铰接轴目标位置并拖动指定朝向'
        self.goal=None;self.path=None;self.controller=None;self.driver=Driver()
        self.goal_region=None
        self.stone_job=None
        self.sim=np.array([0.,0.,math.pi/2,0.]);self.sim_time=time.monotonic();self.sim_speed=0.;self.sim_rate=0.
        self.command=[0.,0.];self.axes=(0,0,0,0);self.lease=0.;self.pose=None;self.posture=None
        self.last_real=None;self.speed=0.;self.stop_event=threading.Event()
        self.replans=0;self.motion_anchor=None;self.motion_at=0.;self.task_started=None
        # A fresh serial heartbeat does not renew an old motion command.
        # Expired commands become neutral while the separate solver is busy.
        self.command_deadline=0.;self.command_ttl=.25
        self.command_target_articulation=None
        self.reverse_pulse_end=None
        self.reset_motion_guard(new_task=True)
        self.solve_started=None;self.solve_timeout=2.;self.arm_started=None
        self.resume_after_sensor=False;self.sensor_pause_started=None;self.sensor_recovery_since=None;self.resume_path_index=0
        self.last_sensor_issue=None
        self.recovery_replans=0
        self.route_pending=False;self.route_replans=0;self.route_trigger=None
        self.route_pause_started=None;self.route_stable_since=None;self.route_stable_pose=None
        self.route_stop_confirmed_at=None
        self.route_retry_at=0.;self.last_route_issue=None
        output.mkdir(parents=True,exist_ok=False);self.output=output
        self.log=(output/'navigation.jsonl').open('x',encoding='utf-8',buffering=1)
        factory = SpiNavigation if imu is None else LocalizationRuntime
        self.localization=factory(ROOT/'config/localization_framework.json',vision,settings,output)
        if imu is None:
            self.imu=self.localization
        elif self.localization.raw is not None:
            self.imu=FusedImuView(imu,self.localization)
        self.localization.loader_selector=self.loader_selector
        if isinstance(self.localization,SpiNavigation) and self.localization.rear_mode:
            self.driver.travel_observer=self.localization.observe_drive
            if self.localization.vision_xy_only and settings.get('vision_delay_compensation', True):
                self.localization.visual_delay = vision_motion_model(self.cfg, settings)
                self.driver.timed_tx = True
        self.timing = TimingLog(output)
        self.planner_process = PlannerProcess(self.timing)
        self.localization.timing = self.timing
        self.localization.start()
        self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
        self.guard_thread=threading.Thread(target=self.supervise,daemon=True,name='navigation safety and output')
        self.guard_thread.start()
    def measured(self,vision=None,imu=None,*,observe_work=True):
        if imu is None:imu=self.imu.snapshot()
        if isinstance(self.localization, SpiNavigation):
            if not imu.get('state_valid'):
                if imu.get('vision_position_stale'):
                    details = {'vision_position_stale': True}
                    if imu.get('heading_gap'):
                        details['heading_gap'] = imu['heading_gap']
                    raise VisionPositionUnavailable(imu['reason'], details)
                if imu.get('data_valid') and not self.localization.reference:
                    raise ValueError('双 IMU 数据有效，等待导航起点：'+str(imu.get('reason')))
                raise ValueError('IMU姿态无效：'+str(imu.get('reason')))
            state=np.asarray(imu['vehicle_state'],dtype=float)
            channels=imu['channels']
            if not observe_work:
                return state,{},channels['front'],channels['rear']
            # The work device still consumes observed bucket keypoints.
            loader={}
            if vision is None:vision=self.vision.snapshot()
            loaders=vision.get('loaders',[])
            if len(loaders)==1:
                loader=loaders[0]
            elif loaders:
                try:
                    loader=self.loader_selector.select(loaders,vision.get('capture_epoch',0.),self.polygon)
                except ValueError:
                    pass
            result=state,loader,channels['front'],channels['rear']
        else:
            if vision is None:vision=self.vision.snapshot()
            result=pose_from_measurements(vision,imu,time.time(),time.monotonic(),self.settings,self.loader_selector)
            result=self.localization.resolve(result,time.monotonic(),imu)
        if self.stone_job and self.stone_job.started and getattr(self.stone_job,'region',None):
            self.stone_job.tip=result[0][:2].copy()
        elif self.stone_job and self.stone_job.started and self.stone_job.tip_offset is not None:
            self.stone_job.tip,self.stone_job.tip_source=self.stone_job.tip_at(None,result[0])
        elif self.stone_job and self.stone_job.started and self.stone_job.stage=='navigation':
            try:self.stone_job.observe_navigation(vision,result[1])
            except StoneTargetUnavailable as e:
                e.vehicle_state=result[0].copy()
                raise
        elif self.stone_job and self.stone_job.started and self.stone_job.stage=='alignment_navigation':
            self.stone_job.tip,self.stone_job.tip_source=bucket_tip(result[1])
        return result
    def current(self):
        if self.mode=='simulation':return self.sim.copy()
        if isinstance(self.localization,SpiNavigation):return self.measured(observe_work=False)[0]
        return self.measured()[0]
    def stop(self,reason='已停车',phase='stopped',detail=None,preserve_task=False):
        with self.lock:
            self.clear_plan_checks()
            mission=getattr(self,'work_mission',None)
            pause_work=(mission is not None and mission.active and self.stone_job is not None
                        and mission.job is self.stone_job and phase in ('fault','failed','stopped'))
            if pause_work:
                now=time.monotonic()
                self.account_stone_forward(now,stop=True)
                self.account_stone_signal(now,stop=True)
                self.stone_job.started=False
            elif self.stone_job and not preserve_task:
                self.stone_job.started=False;self.stone_job.stage='cancelled';self.stone_job.last_reason=reason
                self.cfg['navigation'].pop('goal_articulation_deg',None)
            self.route_pending=False;self.route_stable_since=None;self.route_stable_pose=None
            self.route_stop_confirmed_at=None
            self.resume_after_sensor=False;self.sensor_recovery_since=None
            self.epoch+=1;self.phase=phase;self.reason=reason;self.command=[0.,0.];self.axes=(0,0,0,0)
            self.command_deadline=0.
            self.reverse_pulse_end=None
            self.shift_stop=self.shift_deadline=self.shift_target=None
            if self.mode=='simulation':self.sim_speed=0.;self.sim_rate=0.
            self.driver.zero(disarm=True)
            if phase in ('fault','waiting_imu','waiting_vision'):
                self.log.write(json.dumps({'timestamp_utc':time.time(),'event':phase,'reason':reason,
                    'controller':self.driver.state,'first_controller_fault':self.driver.first_fault,
                    'serial_events':list(self.driver.events),'sensor_detail':detail},ensure_ascii=False)+'\n')
    def handle_runtime_error(self,error,prefix=''):
        reason=str(error)
        if ('控制器' in reason or '使能' in reason) and self.begin_write_recovery(time.monotonic()):
            return
        job=self.stone_job
        if (isinstance(error,StoneTargetUnavailable) and hasattr(error,'vehicle_state')
                and job and not getattr(job,'region',None) and job.started and job.stage=='navigation'
                and self.phase in ('running','arming','waiting_vision','waiting_imu','replanning','replanning_route','waiting_replan','replanning_recovery')
                and not self.page_heartbeat_expired()
                and not self.driver.first_fault
                and self.driver.state.get('state') in ('ready','armed','arming','stopping')
                and np.linalg.norm(job.tip-job.center)<=job.cfg['occlusion_trigger_distance_m']):
            self.begin_stone_work(error.vehicle_state,trigger='stone_occluded_or_shifted');return
        temporary_imu=reason in (
            'IMU姿态无效：FAST_ROTATION_ALIGNMENT_UNCERTAIN',
            'IMU姿态无效：MISSING_OR_STALE_IMU',
            # Brief gaps in the two measured streams invalidate alignment, not
            # the manual reference. Remain disarmed until valid data is stable.
            'IMU姿态无效：WAITING_FOR_ALIGNMENT_BRACKETS',
            'IMU姿态无效：ALIGNMENT_GAP_TOO_LARGE',
            'IMU数据过期，已停车')
        temporary_vision=isinstance(error,(VisionPositionUnavailable,StoneVisionUnavailable))
        detail=getattr(error,'details',None)
        if detail is not None:self.last_sensor_issue=detail
        if self.hold_for_heading(error, time.monotonic()):
            return
        if (temporary_imu or temporary_vision) and self.stone_job and self.stone_job.started and self.stone_job.stage=='work':
            self.pause_stone_work(reason);return
        if (temporary_imu or temporary_vision) and self.route_pending:
            self.wait_route_retry('等待有效定位和IMU：'+reason)
            return
        if (temporary_imu or temporary_vision) and self.mode=='real':
            phase='waiting_vision' if temporary_vision else 'waiting_imu'
            message='等待有效位置恢复：' if temporary_vision else '等待IMU恢复：'
            if self.phase in ('waiting_imu','waiting_vision'):
                self.sensor_recovery_since=None
                self.phase=phase;self.reason=message+reason+'；已回中停车，恢复后自动继续原轨迹'
                return
            resume=self.phase in ('running','arming','replanning','replanning_recovery') and self.path is not None and self.controller is not None and self.goal is not None
            index=getattr(self.controller,'index',0)
            self.stop(message+reason+'；已回中停车，恢复后自动继续原轨迹',phase=phase,detail=detail,preserve_task=True)
            self.resume_after_sensor=resume;self.resume_path_index=index;self.sensor_pause_started=time.monotonic()
        else:self.stop(prefix+reason,phase='fault',detail=detail)
    def begin_write_recovery(self, now):
        driver = self.driver
        cut = driver.write_timeout_at
        mission = getattr(self, 'work_mission', None)
        if (cut is None or self.mode != 'real' or self.page_heartbeat_expired()
                or self.phase not in ('arming','running','replanning','work_wait','work_arming','work_pulse',
                                      'waiting_imu','waiting_vision','waiting_replan','replanning_route','replanning_recovery')
                or getattr(mission, 'manual_stage', None) is not None):
            return False
        if self.phase in ('waiting_imu','waiting_vision') and not self.resume_after_sensor:
            return False
        job = self.stone_job
        if job and job.started and job.stage == 'work':
            self.account_stone_forward(cut, stop=True)
            self.account_stone_signal(cut, stop=True)
            if job.work_step == 'alignment_plan':
                job.work_step = 'alignment_retry'
            elif job.work_step == 'backoff':
                job.work_step = 'alignment_retry' if job.uses_scoop_model() else 'check_stopped_heading'
                job.backoff_end = None
            job.straight_since = None
        elif self.path is None or self.controller is None:
            return False
        self.resume_path_index = getattr(self.controller, 'index', 0)
        self.serial_route_pending = self.route_pending
        self.stop('串口写入超时，正在恢复连接并确认四路回中',phase='waiting_controller',preserve_task=True)
        self.serial_failed_worker = driver.worker
        self.sensor_pause_started = now
        self.stone_event('serial_write_recovery_started', port=driver.worker.port_name,
                         work_step=getattr(job,'work_step',None), serial_events=list(driver.events))
        return True

    def service_write_recovery(self, now):
        driver = self.driver
        old = self.serial_failed_worker
        if driver.worker is old:
            if old.is_alive():
                return
            driver.connect(old.port_name, factory=old.factory)
            return
        if driver.first_fault or driver.state['state'] in ('fault','disconnected'):
            raise ValueError('串口恢复失败：'+str(driver.first_fault or driver.state.get('reason')))
        if driver.worker.port_name != old.port_name:
            raise ValueError('串口恢复期间控制器端口已更换')
        # A new Session reaches ready through STOP, STATUS and four confirmed neutral DAC codes.
        if driver.state['state'] != 'ready':
            return
        job = self.stone_job
        self.stone_event('serial_write_recovered',port=driver.worker.port_name,
                         work_step=getattr(job,'work_step',None), ack_codes=driver.state.get('ack_codes'))
        self.serial_failed_worker = None
        if job and job.started and job.stage == 'work':
            job.reset_observation(now, self.vision.snapshot().get('capture_epoch',0.))
            self.phase='work_wait'
            self.reason='控制器已回中，继续当前作业步骤'
        elif self.serial_route_pending:
            self.route_pending=True
            self.wait_route_retry('控制器已回中，从当前位姿重规划')
        else:
            self.phase='waiting_vision'
            self.reason='控制器已回中，等待当前位姿后继续路径'
            self.resume_after_sensor=True
            self.sensor_recovery_since=None

    def path_deviation_requires_replan(self, state, deviation):
        region = self.goal_region
        return (deviation >= self.settings.get('path_replan_threshold_m', .12)
                and (not isinstance(region, StoneRegion)
                     or math.dist(state[:2], region.center) > region.radius + 1e-9))

    def check_route(self,state,predicted_outside=False,imu=None):
        if self.route_pending:return True
        if self.goal is None or self.path is None:return False
        trigger=None;index=getattr(self.controller,'index',0)
        deviation=path_distance(state[:2],self.path,index)
        if (predicted_outside or not within_boundary(state,self.cfg)
                or not all(within_boundary(p[:4],self.cfg) for p in self.path[max(0,index-1):])):
            trigger='当前或预测行驶轨迹超出场地边界'
        if (not predicted_outside and self.phase=='running'
                and (trigger is None or not self.is_automatic_stone_approach(self.stone_job))
                and self.region_arrival(state,imu)):
            return True
        if trigger is None and self.phase=='running' and self.path_deviation_requires_replan(state, deviation):
            trigger='偏离规划路径达到阈值'
        if trigger is None:return False
        self.request_route_replan(state,trigger,deviation,index)
        return True

    def request_route_replan(self,state,trigger,deviation,index):
        detail={'pose':np.asarray(state).tolist(),'path_error_m':deviation,'path_index':index,
                'threshold_m':self.settings.get('path_replan_threshold_m',.12),'trigger':trigger}
        self.stop(trigger+'；停车后重新规划',phase='waiting_replan',preserve_task=True)
        self.route_pending=True;self.route_trigger=trigger;self.last_route_issue=detail
        self.route_pause_started=time.monotonic();self.route_retry_at=0.
        self.log.write(json.dumps({'timestamp_utc':time.time(),'event':'route_replan_requested',
            'goal':self.goal.tolist(),**detail},ensure_ascii=False)+'\n')
    def wait_route_retry(self,reason):
        if not self.route_pending:return
        self.clear_plan_checks()
        changed=self.phase!='waiting_replan' or self.reason!=reason
        self.epoch+=1;self.phase='waiting_replan';self.reason=reason
        self.route_stable_since=None;self.route_stable_pose=None
        self.route_retry_at=time.monotonic()+self.settings.get('replan_retry_interval_s',2.)
        self.command=[0.,0.];self.axes=(0,0,0,0);self.command_deadline=0.;self.driver.zero()
        if changed:self.log.write(json.dumps({'timestamp_utc':time.time(),'event':'route_replan_waiting',
            'reason':reason,'goal':self.goal.tolist()},ensure_ascii=False)+'\n')
    def service_route_replan(self,state,now,imu=None):
        self.driver.zero()
        if not self.route_pending:return
        if not self.replan_measurement_ready(imu,now):return
        if self.phase=='replanning_route':
            self.apply_checked_plan(state,now)
            return
        if self.mode=='real' and self.driver.state.get('state')!='ready':return
        p3 = self.goal_region if isinstance(self.goal_region, P3Region) else None
        if p3 is not None and self.region_arrival(state, imu):
            return
        job=self.stone_job
        reselect=self.is_automatic_stone_approach(job)
        if reselect and imu and imu.get('data_origin')=='vision_xy':
            if self.route_stop_confirmed_at is None:
                self.route_stop_confirmed_at=now
            stamp=imu.get('position_capture_monotonic_s')
            if stamp is None or stamp <= self.route_stop_confirmed_at:
                return
        if self.solve_started is not None:
            if now-self.solve_started>self.solve_timeout:raise ValueError('控制计算超过2秒，已停车')
            return
        if now<self.route_retry_at:return
        if (self.route_stable_pose is None or np.linalg.norm(state[:2]-self.route_stable_pose[:2])>.02
                or abs(wrap(state[2]-self.route_stable_pose[2]))>math.radians(3)
                or abs(state[3]-self.route_stable_pose[3])>math.radians(3)):
            self.route_stable_pose=np.array(state);self.route_stable_since=now;return
        if now-self.route_stable_since<self.settings.get('replan_stop_stable_s',.4):return
        self.epoch+=1;ticket=self.epoch;start=np.array(state)
        goal=job.pivot_goal(start) if reselect else self.goal.copy()
        if p3 is not None and self.route_replans:
            goal = p3.choose_guide().copy()
        self.route_replans+=1;number=self.route_replans;self.phase='replanning_route'
        destination='P3 区域' if p3 else ('新接近点' if reselect else '原目标')
        self.reason=self.route_trigger+'；已停车，正在重新规划到'+destination
        self.log.write(json.dumps({'timestamp_utc':time.time(),'event':'route_replan_started',
            'start_pose':start.tolist(),'goal':goal.tolist(),'number':number},ensure_ascii=False)+'\n')
        def cancelled():
            return ticket!=self.epoch or not self.route_pending or self.phase!='replanning_route'
        def plan():
            try:
                path=self.plan_path(start,goal,job,cancelled=cancelled)
                if len(path)<2 or not np.isfinite(path).all():raise ValueError('重规划未返回有效路径')
                if not all(within_boundary(p[:4],self.cfg) for p in path):
                    raise ValueError('当前位置或重规划路径不满足场地边界约束')
                if p3 is not None and not p3.accepts(path[-1]):
                    raise ValueError('规划终点未达到 P3 位置和朝向要求')
                controller=MPC(self.cfg);controller.set_path(path)
            except PlannerUnavailable as e:
                with self.lock:
                    if not cancelled():self.stop(str(e),phase='fault')
                return
            except Exception as e:
                with self.lock:
                    if ticket==self.epoch and self.route_pending:
                        self.wait_route_retry('暂未找到可执行路径，保持停车并重试：'+str(e))
                return
            def accept(current,checked_at):
                if (np.linalg.norm(current[:2]-start[:2])>.03 or abs(wrap(current[2]-start[2]))>math.radians(5)
                        or abs(current[3]-start[3])>math.radians(5)):
                    self.wait_route_retry('停车期间位置或姿态变化，保持停车重新规划');return
                self.install_path(path,controller)
                (self.output/('planned_path_route_%d.json'%number)).write_text(json.dumps(path.tolist()))
                if reselect:
                    job.leaving_inner_on_replan = job.region.requires_outward_recovery(current)
                    job.approach_stamp=job.approach_pulse_start=job.approach_pulse_end=None
                    job.slow_approach=False
                self.sensor_pause_started=self.route_pause_started
                self.route_pending=False
                self.arm_recovered_path(current,checked_at,0,'route_resume_replanned_path')
                if self.phase in ('arrived','work_wait'):return
                self.reason='重新规划完成，继续前往'+destination
                if self.mode=='simulation':self.phase='running'
            with self.lock:
                self.queue_plan_check(ticket,accept,cancelled,time.monotonic())
        threading.Thread(target=plan,daemon=True,name='route deviation replan').start()
    def resume_sensor_task(self,state,now):
        """Resume the saved path only; never replay a pre-pause control result."""
        if not self.resume_after_sensor:return
        if self.driver.first_fault:raise ValueError('等待期间控制器故障：'+self.driver.first_fault)
        controller_state=self.driver.state.get('state')
        if controller_state in ('fault','disconnected'):raise ValueError('等待期间控制器连接中断，已取消自动恢复')
        if self.solve_started is not None:
            if now-self.solve_started>self.solve_timeout:raise ValueError('控制计算超过2秒，已停车')
            return
        if controller_state!='ready':return
        if self.sensor_recovery_since is None:self.sensor_recovery_since=now
        if now-self.sensor_recovery_since<self.settings.get('imu_resume_stable_s',.3):return
        index=min(self.resume_path_index,len(self.path)-1)
        deviation=path_distance(state[:2],self.path,index)
        if self.path_deviation_requires_replan(state, deviation):
            if self.is_automatic_stone_approach(self.stone_job) or isinstance(self.goal_region, P3Region):
                self.request_route_replan(state,'定位恢复后偏离原路径',deviation,index)
            else:
                self.request_recovery_replan(state)
            return
        controller=MPC(self.cfg);controller.set_path(self.path);controller.index=index
        controller.stop_turn_threshold_rad=getattr(self.controller,'stop_turn_threshold_rad',0.)
        controller.forward_only=getattr(self.controller,'forward_only',False)
        self.controller=controller
        self.arm_recovered_path(state,now,index,'sensor_resume_original_path')
    def arm_recovered_path(self,state,now,index,event):
        if self.region_arrival(state):return
        self.epoch+=1
        self.reset_motion_guard()
        self.command=[0.,0.];self.axes=(0,0,0,0);self.command_deadline=0.
        self.reverse_pulse_end=None
        self.last_real=None;self.speed=0.;self.motion_anchor=state.copy();self.motion_at=now
        if self.task_started is not None:self.task_started+=now-self.sensor_pause_started
        self.arm_started=now;self.arm_requested_at=0.;self.phase='arming';self.resume_after_sensor=False
        self.reason='重新规划完成，自动前往原目标' if event=='sensor_resume_replanned_path' else '定位与IMU已恢复，自动继续原轨迹'
        self.log.write(json.dumps({'timestamp_utc':time.time(),'event':event,
            'path_index':index,'goal':self.goal.tolist()},ensure_ascii=False)+'\n')
    def request_recovery_replan(self,state):
        """Remain disarmed while planning from the measured pose to the saved goal."""
        self.epoch+=1;ticket=self.epoch;goal=self.goal.copy();start=np.array(state)
        self.recovery_replans+=1;number=self.recovery_replans
        self.phase='replanning_recovery';self.reason='恢复位置偏离原轨迹，正在从当前位置重新规划到原目标'
        self.command=[0.,0.];self.axes=(0,0,0,0);self.command_deadline=0.;self.driver.zero()
        self.log.write(json.dumps({'timestamp_utc':time.time(),'event':'sensor_replan_started',
            'start_pose':start.tolist(),'goal':goal.tolist(),'number':number},ensure_ascii=False)+'\n')
        def cancelled():
            return ticket!=self.epoch or self.phase!='replanning_recovery'
        def plan():
            try:
                try:
                    path=self.plan_path(start,goal,self.stone_job,cancelled=cancelled)
                    if not all(within_boundary(p[:4],self.cfg) for p in path):
                        raise PlanningError('恢复重规划路径无效或超出标定场地')
                except (PlanningError, ValueError) as exc:
                    with self.lock:
                        if ticket==self.epoch and self.phase=='replanning_recovery':
                            self.queue_route_replan(start, '恢复重规划未找到可执行路径：'+str(exc))
                    return
                controller=MPC(self.cfg);controller.set_path(path)
                def accept(current,checked_at):
                    if np.linalg.norm(current[:2]-start[:2])>.03 or abs(wrap(current[2]-start[2]))>math.radians(5) or abs(current[3]-start[3])>math.radians(5):
                        self.queue_route_replan(current, '恢复重规划期间位姿变化')
                        return
                    self.install_path(path,controller);self.resume_path_index=0
                    (self.output/('planned_path_recovery_%d.json'%number)).write_text(json.dumps(path.tolist()))
                    self.arm_recovered_path(current,checked_at,0,'sensor_resume_replanned_path')
                with self.lock:
                    self.queue_plan_check(ticket,accept,cancelled,time.monotonic())
            except Exception as e:
                with self.lock:
                    if ticket==self.epoch:self.handle_runtime_error(e,'恢复重规划失败：')
        threading.Thread(target=plan,daemon=True,name='replan from recovered pose').start()
    def select_mode(self,mode):
        if mode not in ('simulation','real'):raise ValueError('未知模式')
        self.stop('模式已切换；需要重新规划和启动')
        with self.lock:self.mode=mode;self.goal_region=None;self.path=None;self.goal=None;self.controller=None
    def install_path(self,path,controller):
        self.path=path
        self.controller=controller
        controller.forward_only = isinstance(self.goal_region, StoneRegion) and not np.any(path[:, 4] < 0.)
        if self.goal_region is not None:
            self.goal=self.goal_region.target(path[-1])
            if getattr(self.stone_job,'region',None) is self.goal_region:
                if self.stone_job.stage == 'navigation' and self.stone_job.trigger != 'manual_load_after_neutral':
                    controller.stop_turn_threshold_rad = math.radians(10.)
                    self.goal = self.goal_region.selected_target(path[0], path[-1])
                elif self.stone_job.stage == 'alignment_navigation' and self.stone_job.correcting_scoop():
                    xy = path[-1,:2]
                    self.goal = np.array([*xy, self.goal_region.bearing(xy)])
                    start_radius = math.dist(path[0,:2], self.goal_region.center)
                    self.stone_job.outward_scoop_start_m = (
                        start_radius if start_radius < self.goal_region.stopped_min-1e-9 else None)
                self.stone_job.target=self.goal[:2].copy()
                self.stone_job.heading=float(self.goal[2])

    def is_automatic_stone_approach(self,job):
        return (job is not None and getattr(job,'region',None) is self.goal_region
                and isinstance(self.goal_region,StoneRegion) and job.stage=='navigation'
                and job.trigger != 'manual_load_after_neutral')

    def region_arrival(self,state,imu=None):
        region=self.goal_region
        if region is None or not within_boundary(state,self.cfg):
            return False
        position_stamp = (imu or {}).get('position_capture_monotonic_s')
        job=self.stone_job
        if (self.mode == 'real' and job is not None and getattr(job, 'region', None) is region
                and job.started and job.stage in ('navigation', 'alignment_navigation')
                and job.uses_scoop_model()):
            if self.goal is not None:
                goal_xy = tuple(self.goal[:2])
                distance = math.dist(state[:2], goal_xy)
                # Allow for floating-point subtraction at the inclusive boundary.
                near_goal = distance <= STONE_GOAL_ARRIVAL_M + StoneRegion.distance_epsilon_m
                # A correction can start inside this circle, reverse out, and
                # pass through it again. Let an active correction finish.
                # A fixed-gear stop can be nearest the penultimate node.
                mid_correction = (job.stage == 'alignment_navigation' and job.correcting_scoop()
                                  and self.path is not None
                                  and (self.controller.index < len(self.path)-2 or any(self.axes[:2]))
                                  and not job.faces_stone_center(state))
                if (near_goal and not mid_correction and job.reached_goal_xy != goal_xy
                        and not job.same_rejected_pose(state)):
                    job.reached_goal_xy = goal_xy
                    self.stone_event('stone_goal_position_reached', distance_m=distance,
                                     goal_xy_m=goal_xy, pivot_world_m=list(state[:2]))
                    self.begin_stone_work(state, trigger='bucket_goal_reached', position_stamp=position_stamp)
                    return True
                # A stopped recheck can resume the approach from inside the same zone.
                if not near_goal:
                    job.reached_goal_xy = None
            if job.scoop_correction_endpoint(state):
                self.begin_stone_work(state, trigger='approach_distance_stop', position_stamp=position_stamp)
                return True
        if (job is not None and getattr(job, 'region', None) is region
                and job.stage == 'alignment_navigation' and job.correcting_scoop()):
            distance = math.dist(state[:2], region.center)
            if distance < region.stopped_min-1e-9:
                # An inner-start recovery may drive back out, not farther into the pile.
                start = job.outward_scoop_start_m
                if start is not None and distance >= start-1e-9:
                    return False
                job.outward_scoop_start_m = None
                self.begin_stone_work(state, trigger='approach_distance_stop', position_stamp=position_stamp)
                return True
            job.outward_scoop_start_m = None
            job.leaving_inner_on_replan = False
            if not job.arrived(state):
                return False
            self.begin_stone_work(state, trigger='bucket_goal_reached', position_stamp=position_stamp)
            return True
        if job is not None and getattr(job, 'region', None) is region and job.leaving_inner_on_replan:
            if math.dist(state[:2],region.center)<region.radius-1e-9:
                return False
            job.leaving_inner_on_replan=False
        if (self.mode=='real' and job is not None and getattr(job,'region',None) is region
                and job.started and job.stage in ('navigation','alignment_navigation')
                and job.trigger != 'manual_load_after_neutral'
                and job.approach_stop(state,imu or {},time.monotonic(),self.cfg['navigation']['nominal_drive_speed'])
                and (job.stage != 'alignment_navigation' or region.accepts(state))):
            self.begin_stone_work(state,trigger='approach_distance_stop', position_stamp=position_stamp)
            return True
        if not region.accepts(state):
            return False
        if job is not None and getattr(job,'region',None) is region:
            self.begin_stone_work(state,trigger='pivot_outer_arc_front_heading', position_stamp=position_stamp)
        elif isinstance(region, P3Region):
            region.stop_requested = time.monotonic()
            self.stop('P3 区域内车头朝向负 X 轴，已请求停车',phase='arrived')
        else:
            self.stop('铰接轴已进入目标区域',phase='arrived')
        return True

    def plan_stone_approach_path(self, planner, start, goal, region, *,
                                 prefer_radial=False, accept_endpoint=None, adaptive=False):
        options = dict(region=region, accept_endpoint=accept_endpoint)
        if adaptive and prefer_radial:
            return planner.plan(start,goal,.04,fast_stone_approach=True,**options)
        heading_error = abs(region.heading_error(start))
        distance = math.dist(start[:2], region.center)
        if distance <= region.outward_only_radius + 1e-9 and heading_error > math.radians(45.) + 1e-12:
            edges = np.roll(region.polygon, -1, axis=0) - region.polygon
            right = edges[np.argmax(region.polygon[:, 0] + .5 * edges[:, 0])]
            toward_right = np.array([right[1], -right[0]])
            if toward_right[0] < 0.:
                toward_right = -toward_right
            for direction in (toward_right, None):
                try:
                    return planner.plan(start, goal, .04, reverse_first=True, reverse_toward=direction,
                                        prefer_radial=prefer_radial, **options)
                except PlanningError:
                    pass
        for radial in ((True, False) if prefer_radial else (False,)):
            try:
                return planner.plan(start, goal, .04, forward_only=True, prefer_radial=radial, **options)
            except PlanningError:
                pass
        return planner.plan(start, goal, .04, prefer_radial=prefer_radial, **options)

    def new_planner(self, cancelled):
        # Only uninitialised offline fixtures run the reference planner in-process.
        # A failed service worker never falls back to the control process.
        if not hasattr(self, 'planner_process'):
            return HybridAStar(self.cfg, cancelled=cancelled)
        return ProcessSearch(self.planner_process, self.cfg, cancelled)

    def plan_path(self,start,goal,stone_job,*,cancelled=None):
        planner=self.new_planner(cancelled)
        region=self.goal_region
        if region is not None:
            automatic = self.is_automatic_stone_approach(stone_job)
            if (stone_job is not None and getattr(stone_job, 'region', None) is region
                    and stone_job.stage == 'alignment_navigation' and stone_job.correcting_scoop()):
                if within_boundary(start,self.cfg) and stone_job.arrived(start):
                    return np.array([[*start,0.,0.],[*start,0.,0.]])
                return planner.plan(start, goal, .04, region=region, scoop_correction=True,
                                    accept_endpoint=stone_job.scoop_correction_endpoint)
            centered = stone_job.faces_stone_center if automatic else None
            if (within_boundary(start,self.cfg) and region.accepts(start)
                    and (centered is None or centered(start))):
                return np.array([[*start,0.,0.],[*start,0.,0.]])
            if isinstance(region, StoneRegion):
                return self.plan_stone_approach_path(planner, start, goal, region,
                                                     prefer_radial=automatic, accept_endpoint=centered,
                                                     adaptive=automatic)
            return planner.plan(start,goal,.04,region=region)
        if stone_job is not None and stone_job.tip_offset is not None:
            return planner.plan(start,goal,.04,stone_job.arrived)
        return planner.plan(start,goal,.04)

    def set_goal(self,goal,stone_job=None,region=None):
        goal=np.asarray(goal,float)
        if goal.shape!=(3,) or not np.isfinite(goal).all():raise ValueError('目标必须为x/y/航向rad')
        self.stop('正在规划',phase='planning')
        with self.lock:
            self.goal_region=region if region is not None else getattr(stone_job,"region",None)
            self.stone_job=stone_job
            self.path=None;self.goal=None;self.controller=None
            try:start=self.current()
            except Exception as e:
                self.phase='failed';self.reason=str(e);raise
            ticket=self.epoch;self.goal=goal;self.replans=0;self.recovery_replans=0;self.route_replans=0;self.last_route_issue=None
        def plan():
            try:
                path=self.plan_path(start,goal,stone_job,cancelled=lambda: ticket != self.epoch)
                if not all(within_boundary(p[:4],self.cfg) for p in path):
                    raise ValueError('规划路径超出标定场地，拒绝执行')
                controller=MPC(self.cfg);controller.set_path(path)
                with self.lock:
                    if ticket!=self.epoch:return
                    self.install_path(path,controller);self.phase='planned';self.reason='路径已就绪，请启动'
                    (self.output/'planned_path.json').write_text(json.dumps(path.tolist()))
            except Exception as e:
                with self.lock:
                    if ticket==self.epoch:self.phase='failed';self.reason=str(e)
        threading.Thread(target=plan,daemon=True).start()
    def queue_route_replan(self, state, reason):
        index = getattr(self.controller, 'index', 0)
        self.request_route_replan(state, reason, path_distance(state[:2], self.path, index), index)

    def request_replan(self,state,ticket):
        with self.lock:
            if ticket!=self.epoch or self.phase!='running':return
            self.replans += 1
            self.queue_route_replan(state, '运动停滞，重新规划第 %d 次' % self.replans)
    def start(self):
        with self.lock:
            if self.phase!='planned' or self.path is None:raise ValueError('请先规划有效路径')
            current=self.current();self.lease=time.monotonic();self.task_started=self.lease
            if self.stone_job:
                if self.stone_job.stage!='navigation':raise ValueError('请重新规划石堆任务')
                vision=self.vision.snapshot()
                self.stone_job.observe_navigation(vision,self.measured(vision)[1])
            self.motion_anchor=current.copy();self.motion_at=self.lease;self.replans=0
            self.last_real=None;self.speed=0.
            self.command_deadline=0.;self.solve_started=None
            self.reverse_pulse_end=None
            self.reset_motion_guard(new_task=True)
            if self.mode=='real':
                self.driver.poll()
                if self.driver.state.get('state')!='ready':raise ValueError('控制器尚未确认STOP/中位，请先连接控制器')
                if self.goal_region is not None and self.driver.first_fault:
                    raise ValueError('控制器故障，请先解除故障')
                if self.goal_region is not None:
                    if self.stone_job:self.stone_job.started=True
                    if self.region_arrival(current):return
                self.driver.first_fault=None;self.driver.zero()
                self.arm_started=time.monotonic();self.arm_requested_at=0.;self.phase='arming'
            else:self.phase='running'
            if self.stone_job:self.stone_job.started=True
            self.reason='准备执行'
    def pulse(self):
        self.lease=time.monotonic()
        self.timing.heartbeat()

    def waiting_for_reverse_frame(self, capture_stamp, now):
        end = self.reverse_pulse_end
        if end is None or now < end:
            return False
        if capture_stamp is not None and end < capture_stamp <= now:
            return False
        self.command = [0.,0.]
        self.axes = (0,0,0,0)
        self.command_deadline = 0.
        self.driver.zero()
        self.reason = self.motion_note = '倒车指令已回中，等待停车后拍摄的新画面'
        return True

    def steering_coasts_to_target(self,state,imu,now):
        target=self.command_target_articulation
        if right_turn_coasts_to_target(self.command,target,state[3],imu):
            return True
        coast=self.cfg['navigation'].get('left_turn_coast_s',.30)
        if not left_turn_coasts_to_target(self.command,target,state[3],imu,now,coast):
            return False
        if self.controller.stop_turn_target is not None:
            self.controller.stop_turn_pulse.neutral(now)
        self.motion_note='左转提前回中，等待余转结束'
        return True

    def publish_motion(self, state, imu, now):
        """One output tick. The serial worker independently expires the same lease."""
        if self.phase!='running':
            self.driver.zero()
            return
        if self.hold_if_due(state,now):
            return
        if now >= self.command_deadline:
            self.axes=ZERO
            self.command=[0.,0.]
            self.driver.zero()
            return
        self.command=list(self.controller.limit_stopped_turn_output(self.command,now))
        self.axes=axes_from_command(self.command,self.settings,
                                    stopped_turn=self.controller.stop_turn_target is not None)
        steering=self.controller.steering
        reached=steering.angle_reached(state[3])
        if reached or self.steering_coasts_to_target(state,imu,now):
            self.axes=(self.axes[0],0,0,0)
            self.command[1]=0.
        job=self.stone_job
        deadline=self.command_deadline
        if (self.axes[0]>0 and job and job.started and getattr(job,'slow_approach',False)
                and job.stage in ('navigation','alignment_navigation')):
            required=(self.axes[1]!=0 or not reached or self.command_target_articulation != steering.target_angle)
            deadline=min(deadline,job.approach_drive_deadline(now,steering_required=required))
            if now>=deadline:
                self.axes=ZERO
                self.motion_note='接近石堆，等待新的定位画面'
        if self.allow_steering(state,now):
            self.driver.worker.update(self.axes,deadline=deadline)

    def supervise(self):
        """50ms safety/output service, independent of blocking MPC calculations.

        Only this loop renews the serial worker lease while navigating. It checks
        page and sensor freshness on every tick; a stale solution outputs neutral,
        never indefinitely replays an old motion command. The existing 350ms
        worker watchdog and MCU watchdog remain unchanged.
        """
        while not self.stop_event.wait(.05):
            with self.timing.lock_wait(self.lock, 'supervise', 'tick'):
                self.driver.poll()
                try:
                    if self.phase not in ('arming','running','replanning','waiting_imu','waiting_vision','replanning_recovery','waiting_replan','replanning_route','work_wait','work_arming','work_pulse','waiting_controller'):
                        self.driver.zero();continue
                    now=time.monotonic()
                    if self.page_heartbeat_expired():raise ValueError('页面心跳中断，已停车')
                    if self.phase=='waiting_controller':
                        self.service_write_recovery(now);continue
                    if self.driver.write_timeout_at is not None and self.begin_write_recovery(now):
                        continue
                    if self.stone_job and self.stone_job.started and self.stone_job.stage=='work':
                        self.service_stone_work(now);continue
                    if self.route_pending:
                        if self.mode=='real':
                            if self.driver.first_fault or self.driver.state.get('state') in ('fault','disconnected'):
                                raise ValueError('停车重规划期间控制器故障或断开，已取消自动恢复')
                        imu=self.imu.snapshot() if self.mode=='real' else None
                        state=self.measured(imu=imu,observe_work=False)[0] if imu is not None else self.current()
                        self.service_route_replan(state,time.monotonic(),imu);continue
                    if self.mode!='real':continue
                    if self.phase in ('waiting_imu','waiting_vision','replanning_recovery'):
                        self.driver.zero()
                        if not self.resume_after_sensor:continue
                        if self.driver.first_fault:raise ValueError('等待期间控制器故障：'+self.driver.first_fault)
                        if self.driver.state.get('state') in ('disconnected','fault'):
                            raise ValueError('等待期间控制器连接中断，已取消自动恢复')
                    imu=self.imu.snapshot()
                    state,*_=self.measured(imu=imu)
                    if self.driver.first_fault:
                        raise ValueError('控制器停止：'+self.driver.first_fault)
                    if self.check_route(state,imu=imu):continue
                    if self.phase=='replanning_recovery':
                        if self.driver.state.get('state')!='ready':raise ValueError('恢复重规划期间控制器未保持回中状态')
                        checked_at=time.monotonic()
                        if self.replan_measurement_ready(imu,checked_at):
                            self.apply_checked_plan(state,checked_at)
                        continue
                    if self.phase in ('waiting_imu','waiting_vision'):
                        self.resume_sensor_task(state,now);continue
                    controller_state=self.driver.state.get('state')
                    if self.phase=='arming':
                        if controller_state not in ('ready','arming','armed'):
                            raise ValueError('使能失败：'+str(self.driver.state))
                        if self.arm_started is not None and now-self.arm_started>1.:
                            raise ValueError('使能流程超时，已停车')
                        self.driver.zero()
                        if controller_state=='ready' and not self.driver.worker.stop_request.is_set() and now-self.arm_requested_at>.15:
                            self.driver.worker.request('arm');self.arm_requested_at=now
                        continue
                    if controller_state!='armed':
                        raise ValueError('控制器取消使能：'+str(self.driver.state.get('reason',controller_state)))
                    if self.solve_started is not None and now-self.solve_started>self.solve_timeout:
                        raise ValueError('控制计算超过2秒，已停车')
                    self.publish_motion(state,imu,time.monotonic())
                except Exception as e:self.handle_runtime_error(e)
    def loop(self):
        while not self.stop_event.wait(.1):
            now=time.monotonic()
            with self.timing.lock_wait(self.lock, 'loop', 'tick'):
                active=self.phase in ('running','arming','replanning');mode=self.mode;ticket=self.epoch
            try:
                if not active:
                    continue
                if self.page_heartbeat_expired():raise ValueError('页面心跳中断，已停车')
                if self.task_started is not None and now-self.task_started>self.cfg['navigation']['episode_seconds']:
                    raise ValueError('导航任务超过允许时长，已停车')
                if mode=='real':
                    imu=self.imu.snapshot()
                    position_stamp = imu.get('position_capture_monotonic_s')
                    vision = None
                    if position_stamp is None:
                        vision = self.vision.snapshot()
                        position_stamp = vision.get('capture_monotonic_s')
                    state,loader,front,rear=self.measured(vision=vision,imu=imu)
                    self.posture=loader.get('state')
                    forward=[math.cos(state[2]),math.sin(state[2])]
                    if isinstance(self.localization,SpiNavigation):
                        velocity=imu['velocity_world_m_s']
                        if velocity is not None:
                            self.speed=float(np.dot(velocity[:2],forward))
                    else:
                        captured=self.vision.snapshot().get('capture_epoch',0.)
                        if self.last_real and captured-self.last_real[0]>.05:
                            dt=captured-self.last_real[0];d=state[:2]-self.last_real[1][:2]
                            self.speed=float(np.dot(d,forward)/dt)
                        self.last_real=(captured,state.copy())
                    if self.phase=='arming':
                        with self.timing.lock_wait(self.lock, 'loop', 'arming'):
                            if ticket!=self.epoch:continue
                            if self.driver.state.get('state')=='armed':self.phase='running'
                            elif self.driver.state.get('state') not in ('ready','arming'):raise ValueError('使能失败：'+str(self.driver.state))
                        continue
                    if self.driver.state.get('state')!='armed':
                        raise ValueError('控制器停止：'+str(self.driver.first_fault or self.driver.state.get('reason')))
                    stamp=imu['sample_monotonic_s']
                    rates=[math.radians(c['heading_rate_deg_s']) for c in (front,rear)]
                    self.controller.steering.observe([{'kind':'imu','time':stamp,
                        'measurement_time':stamp-max(0.,float(imu.get('alignment_source_delay_s',0.))),
                        'front':{'gyro':[0,0,rates[0]]},
                        'rear':{'gyro':[0,0,rates[1]]}}],[0.,0.])
                else:
                    state=self.sim.copy();self.speed=self.sim_speed
                    self.controller.steering.observe([{'kind':'imu','time':now,'front':{'gyro':[0,0,0.]},
                        'rear':{'gyro':[0,0,-self.sim_rate]}}],[0.,0.])
                with self.timing.lock_wait(self.lock, 'loop', 'route_check'):
                    if ticket!=self.epoch:continue
                    if mode=='real' and self.phase=='running' and self.service_shift(
                            state,imu,position_stamp,time.monotonic()):continue
                    if mode=='real' and self.waiting_for_reverse_frame(position_stamp,time.monotonic()):continue
                    if self.check_route(state,imu=imu if mode=='real' else None):continue
                if self.phase=='replanning':
                    continue
                distance=float(np.linalg.norm(state[:2]-self.goal[:2]));yaw_error=abs(wrap(state[2]-self.goal[2]))
                if self.stone_job and self.stone_job.started:
                    with self.timing.lock_wait(self.lock, 'loop', 'stone_task'):
                        if ticket!=self.epoch:continue
                        if self.goal_region is not None:
                            if not isinstance(self.goal_region,StoneRegion) and distance<.035 and not self.goal_region.accepts(state):
                                self.request_replan(state,ticket);continue
                        elif self.stone_job.stage=='alignment_navigation' and distance<.04 and yaw_error<math.radians(3.5):
                            self.begin_stone_work(state);continue
                        if not self.stone_job.leaving_inner_on_replan and self.stone_job.arrived(state):
                            self.begin_stone_work(state, position_stamp=position_stamp if mode=='real' else None);continue
                        if (self.goal_region is None and self.stone_job.tip_offset is not None and
                                np.linalg.norm(self.stone_job.tip-self.stone_job.target)
                                <= self.stone_job.cfg['arrival_tolerance_m']):
                            self.begin_stone_work(state, trigger='position_reached_check_alignment');continue
                        if not isinstance(self.goal_region,StoneRegion) and distance<.04 and yaw_error<math.radians(3.5):
                            self.goal=self.stone_job.pivot_goal(state)
                            self.request_replan(state,ticket);continue
                elif self.goal_region is None and distance<.04 and yaw_error<math.radians(3.5):
                    with self.lock:
                        if ticket == self.epoch and self.phase == 'running':
                            self.stop('已到达目标位置与朝向',phase='arrived')
                    continue
                if self.motion_anchor is None or np.linalg.norm(state[:2]-self.motion_anchor[:2])>.008 or abs(wrap(state[2]-self.motion_anchor[2]))>.03 or abs(state[3]-self.motion_anchor[3])>.03:
                    self.motion_anchor=state.copy();self.motion_at=now
                elif now-self.motion_at>6:
                    self.request_replan(state,ticket);continue
                with self.timing.lock_wait(self.lock, 'loop', 'solve_begin'):
                    if ticket!=self.epoch or self.phase!='running':continue
                    self.solve_started=time.monotonic()
                try:
                    command=self.controller.control(state,self.goal,self.speed,.015,time.monotonic(),
                                                    simulate_drive=(mode=='simulation'))
                finally:
                    with self.timing.lock_wait(self.lock, 'loop', 'solve_end'):self.solve_started=None
                # Recheck the epoch and measured data after a potentially slow MPC calculation.
                with self.timing.lock_wait(self.lock, 'loop', 'apply_command'):
                    if ticket!=self.epoch or self.phase!='running':continue
                    if self.page_heartbeat_expired():raise ValueError('控制计算期间页面失联，已停车')
                    if mode=='real':
                        fresh_imu=self.imu.snapshot()
                        fresh_state=self.measured(imu=fresh_imu)[0]
                        output_now = time.monotonic()
                        if self.hold_if_due(fresh_state,output_now):continue
                        if self.waiting_for_reverse_frame(position_stamp,output_now):continue
                        if self.region_arrival(fresh_state,fresh_imu):continue
                    if self.controller.last_result.get('shift_stop'):
                        if mode=='real':
                            self.begin_shift(self.controller.change_point(state),fresh_state,output_now)
                        else:
                            self.guard_replan(state,time.monotonic(),'仿真越过换向点')
                        continue
                    if getattr(self.controller,'last_result',{}).get('safe') is False:
                        self.check_route(state,predicted_outside=True);continue
                    self.command=[float(v) for v in command];self.pose=state.tolist()
                    if hasattr(self.controller,'limit_stopped_turn_output'):
                        self.command=list(self.controller.limit_stopped_turn_output(self.command,time.monotonic()))
                        command=self.command
                    self.motion_note=''
                    turn_state=getattr(self.controller,'last_result',{}).get('stop_turn_state')
                    if turn_state in ('waiting_stop','turning','turn_complete','waiting_turn_feedback','stop_requested','pulse_neutral'):
                        self.motion_note={'waiting_stop':'先停车，等待视觉确认停止','turning':'保持停车，脉冲调整转向','turn_complete':'转向到位，准备恢复行驶','waiting_turn_feedback':'转向已回中，等待新IMU反馈稳定','stop_requested':'行走回中，进入停车转向','pulse_neutral':'转向脉冲结束，回中间隔'}[turn_state]
                    if mode=='real':
                        if self.limit_shift_output(fresh_state,output_now):continue
                        self.command_target_articulation=getattr(self.controller,'last_result',{}).get('target_articulation_rad')
                        if self.command[0]>0 and not self.controller.fixed_forward_in_bounds(
                                fresh_state,self.command[1],.015,self.command_ttl):
                            self.check_route(fresh_state,predicted_outside=True)
                            continue
                        if self.steering_coasts_to_target(fresh_state,fresh_imu,output_now):
                            self.command[1] = 0.
                        command = self.command
                        self.axes=axes_from_command(command,self.settings,
                            stopped_turn=getattr(self.controller,'stop_turn_target',None) is not None)
                        self.command_deadline = output_now + self.command_ttl
                        if self.axes[0]<0:
                            if self.reverse_pulse_end is None or output_now>=self.reverse_pulse_end:
                                duration = 3. if isinstance(self.goal_region, HomeRegion) else 1.
                                self.reverse_pulse_end = output_now + duration
                            self.command_deadline = min(self.command_deadline, self.reverse_pulse_end)
                            if self.shift_deadline is not None:
                                self.command_deadline=min(self.command_deadline,self.shift_deadline)
                        elif self.axes[0]>0:
                            self.reverse_pulse_end = None
                    else:
                        self.sim_speed=float(command[0])*self.cfg['navigation']['nominal_drive_speed']
                        self.sim=advance(state,self.sim_speed,float(command[1])*.35,.1,self.cfg['geometry'])
                        self.sim_rate=float(self.sim[3]-state[3])/.1
                    motion=self.motion_status(time.monotonic())
                    self.reason=motion['label']+' · '+motion['detail']
                    self.log.write(json.dumps({'timestamp_utc':time.time(),'monotonic_s':time.monotonic(),
                        'mode':mode,'pose':state.tolist(),'mpc':getattr(self.controller,'last_result',{}),
                        'motion':motion,'shift_cutoff_s':self.shift_deadline,
                        'path_index':getattr(self.controller,'index',0),
                        'path_error_m':path_distance(state[:2],self.path,getattr(self.controller,'index',0)),
                        'vision_delay':imu.get('vision_delay') if mode=='real' else None,
                        'steering':self.controller.steering.diagnostics() if hasattr(self.controller.steering,'diagnostics') else None,
                        'steering_command_voltage_v':target_voltage(1,self.axes[1]) if mode=='real' else None,
                        'stop_turn_state':getattr(self.controller,'last_result',{}).get('stop_turn_state'),
                        'stop_turn_pulse':getattr(self.controller,'last_result',{}).get('stop_turn_pulse'),
                        'command':self.command,'axes':self.axes,'goal':self.goal.tolist()},allow_nan=False)+'\n')
            except Exception as e:
                with self.timing.lock_wait(self.lock, 'loop', 'error'):
                    if ticket==self.epoch:self.handle_runtime_error(e)
    def snapshot(self):
        try:
            measurement=self.measured(observe_work=False) if isinstance(self.localization,SpiNavigation) else self.measured()
            real=measurement[0].tolist();real_error=None
        except Exception as e:real=None;real_error=str(e)
        # Visual frame directions are display-only. In particular no visual
        # articulation estimate is supplied to planning, tracking or steering.
        vision=self.vision.snapshot();loaders=vision.get('loaders',[]);visual_heading=None
        if len(loaders)==1 and (isinstance(self.localization,SpiNavigation) or
                0<=time.time()-vision.get('capture_epoch',0)<=self.settings['vision_max_age_s']):
            visual_heading=loaders[0].get('frame_heading')
        map_stones = []
        for stone in vision.get('stones', []):
            xy = stone_point(stone.get('position'))
            if xy is not None:
                map_stones.append({'index': stone.get('index'), 'xy': xy.tolist()})
        with self.lock:
            approach=self.goal_region if hasattr(self.goal_region,'arcs') else None
            if self.phase=='collecting' and map_stones and (real is not None or len(map_stones)==1):

                center=(map_stones[0] if real is None else min(map_stones,key=lambda item:math.dist(item['xy'],real[:2])))['xy']
                try: approach=StoneRegion(center,self.polygon,self.cfg['geometry'])
                except ValueError: pass
            motion=self.motion_status(time.monotonic(), self.sim if self.mode=='simulation' else real)
            reason=motion['label']+' · '+motion['detail'] if motion else self.reason
            return {'epoch':self.epoch,'map_stones':map_stones,'mode':self.mode,'phase':self.phase,'reason':reason,
                'motion':motion,'goal':None if self.goal is None else self.goal.tolist(),
                'stone_radius_m':StoneRegion.radius, 'approach_region':approach.snapshot() if approach is not None else None,
                'stone_task':None if self.stone_job is None else self.stone_job.snapshot(),
                'path':None if self.path is None else self.path.tolist(),'pose':self.sim.tolist() if self.mode=='simulation' else real,
                'real_pose':real,'real_error':real_error,'posture':self.posture,'command':self.command,'axes':self.axes,
                'localization':self.localization.status(),
                'loader_selection':self.loader_selector.status(),
                'auto_resume_after_sensor':self.resume_after_sensor,'path_index':getattr(self.controller,'index',None),
                'route_replan_pending':self.route_pending,'route_replan_count':self.route_replans,
                'last_route_issue':copy.deepcopy(self.last_route_issue),
                'recovery_replan_count':self.recovery_replans,
                'vision_position':vision_position_details(vision),'last_vision_position_issue':copy.deepcopy(self.last_sensor_issue),
                'steering':self.controller.steering.diagnostics() if self.controller and hasattr(self.controller.steering,'diagnostics') else None,
                'stop_turn_threshold_deg':math.degrees(getattr(self.controller,'stop_turn_threshold_rad',0.)),
                'steering_command_voltage_v':target_voltage(1,self.axes[1]),
                'visual_heading_pose':visual_heading,'visual_heading_role':'display_only',
                'controller':copy.deepcopy(self.driver.state),'first_controller_fault':self.driver.first_fault,
                'can_reset_timeout':self.driver.can_reset_timeout(), 'reset_pending':self.driver.reset_pending,
                'reset_message':self.driver.reset_message,
                'command_valid_remaining_s':max(0.,self.command_deadline-time.monotonic()),
                'field_polygon':self.polygon.tolist(),'output':str(self.output),'replan_count':self.replans}
    def close(self):
        self.stop('服务关闭');self.stop_event.set();self.guard_thread.join(timeout=2)
        self.thread.join(timeout=3);self.planner_process.close()
        self.localization.close();self.driver.close();self.log.close()
        self.timing.close()

