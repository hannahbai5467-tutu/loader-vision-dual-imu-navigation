"""Full loader work sequence; delegates all motion and protection to original Engine.
The existing stone task owns straighten/low-unload/forward/high-load. This FSM
drives to the unloading area and parks in P3 after unloading.
"""
import threading
import time
import numpy as np


class WorkStateMachine:
    STAGES=('SWITCHING','IDLE','NAVIGATE_STONE','STRAIGHTEN','LOW_UNLOAD','FORWARD_INSERT','HIGH_LOAD',
            'NAVIGATE_UNLOAD','HIGH_UNLOAD','NAVIGATE_P3','PAUSED','DONE','CANCELLED')
    def __init__(self):self.state='IDLE';self.history=[]
    def transition(self,state):
        if state not in self.STAGES:raise ValueError('Unknown work stage')
        if self.state in ('DONE','CANCELLED') and state!=self.state:raise ValueError('Finished mission cannot resume')
        if state!=self.state:self.history.append((self.state,state));self.state=state
    def cancel(self):
        if self.state!='DONE':self.transition('CANCELLED')


from manual_stages import ManualStages
from copy import copy
from artic_nav.goal_region import HomeRegion, P3Region
from artic_nav.geometry import within_boundary


class MissionRuntime(ManualStages):
    @property
    def manual_stone(self):
        return self._manual_stone

    @manual_stone.setter
    def manual_stone(self, job):
        # Manual stages keep their original distance-dependent tolerances.
        if getattr(job, 'region', None) is not None:
            job = copy(job)
            job.region = copy(job.region)
            job.region.automatic_approach = False
        self._manual_stone = job

    def __init__(self,engine,config):
        self.engine=engine;self.cfg=config;self.fsm=WorkStateMachine();self.active=False
        engine.work_mission=self
        self.paused_stage=None
        self.authorized=False;self.reason=None;self.job=None;self.home=None;self.initial_pose=None;self.waiting_plan=False
        self.manual_stage = self.pending_stop = self.manual_target = None
        self.manual_stone = None
        self.stop_event=threading.Event();self.thread=threading.Thread(target=self.run,daemon=True,name='loader work stages')
        self.thread.start()

    def reset_scene(self):
        self.manual_stone = self.manual_target = self.initial_pose = self.home = None

    def prepare(self):
        e=self.engine
        with e.lock:
            self.cancel('new mission');self.fsm=WorkStateMachine()
            self.reset_scene()
            e.prepare_stone_task();self.job=e.stone_job;self.active=True;self.authorized=False
            self.fsm.transition('NAVIGATE_STONE');self.reason='全流程已准备，使用原启动按钮开始'

    def cancel(self,reason='cancelled'):
        self.manual_stage = self.pending_stop = None
        self.paused_stage = None
        self.active=False;self.authorized=False;self.waiting_plan=False;self.reason=reason;self.fsm.cancel()

    def pause(self, reason):
        if self.fsm.state in ('PAUSED', 'CANCELLED', 'DONE'):
            return
        self.paused_stage = self.fsm.state
        self.fsm.transition('PAUSED')
        self.active = self.authorized = self.waiting_plan = False
        self.reason = reason

    def start(self):
        """Capture once, before the first motion; resumed legs never overwrite it."""
        e=self.engine
        with e.lock:
            if self.manual_stage is not None:
                raise ValueError('请用数字切换手动任务，或重新 plan 后 start')
            pose=np.array(e.current(),dtype=float,copy=True) if self.active and not self.authorized else None
            if pose is not None and (pose.shape!=(4,) or not np.isfinite(pose).all()):
                raise ValueError('当前初始位置或朝向无效')
            e.start()
            if pose is not None:
                if getattr(self.job,'region',None) is not None:
                    self.manual_stone=self.job
                self.manual_target = e.goal.copy() if getattr(e, 'goal', None) is not None else None
                self.record_start_pose(pose)
                self.authorized=True
                self.reason='已记录本次出发位置和朝向'

    def record_start_pose(self, pose):
        self.initial_pose = pose.copy()
        top_right = max(self.engine.polygon, key=lambda xy: xy[0] + xy[1])
        self.home = np.array([*top_right, pose[2]])
        self.engine.stone_event('mission_start_pose_captured', initial_pose=pose.tolist(),
                                return_goal=self.home.tolist())

    def navigate(self, goal, pose=None):
        region=HomeRegion(goal)
        if pose is None:
            pose = self.engine.current()
        if region.accepts(pose) and within_boundary(pose,self.engine.cfg):
            self.engine.goal_region=region
            self.engine.goal=np.asarray(goal).copy()
            self.engine.path=self.engine.controller=None
            self.engine.stop('已进入右上角卸载点40厘米范围',phase='arrived',preserve_task=True)
            self.waiting_plan=False
        else:
            self.plan_stop_requested = time.monotonic()
            self.plan_stop_confirmed = False
            self.engine.set_goal(goal,region=region)
            self.waiting_plan=True
        if self.job is not None:
            self.job.started=False

    def navigate_p3(self):
        e = self.engine
        region = P3Region(e.polygon)
        self.plan_stop_confirmed = False
        e.route_replans = 0
        e.stone_job = None
        e.goal_region = region
        e.goal = region.guide.copy()
        e.path = e.controller = None
        pose = e.current()
        if not e.region_arrival(pose):
            e.request_route_replan(pose, '卸载完成，选择 P3 场内路径', 0., 0)
        self.reason = e.reason

    def tick(self):
        e=self.engine
        with e.lock:
            if not self.active:return
            if self.manual_stage is not None:
                try:
                    self.tick_manual()
                except Exception as exc:
                    e.stop(str(exc),phase='fault',preserve_task=True)
                    self.pause(str(exc))
                return
            if e.phase in ('fault','failed','stopped','idle'):
                self.pause(e.reason);return
            if not self.authorized:return
            if self.waiting_plan:
                now = time.monotonic()
                if e.page_heartbeat_expired():raise ValueError('页面心跳中断')
                ready = self.plan_stop_ready(now)
                if e.phase=='planned':
                    if not ready:
                        self.reason='返程路径已就绪，等待控制器确认停车回中'
                        return
                    e.start()
                    self.waiting_plan=False
                    self.reason='控制器已确认回中，自动执行返程'
                return
            state=self.fsm.state
            if state in ('NAVIGATE_STONE','STRAIGHTEN','LOW_UNLOAD','FORWARD_INSERT','HIGH_LOAD'):
                stage={'straighten':'STRAIGHTEN','alignment_plan':'NAVIGATE_STONE','alignment_retry':'NAVIGATE_STONE',
                       'low_unload':'LOW_UNLOAD','forward':'FORWARD_INSERT','high_load':'HIGH_LOAD'}.get(self.job.work_step)
                if stage:self.fsm.transition(stage)
                if self.job.stage=='done' and e.phase=='arrived':
                    self.fsm.transition('NAVIGATE_UNLOAD')
                    self.navigate(self.home.copy())
            elif state=='NAVIGATE_UNLOAD' and e.phase=='arrived':
                self.fsm.transition('HIGH_UNLOAD');e.stone_job=self.job
                self.job.started=True;self.job.stage='work';self.job.work_started=time.monotonic()
                self.job.pulses=0;e.stone_step('high_unload',e.current(),time.monotonic(),e.vision.snapshot().get('capture_epoch',0.))
            elif state=='HIGH_UNLOAD' and self.job.stage=='done' and e.phase=='arrived':
                self.fsm.transition('NAVIGATE_P3')
                self.navigate_p3()
            elif state=='NAVIGATE_P3' and e.phase=='arrived':
                if e.mode == 'real':
                    self.plan_stop_requested = e.goal_region.stop_requested
                    if not self.plan_stop_ready(time.monotonic(), timeout=None):
                        self.reason = 'P3 位置和车头方向满足，等待控制器确认停车'
                        return
                self.fsm.transition('DONE')
                self.active = self.authorized = False
                self.reason = '已在 P3 区域按要求停车，作业完成'

    def run(self):
        last_state=None
        while not self.stop_event.wait(.05):
            try:
                self.tick()
                with self.engine.lock:
                    if last_state!=self.fsm.state:
                        last_state=self.fsm.state;self.engine.stone_event('work_mission_state',**self.snapshot())
            except Exception as exc:
                with self.engine.lock:
                    self.engine.stop(str(exc),phase='fault',preserve_task=True)
                    self.pause(str(exc))

    def snapshot(self):return dict(state=self.fsm.state,manual_stage=self.manual_stage,active=self.active,authorized=self.authorized,reason=self.reason,
        history=list(self.fsm.history),paused_stage=self.paused_stage,
        paused_work_step=getattr(self.job,'work_step',None) if self.paused_stage else None,
        return_goal=None if self.home is None else self.home.tolist(),initial_pose=None if self.initial_pose is None else self.initial_pose.tolist())

    def close(self):
        self.cancel('service closed');self.stop_event.set();self.thread.join(timeout=2)
