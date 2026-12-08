"""Full loader work sequence; delegates all motion and protection to original Engine.
The existing stone task owns straighten/low-unload/forward/high-load. This FSM
returns to the start pose using the existing planner, then runs the timed high-unload command.
"""
import threading
import time
import numpy as np


class WorkStateMachine:
    STAGES=('SWITCHING','IDLE','NAVIGATE_STONE','STRAIGHTEN','LOW_UNLOAD','FORWARD_INSERT','HIGH_LOAD',
            'RETURN_HOME','HIGH_UNLOAD','DONE','CANCELLED')
    def __init__(self):self.state='IDLE';self.history=[]
    def transition(self,state):
        if state not in self.STAGES:raise ValueError('Unknown work stage')
        if self.state in ('DONE','CANCELLED') and state!=self.state:raise ValueError('Finished mission cannot resume')
        if state!=self.state:self.history.append((self.state,state));self.state=state
    def cancel(self):
        if self.state!='DONE':self.transition('CANCELLED')


from manual_stages import ManualStages
from artic_nav.goal_region import HomeRegion
from artic_nav.geometry import within_boundary


class MissionRuntime(ManualStages):
    def __init__(self,engine,config):
        self.engine=engine;self.cfg=config;self.fsm=WorkStateMachine();self.active=False
        self.authorized=False;self.reason=None;self.job=None;self.home=None;self.initial_pose=None;self.waiting_plan=False
        self.manual_stage = self.pending_stop = self.manual_target = None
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
        self.active=False;self.authorized=False;self.waiting_plan=False;self.reason=reason;self.fsm.cancel()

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
                self.initial_pose=pose;self.home=pose[:3].copy();self.authorized=True
                e.stone_event('mission_start_pose_captured',initial_pose=pose.tolist(),return_goal=self.home.tolist())
                self.reason='已记录本次出发位置和朝向'

    def navigate(self,goal):
        # The unmodified planner chooses forward/reverse and direction changes.
        region=HomeRegion(goal)
        pose=self.engine.current()
        if region.accepts(pose) and within_boundary(pose,self.engine.cfg):
            self.engine.goal_region=region
            self.engine.goal=np.asarray(goal).copy()
            self.engine.path=self.engine.controller=None
            self.engine.stop('已在起点40厘米内，完成返程',phase='arrived',preserve_task=True)
            self.waiting_plan=False
        else:
            self.engine.set_goal(goal,region=region)
            self.waiting_plan=True
        self.job.started=False

    def tick(self):
        e=self.engine
        with e.lock:
            if not self.active or not self.authorized:return
            if self.manual_stage is not None:
                try:
                    self.tick_manual()
                except Exception as exc:
                    e.stop(str(exc),phase='fault')
                    self.cancel(str(exc))
                return
            if e.phase in ('fault','failed','stopped','idle'):
                self.cancel('原导航已取消或故障：'+e.reason);return
            if self.waiting_plan:
                if e.phase=='planned':
                    if time.monotonic()-e.lease>.8:raise ValueError('页面心跳中断')
                    e.start();self.waiting_plan=False
                return
            state=self.fsm.state
            if state in ('NAVIGATE_STONE','STRAIGHTEN','LOW_UNLOAD','FORWARD_INSERT','HIGH_LOAD'):
                stage={'straighten':'STRAIGHTEN','alignment_plan':'NAVIGATE_STONE','alignment_retry':'NAVIGATE_STONE',
                       'low_unload':'LOW_UNLOAD','forward':'FORWARD_INSERT','high_load':'HIGH_LOAD'}.get(self.job.work_step)
                if stage:self.fsm.transition(stage)
                if self.job.stage=='done' and e.phase=='arrived':
                    self.fsm.transition('RETURN_HOME')
                    self.navigate(self.home.copy())
            elif state=='RETURN_HOME' and e.phase=='arrived':
                self.fsm.transition('HIGH_UNLOAD');e.stone_job=self.job
                self.job.started=True;self.job.stage='work';self.job.work_started=time.monotonic()
                self.job.pulses=0;e.stone_step('high_unload',e.current(),time.monotonic(),e.vision.snapshot().get('capture_epoch',0.))
            elif state=='HIGH_UNLOAD' and self.job.stage=='done' and e.phase=='arrived':
                self.fsm.transition('DONE');self.active=False;self.authorized=False;self.reason='已返回本次出发位置，高位卸载双通道定时指令已完成'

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
                    self.cancel(str(exc));self.engine.handle_runtime_error(exc)

    def snapshot(self):return dict(state=self.fsm.state,manual_stage=self.manual_stage,active=self.active,authorized=self.authorized,reason=self.reason,
        history=list(self.fsm.history),return_goal=None if self.home is None else self.home.tolist(),initial_pose=None if self.initial_pose is None else self.initial_pose.tolist())

    def close(self):
        self.cancel('service closed');self.stop_event.set();self.thread.join(timeout=2)
