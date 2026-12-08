"""Operator-selected stages, serviced by the existing mission and output threads."""
import time
import copy
from artic_nav.goal_region import HomeRegion
from artic_nav.geometry import within_boundary

import numpy as np

from artic_nav.steering import SteeringFeedback
from stone_task import DEFAULTS, TimedWorkJob


class ManualWorkJob(TimedWorkJob):
    requires_stone_alignment = False
    tip_offset = None

    def __init__(self, engine, stage, now):
        self.cfg = {**DEFAULTS, **engine.settings.get('stone_task', {})}
        if stage == 2:
            self.cfg.update(work_signal_seconds=3., forward_seconds=1.)
        self.reset_work()
        self.started = True
        self.stage = 'work'
        self.work_started = now
        self.steering = SteeringFeedback(engine.cfg)
        self.last_posture = None
        self.last_reason = ''

    def snapshot(self):
        return dict(manual_work=True, stage=self.stage, started=self.started, work_step=self.work_step,
                    posture=self.last_posture, action=self.action, reason=self.last_reason,
                    work_pulses=self.pulses, work_signal_elapsed_s=self.work_signal_elapsed,
                    work_signal_seconds=self.cfg['work_signal_seconds'],
                    forward_elapsed_s=self.forward_elapsed, completion_basis='timed_command')


class ManualStages:
    manual_stage = pending_stop = manual_target = manual_stone = None

    def select_stage(self, stage):
        if type(stage) is not int or stage not in (1, 2, 3, 4):
            raise ValueError('请输入 1 到 4')
        e = self.engine
        with e.lock:
            if e.mode != 'real':
                raise ValueError('手动任务需要实车模式')
            if (self.manual_target is None and e.goal is not None
                    and self.manual_stage is None and e.phase in ('planned', 'arming', 'running')
                    and self.fsm.state not in ('RETURN_HOME', 'HIGH_UNLOAD')):
                self.manual_target = e.goal.copy()
            if getattr(e.stone_job,'region',None) is not None:
                self.manual_stone = e.stone_job
                self.manual_target = np.array([*e.stone_job.target, e.stone_job.heading])
            self.cancel('切换手动任务')
            if e.phase == 'collecting':
                e.vision.collection_start.value = 0.
                e.localization.cancel_acquisition()
            e.driver.poll()
            requested = time.monotonic()
            e.stop('切换任务，等待控制器回中')
            e.goal_region = None
            e.path = e.goal = e.controller = None
            e.stone_job = self.job = None
            if stage == 1 and self.manual_target is None:
                raise ValueError('尚无目标点，请先 plan 或在地图指定目标')
            if stage == 3 and self.home is None:
                raise ValueError('本轮尚未记录出发位置')
            if e.driver.first_fault or e.driver.state.get('state') in ('fault', 'disconnected'):
                raise ValueError('请先连接控制器并确认故障已解除')
            self.fsm = type(self.fsm)()
            self.fsm.transition('SWITCHING')
            self.manual_stage = stage
            self.pending_stop = (requested, e.epoch)
            self.last_stop_request = requested
            self.neutral_since = None
            self.active = self.authorized = True
            self.reason = e.reason
            e.pulse()
            e.stone_event('manual_stage_selected', stage=stage, epoch=e.epoch)

    def tick_manual(self):
        e = self.engine
        now = time.monotonic()
        if now - e.lease > .8:
            raise ValueError('手动任务心跳中断')
        if e.driver.first_fault or e.driver.state.get('state') in ('fault', 'disconnected'):
            raise ValueError('手动任务期间控制器故障或断开')
        if self.pending_stop is not None:
            requested, epoch = self.pending_stop
            if epoch != e.epoch or e.phase != 'stopped':
                self.cancel('切换已取消')
                return
            if self.manual_stage != 2 and now - requested > 2.:
                raise ValueError('切换取消，控制器未及时确认停车回中')
            state = e.driver.state
            ack = any(item['kind'] == 'rx' and item['value'] == 'OK STOP'
                      and item['time'] >= requested for item in e.driver.events)
            neutral = (state.get('state') == 'ready' and state.get('output_known')
                       and (state.get('last_ack') or 0.) >= requested
                       and tuple(state.get('ack_axes') or ()) == (0, 0, 0, 0)
                       and not e.driver.worker.stop_request.is_set())
            if self.manual_stage == 2:
                if not neutral or (not ack and self.neutral_since is None):
                    self.neutral_since = None
                    self.reason = '任务2主动回中，等待四路零输出确认'
                    # Let the serial worker finish each STOP/STATUS handshake and watchdog.
                    if (now - self.last_stop_request >= .8 and state.get('state') != 'stopping'
                            and not e.driver.worker.stop_request.is_set()):
                        e.driver.zero(disarm=True)
                        self.last_stop_request = now
                        self.pending_stop = (now, epoch)
                    return
                if self.neutral_since is None:
                    self.neutral_since = now
                stable = e.settings.get('stone_task', {}).get('stop_stable_s', DEFAULTS['stop_stable_s'])
                settled_at = self.neutral_since + stable
                self.reason = '四路已回中，等待稳定后的视觉位置'
                if now < settled_at:
                    return
                vision = e.vision.snapshot()
                imu = e.imu.snapshot()
                if imu.get('vision_position_stale'):
                    return
                if imu.get('data_origin') == 'vision_xy':
                    capture = imu.get('position_capture_monotonic_s')
                else:
                    capture = vision.get('capture_monotonic_s')
                    if capture is None and vision.get('capture_epoch'):
                        capture = time.monotonic() + (vision['capture_epoch'] - time.time())
                if capture is None or not settled_at <= capture <= time.monotonic():
                    return
                pose = np.array(e.measured(vision, imu, observe_work=False)[0], copy=True)
            else:
                if not (neutral and ack):
                    return
                pose = np.array(e.current(), dtype=float, copy=True)
            self.pending_stop = None
            if pose.shape != (4,) or not np.isfinite(pose).all():
                raise ValueError('当前车辆位姿无效')
            if self.home is None:
                self.initial_pose = pose.copy()
                self.home = pose[:3].copy()
                e.stone_event('mission_start_pose_captured', initial_pose=pose.tolist(), return_goal=self.home.tolist())
            stage = self.manual_stage
            entry={1:'NAVIGATE_STONE', 2:'NAVIGATE_STONE' if self.manual_stone is not None and not self.manual_stone.region.accepts(pose) else 'LOW_UNLOAD',
                   3:'RETURN_HOME', 4:'HIGH_UNLOAD'}
            self.fsm.transition(entry[stage])
            if stage in (1, 3):
                goal = self.manual_target if stage == 1 else self.home
                self.plan_stop_requested = time.monotonic()
                self.plan_stop_confirmed = False
                region = HomeRegion(goal) if stage == 3 else getattr(self.manual_stone,'region',None)
                if region is not None and region.accepts(pose) and within_boundary(pose,e.cfg):
                    e.phase,e.reason='arrived','已在目标区域，保持回中'
                else:
                    if region is None:
                        e.set_goal(goal.copy())
                    else:
                        e.set_goal(goal.copy(),region=region)
                    self.waiting_plan = True
            elif stage == 2 and self.manual_stone is not None:
                # Same measured alignment and bounded retry as automatic loading;
                # keep the operator's shorter device-output intervals.
                job=copy.copy(self.manual_stone)
                job.cfg=dict(job.cfg,work_signal_seconds=3.,forward_seconds=1.)
                job.reset_work()
                self.job=e.stone_job=job
                e.goal_region=job.region
                job.started=True
                e.begin_stone_work(pose,trigger='manual_load_after_neutral',neutral_since=self.neutral_since)
            else:
                job = ManualWorkJob(e, stage, now)
                self.job = e.stone_job = job
                step = 'low_unload' if stage == 2 else 'high_unload'
                e.stone_step(step, pose, now, e.vision.snapshot().get('capture_epoch', 0.),
                             neutral_since=self.neutral_since if stage == 2 else None)
            self.reason = '执行手动任务 '+str(stage)
            return
        if e.phase in ('fault', 'failed', 'stopped', 'idle'):
            self.cancel(e.reason)
        elif self.waiting_plan and e.phase in ('planning', 'planned'):
            # set_goal requests STOP again; a short plan can finish before that reply.
            e.driver.poll()
            if not self.plan_stop_confirmed:
                self.plan_stop_confirmed = any(
                    row['kind'] == 'rx' and row['value'] == 'OK STOP'
                    and row['time'] >= self.plan_stop_requested for row in e.driver.events)
            if not self.plan_stop_confirmed and now - self.plan_stop_requested > 2.:
                raise ValueError('规划时未收到控制器停车确认')
            state = e.driver.state
            if (e.phase == 'planned' and self.plan_stop_confirmed and state.get('state') == 'ready'
                    and (state.get('last_ack') or 0.) >= self.plan_stop_requested):
                e.start()
                self.waiting_plan = False
        elif e.phase == 'arrived':
            self.fsm.transition('DONE')
            self.active = self.authorized = False
            self.reason = '手动任务完成，已请求停车回中'
            e.stone_event('manual_stage_completed', stage=self.manual_stage)
        elif self.manual_stage == 2:
            state = {'straighten':'STRAIGHTEN','alignment_plan':'NAVIGATE_STONE','alignment_retry':'NAVIGATE_STONE','low_unload':'LOW_UNLOAD', 'forward':'FORWARD_INSERT', 'high_load':'HIGH_LOAD'}.get(self.job.work_step)
            if state:
                self.fsm.transition(state)
