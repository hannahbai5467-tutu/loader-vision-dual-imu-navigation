"""Measured stone approach and stopped work-device task; no camera or serial IO."""
import math
import time
import numpy as np
from artic_nav.goal_region import StoneRegion
from artic_nav.geometry import advance, within_boundary, wrap
from scoop_feasibility import evaluate as evaluate_scoop

DEFAULTS = {
    'standoff_m': .05, 'arrival_tolerance_m': .02, 'heading_tolerance_deg': 5.,
    'stone_motion_tolerance_m': .08,
    'stop_stable_s': .4, 'posture_confirm_frames': 2,
    'work_signal_seconds': 7., 'work_pulse_s': .15, 'work_timeout_s': 90.,
    'lift_down_v': 0., 'bucket_unload_v': 3.04,
    'lift_up_v': 3.04, 'bucket_load_v': 0.,
    'occlusion_trigger_distance_m': .20, 'forward_seconds': 2.5,
    'straight_tolerance_deg': 1., 'straight_restart_deg': 3.,
    'aim_tolerance_m': .05,
}
LABELS = ('low_load', 'low_unload', 'high_load', 'high_unload')
FORWARD_BEFORE_RECENTER_S = 1.
# Keep the measured approach target 25 mm inside the outer planning circle.
SCOOP_STOP_TARGET_M = StoneRegion.stopped_max - .025
# Five outside-ring stops on Dec 3 closed by at most 0.0111 m from the
# trigger frame to the settled pose. Round up for the near-pile estimate.
MAX_SCOOP_LAG_ADVANCE_M = .012


class StoneVisionUnavailable(ValueError):
    def __init__(self, message):
        super().__init__(message)
        self.details = {'issue': 'stone_task_observation_unavailable', 'reason': message}


class StoneTargetUnavailable(StoneVisionUnavailable):
    """Only a missing/moved stone, after current vehicle and IMU validation."""
    pass


def point(location):
    if not isinstance(location, dict) or location.get('valid') is not True:
        return None
    value = np.asarray(location.get('ground_xy_m'), float)
    return value if value.shape == (2,) and np.isfinite(value).all() else None


def bucket_tip(loader):
    """Both endpoints must be current and valid; never reuse a previous frame."""
    points = {p.get('id'): p for p in loader.get('keypoints', [])}
    for a, b, source in ((3, 4, '3_4'), (1, 2, '1_2_substitute')):
        pa, pb = point(points.get(a)), point(points.get(b))
        if pa is not None and pb is not None:
            return (pa + pb) / 2, source
    raise StoneVisionUnavailable('铲斗3/4号点不完整，1/2号替代点也不完整；停车等待新视觉帧')


def rotation(yaw):
    return np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])


class TimedWorkJob:
    @property
    def insert_duration(self):
        return self.cfg['forward_seconds']

    def reset_work(self):
        self.reached_goal_xy = None
        self.rejected_scoop_pose = None
        self.scoop_pose_rejected = False
        self.scoop_check_number = 0
        self.scoop_entry = None
        self.work_started = None
        self.work_anchor = None
        self.pulses = 0
        self.action = None
        self.work_signal_elapsed = 0.
        self.work_signal_tick = None
        self.arm_started = 0.
        self.last_arm_request = 0.
        self.work_step = None
        self.forward_elapsed = 0.
        self.forward_tick = None
        self.insert_start_xy = None
        self.insert_last_sample = None
        self.straight_since = None
        self.approach_stamp = None
        self.slow_approach = False
        self.leaving_inner_on_replan = False
        self.approach_pulse_start = None
        self.approach_pulse_end = None
        self.radial_deadline = None
        self.resume_advance_s = None
        self.backoff_used = False
        self.backoff_end = None
        self.backoff_heading_tolerance = None
        self.backoff_seconds = 0.
        self.band_backoff = False
        self.band_reverse_done = False
        self.scoop_reference_state = None
        self.scoop_reference_stamp = None
        self.trigger = None
        self.alignment_plans = 0
        self.alignment_retry_at = 0.
        self.aim_error_m = None
        self.reset_observation(0., 0.)

    def reset_observation(self, now, capture):
        self.wait_since = now
        self.stop_confirmed_at = None
        self.stop_fix = None
        self.alignment_verified = False
        self.after_capture = capture
        self.last_capture = capture
        self.label = None
        self.label_count = 0


class StoneJob(TimedWorkJob):
    requires_stone_alignment = True
    check_scoop_on_arrival = False
    scoop_pose_rejected = False
    outward_scoop_start_m = None

    @property
    def insert_duration(self):
        return FORWARD_BEFORE_RECENTER_S + 1.5 if self.uses_scoop_model() else super().insert_duration

    def uses_scoop_model(self):
        return (self.check_scoop_on_arrival and self.region is not None
                and self.region.automatic_approach and self.trigger != 'manual_load_after_neutral')

    def correcting_scoop(self):
        return self.scoop_pose_rejected and self.uses_scoop_model()

    def same_rejected_pose(self, state):
        prior = self.rejected_scoop_pose
        return (prior is not None and np.linalg.norm(state[:2] - prior[:2]) <= .03
                and abs(math.remainder(state[2] - prior[2], 2*math.pi)) <= .05
                and abs(state[3] - prior[3]) <= .05)

    def faces_stone_center(self, state):
        return abs(self.region.heading_error(state)) <= math.radians(self.cfg['heading_tolerance_deg']) + 1e-9

    def scoop_correction_endpoint(self, state):
        return (self.region.accepts_stopped_position(state)
                and not self.same_rejected_pose(state)
                and self.faces_stone_center(state))

    def __init__(self, vision, loader, state, settings, tip_offset=None, field=None):
        self.cfg = dict(DEFAULTS, **settings.get('stone_task', {}))
        self.started = False
        self.stage = 'navigation'
        self.last_reason = ''
        self.tip_offset = None if tip_offset is None else np.asarray(tip_offset, float)
        self.region = None
        tip, source = self.tip_at(loader, state) if field is None else (state[:2].copy(), "pivot")
        stones = [(point(s.get('position')), s.get('index')) for s in vision.get('stones', [])]
        stones = [(xy, index) for xy, index in stones if xy is not None]
        if not stones:
            raise StoneVisionUnavailable('未识别到有效石堆中心，无法生成石堆任务')
        self.center, self.stone_index = min(stones, key=lambda s: np.linalg.norm(s[0]-tip))
        delta = self.center-tip
        if field is None and np.linalg.norm(delta) <= self.cfg['standoff_m']:
            raise ValueError('铲斗前缘已在石堆中心5cm范围内，请先重新摆放再规划')
        approach = self.center - state[:2] if self.tip_offset is not None else delta
        distance = np.linalg.norm(approach)
        if field is not None:
            self.region = StoneRegion(self.center, *field)
            seed = self.region.target(state)
            self.heading, self.target = seed[2], seed[:2]
        elif distance <= 1e-9:
            raise ValueError('铰接轴与石堆中心重合，无法确定接近方向')
        else:
            self.heading = math.atan2(approach[1], approach[0])
            self.target = self.center-self.cfg['standoff_m']*approach/distance
        self.tip, self.tip_source = tip, source
        self.last_posture = loader.get('state')
        self.reset_work()

    def tip_at(self, loader, state):
        if getattr(self,"region",None) is not None:
            return state[:2].copy(), "pivot"
        if self.tip_offset is None:
            return bucket_tip(loader)
        return state[:2] + rotation(state[2]) @ self.tip_offset, 'imu_geometry'

    def approach_pose_ok(self, state):
        direction = self.center-state[:2]
        heading_error = math.atan2(direction[1], direction[0])-state[2]
        tolerance = math.radians(self.cfg.get('arrival_angle_deg', 3.))
        return (np.linalg.norm(direction)>0 and abs(state[3])<=tolerance
                and abs(math.atan2(math.sin(heading_error), math.cos(heading_error)))<=tolerance)

    def observe_navigation(self, vision, loader):
        tip, source = (self.tip, "pivot") if self.region else bucket_tip(loader)
        centers = [point(s.get('position')) for s in vision.get('stones', [])]
        centers = [p for p in centers if p is not None]
        self.tip, self.tip_source, self.last_posture = tip, source, loader.get('state')
        if not centers or min(np.linalg.norm(p-self.center) for p in centers) > self.cfg['stone_motion_tolerance_m']:
            raise StoneTargetUnavailable('原石堆目标暂时不可见或位置变化')

    def pivot_goal(self, state):
        if self.region:
            return self.region.target(state)
        # Preserve the observed bucket offset relative to the front frame.
        offset = self.tip_offset if self.tip_offset is not None else rotation(-state[2]) @ (self.tip-state[:2])
        pivot = self.target-rotation(self.heading) @ offset
        return np.array([*pivot, self.heading])

    def approach_stop(self, state, imu, now, nominal_speed):
        radial = np.asarray(state[:2]) - self.region.center
        distance = float(np.linalg.norm(radial))
        outer = self.region.stopped_max
        stamp = imu.get('position_capture_monotonic_s')
        if stamp is None or stamp > now or (self.approach_stamp is not None and stamp < self.approach_stamp):
            return distance <= outer + 1e-9
        self.approach_stamp = stamp
        automatic_scoop = self.uses_scoop_model()
        target = SCOOP_STOP_TARGET_M if automatic_scoop else outer
        if distance <= target + 1e-9:
            return True
        if self.resume_advance_s is not None:
            if self.approach_pulse_start is None or stamp <= self.approach_pulse_start:
                # A stationary frame cannot measure speed on the new advance.
                # The duration starts when the first forward output is issued.
                self.slow_approach = True
                self.radial_deadline = None
                return False
            self.resume_advance_s = None
        # vision_xy derives velocity from two distinct capture times. Polling
        # the same delayed frame again must not create a new speed estimate.
        velocity = imu.get('velocity_world_m_s')
        closing = 0. if velocity is None else max(0., -float(radial @ velocity[:2]) / distance)
        age = now - stamp
        # Keep the original exposure age for pulse spacing and early approach.
        # Only advance the part not already replayed by the camera pose estimator.
        estimate_stamp = imu.get('position_estimate_monotonic_s', stamp)
        residual_age = max(0., now - max(stamp, estimate_stamp))
        lag_advance = closing * residual_age
        if automatic_scoop:
            lag_advance = min(lag_advance, MAX_SCOOP_LAG_ADVANCE_M)
        projected = distance - lag_advance
        # A single calibrated forward output is available. Near the pile use
        # short advances separated by a frame captured after each advance.
        self.slow_approach = projected <= outer + max(nominal_speed, closing) * (age + .25)
        self.radial_deadline = None
        if automatic_scoop and self.slow_approach:
            speed = max(nominal_speed, closing)
            if speed > 0:
                self.radial_deadline = now + max(0., projected - target) / speed
        return projected <= target

    def approach_drive_deadline(self, now, *, steering_required):
        max_duration = 1. if steering_required else 2.
        if self.approach_pulse_end is None or (self.approach_stamp is not None
                                               and self.approach_stamp >= self.approach_pulse_end):
            self.approach_pulse_start = now
            self.approach_pulse_end = now + max_duration
        elif steering_required and now < self.approach_pulse_end:
            # Shorten an active pulse when a new steering demand appears.
            # A fresh frame must be captured after the actual cutoff.
            cutoff = max(now, self.approach_pulse_start + max_duration)
            self.approach_pulse_end = min(self.approach_pulse_end, cutoff)
        if self.radial_deadline is not None:
            self.approach_pulse_end = min(self.approach_pulse_end, self.radial_deadline)
        if self.resume_advance_s is not None:
            self.approach_pulse_end = min(self.approach_pulse_end, self.approach_pulse_start + self.resume_advance_s)
        return self.approach_pulse_end

    def arrived(self, state):
        if self.region:
            if self.stage == 'alignment_navigation' and self.correcting_scoop():
                return self.scoop_correction_endpoint(state)
            return self.region.accepts(state)
        if self.tip_offset is not None:
            tip, _ = self.tip_at(None, state)
            return (np.linalg.norm(tip-self.target)<=self.cfg['arrival_tolerance_m']
                    and self.approach_pose_ok(state))
        error = (state[2]-self.heading+math.pi) % (2*math.pi)-math.pi
        if self.stage=='alignment_navigation' and abs(state[3])>math.radians(self.cfg['straight_tolerance_deg']):return False
        return (np.linalg.norm(self.tip-self.target) <= self.cfg['arrival_tolerance_m']
                and abs(error) <= math.radians(self.cfg['heading_tolerance_deg']))

    def snapshot(self):
        return {'stage': self.stage, 'started': self.started, 'stone_index': self.stone_index,
                'stone_center_m': self.center.tolist(), 'bucket_target_m': self.target.tolist(),
                'bucket_tip_m': self.tip.tolist(), 'bucket_tip_source': self.tip_source,
                'coordinate_kind': 'ground_plane_projection_not_3d',
                'bucket_error_m': float(np.linalg.norm(self.tip-self.target)),
                'posture': self.last_posture, 'work_pulses': self.pulses,
                'work_signal_elapsed_s': self.work_signal_elapsed,
                'work_signal_seconds': self.cfg['work_signal_seconds'],
                'completion_basis': 'timed_command',
                'action': self.action, 'reason': self.last_reason,
                'work_step': self.work_step, 'trigger': self.trigger,
                'forward_elapsed_s': self.forward_elapsed,
                'forward_seconds': self.insert_duration,
                'aim_error_m': self.aim_error_m, 'alignment_plans': self.alignment_plans}


class StoneTaskMixin:
    """Called under Engine.lock except the public preparation method."""
    def prepare_stone_task(self):
        with self.lock:
            if self.mode != 'real':
                raise ValueError('石堆任务需要实车模式下的新视觉和IMU数据；规划本身不驱动车辆')
            self.stop('准备石堆任务')
            vision = self.vision.snapshot()
            imu = self.imu.snapshot()
            state, loader, _, _ = self.measured(vision, imu)
            job = StoneJob(vision, loader, state, self.settings, imu.get('pivot_to_tip_m'), (self.polygon, self.cfg['geometry']))
            job.check_scoop_on_arrival = True
            self.set_goal(job.pivot_goal(state), stone_job=job)
            self.stone_event('stone_task_planned', **job.snapshot())

    def stone_event(self, event, **extra):
        import json, time
        self.log.write(json.dumps({'timestamp_utc': time.time(), 'event': event, **extra}, ensure_ascii=False)+'\n')

    def begin_stone_work(self, state, trigger='bucket_goal_reached', *, neutral_since=None, position_stamp=None):
        import time
        from artic_nav.steering import SteeringFeedback
        job = self.stone_job
        job.resume_advance_s = None
        if getattr(job,'region',None):
            now=time.monotonic()
            job.stage='work'
            if job.work_started is None:job.work_started=now
            job.trigger=job.trigger or trigger
            job.scoop_entry=trigger
            job.steering=SteeringFeedback(self.cfg)
            capture = self.vision.snapshot().get('capture_epoch', 0.)
            if job.uses_scoop_model():
                self.stone_event('stone_sequence_started', vehicle_state=state.tolist(),
                                 stop_request_monotonic_s=now, approach_capture_monotonic_s=job.approach_stamp,
                                 **job.snapshot())
                self.decide_stone_work(state, now, capture, position_stamp)
                return
            step='low_unload' if job.region.accepts(state) else 'alignment_retry'
            if job.trigger == 'manual_load_after_neutral':
                decision = self.assess_scoop(state, now, 'manual_arrival', position_stamp)
                if not decision['accepted']:
                    self.retry_stone_alignment(self.scoop_reason(decision), state, now, capture)
                    return
            if trigger == 'approach_distance_stop':
                step = 'check_stopped_heading'
            if step == 'low_unload' and job.trigger != 'manual_load_after_neutral':
                step = 'check_stopped_heading'
            self.stone_step(step,state,now,capture,
                            neutral_since=neutral_since if step=='low_unload' else None)
            self.stone_event('stone_sequence_started', vehicle_state=state.tolist(),
                             stop_request_monotonic_s=now, approach_capture_monotonic_s=job.approach_stamp,
                             **job.snapshot())
            return
        self.stop('停止导航；铰接角回零并检查石堆朝向', phase='work_wait', preserve_task=True)
        job.stage = 'work'
        if job.work_started is None:job.work_started = time.monotonic()
        job.work_step = 'straighten';job.trigger = job.trigger or trigger
        job.straight_since = None;job.steering = SteeringFeedback(self.cfg)
        job.work_anchor = state.copy()
        job.reset_observation(time.monotonic(), self.vision.snapshot().get('capture_epoch', 0.))
        self.stone_event('stone_sequence_started', vehicle_state=state.tolist(), **job.snapshot())

    def pause_stone_work(self, reason):
        import time
        self.account_stone_forward(time.monotonic(),stop=True)
        self.account_stone_signal(time.monotonic(),stop=True)
        if self.stone_job.work_step=='alignment_plan':self.stone_job.work_step='alignment_retry'
        if self.stone_job.work_step == 'backoff':
            self.stone_job.work_step = 'alignment_retry' if self.stone_job.uses_scoop_model() else 'check_stopped_heading'
            self.stone_job.backoff_end = None
            self.stone_job.band_backoff = False
            self.stone_job.band_reverse_done = False
        if reason == '车辆视觉坐标超出场地' and self.stone_job.work_step == 'check_stopped_heading':
            self.stone_job.work_step = 'alignment_retry'
        self.stop('作业暂停：'+reason+'；有效数据恢复后继续', phase='work_wait', preserve_task=True)
        self.stone_job.straight_since=None
        self.stone_job.reset_observation(time.monotonic(), self.vision.snapshot().get('capture_epoch', 0.))

    def account_stone_forward(self, now, stop=False):
        job=self.stone_job
        if job.forward_tick is not None:
            end = min(now, getattr(job, 'insert_deadline', now))
            job.forward_elapsed=min(job.insert_duration,job.forward_elapsed+max(0.,end-job.forward_tick))
            job.forward_tick=None if stop else now

    def account_stone_signal(self, now, stop=False):
        job=self.stone_job
        if job.work_signal_tick is not None:
            job.work_signal_elapsed=min(job.cfg['work_signal_seconds'],
                job.work_signal_elapsed+max(0.,now-job.work_signal_tick))
            job.work_signal_tick=None if stop else now

    def stone_step(self, step, state, now, capture, *, neutral_since=None):
        self.account_stone_forward(now,stop=True)
        self.account_stone_signal(now,stop=True)
        if neutral_since is None:
            wait_reason = {
                'check_stopped_heading': '停车复查：等待控制器回中及停车后的新视觉帧',
                'low_unload': '低位卸载：等待控制器回中稳定后使能',
                'alignment_plan': '修正路线：正在计算接近路径',
            }.get(step, '石堆作业阶段：'+step)
            self.stop(wait_reason,phase='work_wait',preserve_task=True)
        else:
            # Manual stage 2 already stopped the old task and verified the neutral interval.
            self.phase, self.reason = 'work_wait', '任务2回中完成，准备下降卸载'
        job=self.stone_job
        if step != 'backoff':
            job.band_backoff = False
        job.work_signal_elapsed=0.;job.work_signal_tick=None;job.work_step=step;job.action=None;job.work_anchor=state.copy()
        job.reset_observation(now,capture)
        if neutral_since is not None:
            job.wait_since = neutral_since
            job.work_anchor = None  # Set from the pose at the first low-unload output.
        self.stone_event('stone_step_changed',step=step,vehicle_state=state.tolist(),forward_elapsed_s=job.forward_elapsed)

    def stopped_vision_ready(self, state, now, position_stamp):
        job = self.stone_job
        self.driver.zero()
        if self.driver.state.get('state') != 'ready':
            self.reason = '停车复查：等待控制器确认回中'
            return False
        if job.stop_confirmed_at is None:
            job.stop_confirmed_at = now
        if position_stamp is None or position_stamp <= job.stop_confirmed_at:
            self.reason = '停车复查：等待回中后拍摄的第一帧定位'
            return False
        if job.stop_fix is None:
            # Use the first recognized frame after the stop. Do not wait for a
            # second confirmation frame or a stability window here.
            job.stop_fix = (position_stamp, state[:2].copy())
        return True

    def resume_stone_approach(self, state, now):
        from artic_nav.controller import MPC
        from core import path_distance

        job = self.stone_job
        region = job.region
        if (job.correcting_scoop() or job.trigger == 'manual_load_after_neutral' or self.goal_region is not region
                or self.path is None or len(self.path) < 2 or self.controller is None or self.goal is None
                or not within_boundary(state, self.cfg) or not region.inside(state)
                or math.dist(state[:2], region.center) <= region.stopped_max
                or abs(region.heading_error(state)) > region.approach_heading_tolerance(state) + 1e-9):
            return False
        index = self.controller.index
        next_index = min(index + 1, len(self.path) - 1)
        if (self.path_deviation_requires_replan(state, path_distance(state[:2], self.path, index))
                or np.any(self.path[next_index:, 4] < 0.)):
            return False

        controller = MPC(self.cfg)
        controller.set_path(self.path)
        controller.index = index
        controller.stop_turn_threshold_rad = self.controller.stop_turn_threshold_rad
        controller.forward_only = self.controller.forward_only
        self.controller = controller
        job.stage, job.work_step = 'navigation', None
        job.leaving_inner_on_replan = job.slow_approach = False
        job.approach_stamp = job.approach_pulse_start = job.approach_pulse_end = None
        job.radial_deadline = job.resume_advance_s = None
        if job.uses_scoop_model():
            distance = math.dist(state[:2], region.center)
            job.resume_advance_s = (distance - SCOOP_STOP_TARGET_M) / self.cfg['navigation']['nominal_drive_speed']
            job.slow_approach = True
        self.sensor_pause_started = job.wait_since
        self.arm_recovered_path(state, now, index, 'stone_approach_resumed_after_recheck')
        self.reason = '停稳复查后车头已对准，沿原路线继续接近石堆'
        return True

    def assess_scoop(self, state, now, stage, position_stamp=None):
        """A single JSONL record contains the input, every check, and the actual result."""
        job = self.stone_job
        goal = (getattr(job, 'target', None) if job.trigger == 'manual_load_after_neutral'
                else getattr(self, 'goal', None))
        decision = evaluate_scoop(
            state, job.center, goal_xy=goal, inside_field=job.region.inside(state),
            boundary_ok=within_boundary(state, self.cfg),
            repeated_pose=job.correcting_scoop() and job.same_rejected_pose(state),
            use_model=job.uses_scoop_model())
        job.scoop_check_number += 1
        decision.update(monotonic_s=now, position_capture_monotonic_s=position_stamp,
                        stone_index=job.stone_index, check_stage=stage, check_number=job.scoop_check_number,
                        trigger=job.scoop_entry or job.trigger, alignment_plans=job.alignment_plans,
                        final=not decision['accepted'] or stage=='before_lowering')
        self.stone_event('scoop_fit_at_arrival', **decision)
        return decision

    @staticmethod
    def scoop_reason(decision):
        if 'heading_within_limit' in decision['failed_checks']:
            return '不可铲，距石堆 %.2f cm，车头偏角 %.2f° 超过 %.0f°' % (
                100*decision['distance_m'], decision['abs_heading_error_deg'], decision['heading_limit_deg'])
        return '不可铲，' + '、'.join(decision['reasons'])

    def reject_scoop(self, decision, state, now, capture):
        job = self.stone_job
        if job.uses_scoop_model():
            job.scoop_pose_rejected = True
            job.rejected_scoop_pose = np.array(state[:4], copy=True)
        self.retry_stone_alignment(self.scoop_reason(decision), state, now, capture, verified=True)

    def decide_stone_work(self, state, now, capture, position_stamp=None):
        job = self.stone_job
        stage = 'after_backoff' if job.work_step == 'backoff' else 'arrival'
        decision = self.assess_scoop(state, now, stage, position_stamp)
        checks = decision['checks']
        if not checks['valid_pose']:
            self.stop('不可铲，位姿无效', phase='fault')
            return
        if not checks['inside_field'] or not checks['within_boundary']:
            self.retry_stone_alignment(self.scoop_reason(decision), state, now, capture, verified=True)
            return
        distance = decision['distance_m']
        position_ok = checks['in_stop_ring']
        if (job.uses_scoop_model() and position_ok
                and not getattr(job, 'band_reverse_done', False)
                and self.cfg['navigation'].get('band_scoop_override', False)):
            # Entered the 45-53 cm stop band: reverse for a fixed short pulse.
            # The scoop decision is made again after the reverse, before lowering.
            job.scoop_pose_rejected = False
            job.rejected_scoop_pose = None
            job.backoff_seconds = float(self.cfg['navigation'].get('band_backoff_s', .2))
            job.band_backoff = True
            self.stone_event('band_backoff_start', override='in_stop_band',
                             backoff_seconds=job.backoff_seconds, **decision)
            self.stone_step('backoff', state, now, capture)
            self.reason = '已在停车带 %.1f cm，自动倒车 %.1f 秒后重新判定可铲' % (
                distance * 100, job.backoff_seconds)
            return
        if not job.uses_scoop_model():
            self.stone_event('stone_stopped_radius', monotonic_s=now,
                             neutral_confirmed_monotonic_s=job.stop_confirmed_at,
                             position_capture_monotonic_s=position_stamp,
                             pivot_world_m=state[:2].tolist(), distance_m=distance, in_ring=position_ok)
        if job.uses_scoop_model() and checks['minimum_distance']:
            if decision['accepted']:
                job.scoop_pose_rejected = False
                job.rejected_scoop_pose = None
                self.stone_event('stage1_scoop_stop', next_step='low_unload', **decision)
                self.stone_step('low_unload', state, now, capture)
                return
            if not checks['new_pose']:
                self.retry_stone_alignment(self.scoop_reason(decision), state, now, capture, verified=True)
            else:
                self.reject_scoop(decision, state, now, capture)
            return
        needs_backoff = not position_ok and distance < job.region.stopped_min
        if needs_backoff:
            if job.uses_scoop_model():
                job.scoop_pose_rejected = True
            if job.backoff_used:
                self.retry_stone_alignment('倒车中断后仍过近（%.1f cm）' % (100*distance), state, now, capture, verified=True)
                return
            if math.isclose(distance, .20, rel_tol=0., abs_tol=1e-9):
                self.stop('停稳距离为 20 cm，保持停车，请重新规划')
                return
        elif not position_ok:
            if not self.resume_stone_approach(state, now):
                reason = '停稳复查后距石堆 %.1f cm，原路线无法继续靠近' % (100*distance)
                self.retry_stone_alignment(reason, state, now, capture, verified=True)
            return

        error = job.region.heading_error(state)
        tolerance = job.region.approach_heading_tolerance(state)
        if position_ok:
            self.stone_event('stopped_heading_checked', vehicle_state=state.tolist(),
                             heading_error_deg=math.degrees(error), heading_tolerance_deg=math.degrees(tolerance),
                             heading_frame='front',
                             position_capture_monotonic_s=position_stamp)
        if position_ok and not decision['accepted']:
            self.retry_stone_alignment(self.scoop_reason(decision), state, now, capture, verified=True)
            return
        if abs(error) > tolerance + math.radians(StoneRegion.angle_epsilon_deg):
            reason = '车头偏离石堆中心 %.1f°，超过当前允许的 %.0f°' % (
                abs(math.degrees(error)), math.degrees(tolerance))
            self.retry_stone_alignment(reason, state, now, capture, verified=True)
            return
        if needs_backoff:
            job.backoff_seconds = 1.7 if distance < .20 else .7
            self.stone_step('backoff', state, now, capture)
            self.reason = '停稳距石堆 %.1f cm，低于下限 %.1f cm，准备倒车 %.1f 秒' % (
                distance * 100, job.region.stopped_min * 100, job.backoff_seconds)
        else:
            self.stone_step('low_unload', state, now, capture)

    def service_backoff(self, state, now, capture, position_stamp=None):
        from core import axes_from_command
        job = self.stone_job
        if job.backoff_end is not None and now >= job.backoff_end:
            if job.uses_scoop_model():
                job.backoff_end = None
                if getattr(job, 'band_backoff', False):
                    job.band_backoff = False
                    # Freeze the first recognized coordinate after the reverse;
                    # the post-reverse scoop check and the pre-lowering check use it.
                    job.scoop_reference_state = state.copy()
                    job.scoop_reference_stamp = position_stamp
                    job.band_reverse_done = True
                    try:
                        self.decide_stone_work(state, now, capture, position_stamp)
                    finally:
                        job.band_reverse_done = False
                else:
                    self.decide_stone_work(state, now, capture, position_stamp)
            else:
                self.stone_step('low_unload', state, now, capture)
            return
        if not within_boundary(state, self.cfg) or not job.region.inside(state):
            self.retry_stone_alignment('倒车时铰接轴超出场地边界', state, now, capture)
            return
        band_backoff = bool(getattr(job, 'band_backoff', False))
        tolerance = (job.region.approach_heading_tolerance(state) if job.backoff_end is None
                     else job.backoff_heading_tolerance)
        if not band_backoff and abs(job.region.heading_error(state)) > tolerance + 1e-9:
            self.retry_stone_alignment('倒车时车头偏离石堆中心', state, now, capture)
            return
        if not band_backoff and job.backoff_end is None:
            predicted = state.copy()
            distance = math.dist(state[:2], job.region.center)
            speed = self.cfg['navigation']['nominal_drive_speed']
            for _ in range(round(job.backoff_seconds * 10)):
                predicted = advance(predicted, -speed, 0., .1, self.cfg['geometry'])
                next_distance = math.dist(predicted[:2], job.region.center)
                if not within_boundary(predicted, self.cfg) or not job.region.inside(predicted):
                    self.retry_stone_alignment('倒车的预测铰接轴轨迹超出场地', state, now, capture)
                    return
                if next_distance <= distance:
                    self.retry_stone_alignment('预计倒车会更靠近石堆', state, now, capture)
                    return
                distance = next_distance
        if not self.stone_arm(now):
            return
        if job.backoff_end is None:
            job.backoff_used = True
            job.backoff_heading_tolerance = tolerance
            job.backoff_end = time.monotonic() + job.backoff_seconds
        self.command = [-.5, 0.]
        self.axes = axes_from_command(self.command, self.settings)
        self.driver.worker.update(self.axes, deadline=job.backoff_end)
        self.reason = '距石堆 %.1f cm，倒车 %.1f 秒' % (
            math.dist(state[:2], job.region.center) * 100, job.backoff_seconds)

    def stone_arm(self, now):
        job=self.stone_job;state=self.driver.state.get('state')
        if self.phase=='work_wait':
            self.driver.zero()
            if state!='ready':
                self.reason = '%s：等待控制器回中（%s）' % (job.work_step, state)
                return False
            if now-job.wait_since<job.cfg['stop_stable_s']:
                self.reason = '%s：等待回中稳定 %.2f / %.2f 秒' % (
                    job.work_step, now-job.wait_since, job.cfg['stop_stable_s'])
                return False
            job.arm_started=now;job.last_arm_request=0.;self.phase='work_arming'
            self.reason = '%s：等待控制器确认使能' % job.work_step
        if self.phase=='work_arming':
            self.driver.zero()
            if now-job.arm_started>1.:raise ValueError('作业使能超时')
            if state=='ready' and not self.driver.worker.stop_request.is_set() and now-job.last_arm_request>.15:
                self.driver.worker.request('arm');job.last_arm_request=now
            if state!='armed':return False
            self.phase='work_pulse'
            if job.work_step in ('low_unload','high_load','high_unload'):
                job.pulses+=1
                self.stone_event('work_signal_started',action=job.action,number=job.pulses,
                    elapsed_s=job.work_signal_elapsed,duration_s=job.cfg['work_signal_seconds'])
        if state!='armed':raise ValueError('作业控制器取消使能')
        return True

    def stone_steer_zero(self,state,now,front,rear,imu):
        import time
        stamp=imu['sample_monotonic_s']
        self.stone_job.steering.observe([{'kind':'imu','time':stamp,
            'front':{'gyro':[0,0,math.radians(front['heading_rate_deg_s'])]},
            'rear':{'gyro':[0,0,math.radians(rear['heading_rate_deg_s'])]}}],[0.,0.])
        return self.stone_job.steering.control_angle(0.,time.monotonic(),state[3])

    def stone_aim_ok(self,loader,state):
        job=self.stone_job
        if getattr(job,"region",None):
            return job.region.accepts(state)
        tip,source=job.tip_at(loader,state)
        job.tip,job.tip_source=tip,source
        delta=job.center-tip;forward=np.array([math.cos(state[2]),math.sin(state[2])])
        job.aim_error_m=abs(float(forward[0]*delta[1]-forward[1]*delta[0]))
        return (float(np.dot(delta,forward))>0 and job.aim_error_m<=job.cfg['aim_tolerance_m']
                and (job.tip_offset is None or job.approach_pose_ok(state)))

    def retry_stone_alignment(self, reason, state, now, capture, *, verified=False):
        job = self.stone_job
        job.backoff_end = None
        job.band_reverse_done = False
        job.scoop_reference_state = None
        job.scoop_reference_stamp = None
        job.alignment_retry_at = now
        self.stone_step('alignment_retry', state, now, capture)
        job.alignment_verified = verified
        self.reason = reason + ('；已停车，重新规划接近路线' if verified else '；停车后等待新画面复查')

    def plan_stone_alignment(self,state,now):
        import threading,time,json
        from concurrent.futures import CancelledError
        from artic_nav.controller import MPC
        from artic_nav.planner import PlanningError
        job=self.stone_job
        job.alignment_plans+=1;job.work_step='alignment_plan';job.action=None
        if not getattr(job,'region',None) and job.tip_offset is None:
            direction=job.center-job.tip;job.heading=math.atan2(direction[1],direction[0])
            job.target=job.center-job.cfg['standoff_m']*direction/np.linalg.norm(direction)
        goal=job.pivot_goal(state);ticket=self.epoch;start=state.copy()
        plan_number = job.alignment_plans

        def cancelled():
            return (ticket != self.epoch or self.stone_job is not job or not job.started
                    or job.work_step != 'alignment_plan' or job.alignment_plans != plan_number)

        if getattr(job,'region',None):
            self.reason='重新规划到外侧目标弧，前车架朝向石堆'
        else:
            self.cfg['navigation']['goal_articulation_deg']=0.
            self.cfg['navigation']['goal_articulation_tolerance_deg']=job.cfg['straight_tolerance_deg']
            self.reason='车头未对正石堆；停车规划位置、朝向和零铰接角'
        self.stone_event('stone_alignment_plan_started',goal=goal.tolist(),vehicle_state=start.tolist(),aim_error_m=job.aim_error_m)

        def validated(path):
            if len(path) < 2 or not np.isfinite(path).all() or not all(within_boundary(p[:4], self.cfg) for p in path):
                raise PlanningError('对正路径无效或越界')
            return path

        def plan():
            try:
                try:
                    if job.region is None:
                        path = validated(self.plan_path(start, goal, job, cancelled=cancelled))
                    elif job.correcting_scoop():
                        planner = self.new_planner(cancelled)
                        path = validated(planner.plan(start, goal, .04, region=job.region,
                            scoop_correction=True, accept_endpoint=job.scoop_correction_endpoint))
                    else:
                        planner = self.new_planner(cancelled)
                        endpoint = job.faces_stone_center if job.uses_scoop_model() else job.region.accepts
                        try:
                            path = validated(self.plan_stone_approach_path(planner, start, goal, job.region,
                                                                          prefer_radial=True,
                                                                          accept_endpoint=endpoint))
                        except (PlanningError, ValueError):
                            path = validated(self.plan_stone_approach_path(planner, start, goal, job.region,
                                                                          accept_endpoint=endpoint))
                except (PlanningError, ValueError) as exc:
                    with self.lock:
                        if not cancelled():
                            reason = '未找到可执行的修正路线，已停车'
                            if job.correcting_scoop():
                                reason = '当前位姿不可铲，' + reason
                            self.stone_event('stone_correction_no_route', vehicle_state=start.tolist(),
                                             plan_number=plan_number, detail=str(exc))
                            job.work_step = 'alignment_no_route'
                            self.stop(reason, phase='failed')
                    return
                controller=MPC(self.cfg);controller.set_path(path)
                def accept(current, checked_at):
                    if (np.linalg.norm(current[:2]-start[:2])>.03
                            or abs((current[2]-start[2]+math.pi)%(2*math.pi)-math.pi)>.05
                            or abs(current[3]-start[3])>math.radians(5)):
                        job.work_step='alignment_retry'
                        job.reset_observation(checked_at, job.last_capture)
                        return
                    job.stage='alignment_navigation';self.goal=goal;self.install_path(path,controller)
                    if job.correcting_scoop():
                        self.stone_event('scoop_correction_path', start_pose=start.tolist(),
                                         endpoint=path[-1,:4].tolist(),
                                         stone_world_m=list(map(float, job.center)),
                                         heading_error_deg=math.degrees(job.region.heading_error(path[-1])))
                    if job.region is not None:
                        job.leaving_inner_on_replan = job.region.requires_outward_recovery(current)
                        job.approach_stamp = job.approach_pulse_start = job.approach_pulse_end = None
                        job.slow_approach = False
                    (self.output/('planned_path_stone_alignment_%d.json'%job.alignment_plans)).write_text(json.dumps(path.tolist()))
                    self.sensor_pause_started=checked_at
                    self.arm_recovered_path(current,checked_at,0,'stone_alignment_resume')
                    if self.phase=='arming':self.reason='执行石堆对正路径'
                with self.lock:
                    self.queue_plan_check(ticket,accept,cancelled,time.monotonic())
            except CancelledError:
                return
            except Exception as e:
                with self.lock:
                    if not cancelled():self.handle_runtime_error(e)
        threading.Thread(target=plan,daemon=True).start()

    def service_stone_work(self, now):
        from protocol import target_voltage
        from core import axes_from_command
        job = self.stone_job
        self.account_stone_forward(now)
        self.account_stone_signal(now)
        if now-job.work_started > job.cfg['work_timeout_s']:
            if job.work_step == 'alignment_plan' and job.correcting_scoop():
                self.stone_event('stone_correction_timeout', plan_number=job.alignment_plans)
                job.work_step = 'alignment_no_route'
                self.stop('当前位姿不可铲，作业时限内未找到修正路线，已停车', phase='failed')
                return
            raise ValueError('作业姿态调整超时；已取消任务并回中')
        if self.driver.first_fault or self.driver.state.get('state') in ('fault', 'disconnected'):
            raise ValueError('作业期间控制器故障或断开，已取消任务')
        if job.work_step == 'alignment_plan':
            self.driver.zero()
            if self.pending_path is not None:
                imu=self.imu.snapshot()
                current=self.measured(imu=imu)[0]
                checked_at=time.monotonic()
                if self.replan_measurement_ready(imu,checked_at):
                    self.apply_checked_plan(current,checked_at)
            return
        vision = self.vision.snapshot()
        imu=self.imu.snapshot()
        state, loader, front, rear = self.measured(vision,imu)
        job.last_posture=loader.get('state')  # Display only; never gates timed work.
        capture = vision.get('capture_epoch', 0.)
        stamp = imu.get('position_capture_monotonic_s', vision.get('capture_monotonic_s'))
        if stamp is None and capture:
            stamp = time.monotonic() + (capture - time.time())
        if job.work_step == 'backoff':
            self.service_backoff(state, now, capture, stamp)
            return
        if job.work_step in ('check_stopped_heading', 'alignment_retry'):
            if job.work_step == 'check_stopped_heading':
                if job.uses_scoop_model() or self.stopped_vision_ready(state, now, stamp):
                    self.decide_stone_work(state, now, capture, stamp)
                return
            self.driver.zero()
            if now < job.alignment_retry_at or self.driver.state.get('state') != 'ready':
                self.reason = ('修正路线：等待控制器回中' if self.driver.state.get('state') != 'ready'
                               else '修正路线：等待重试，剩余 %.2f 秒' % (job.alignment_retry_at-now))
                return
            if job.region is not None:
                if job.uses_scoop_model():
                    self.plan_stone_alignment(state, now)
                    return
                if (not job.alignment_verified and not job.same_rejected_pose(state)
                        and not self.stopped_vision_ready(state, now, stamp)):
                    return
                if (job.region.accepts(state) and within_boundary(state, self.cfg)
                        and not job.correcting_scoop()
                        and not (job.uses_scoop_model() and job.alignment_verified)):
                    self.stone_step('low_unload', state, now, capture)
                    return
                if self.resume_stone_approach(state, now):
                    return
                job.alignment_verified = True
            self.plan_stone_alignment(state, now)
            return
        if job.work_step=='straighten':
            tolerance=(job.cfg.get('arrival_angle_deg',3.) if job.tip_offset is not None else job.cfg['straight_tolerance_deg'])
            if abs(state[3])<=math.radians(tolerance):
                if self.phase!='work_wait':self.stop('铰接角已回零，等待稳定',phase='work_wait',preserve_task=True)
                if job.straight_since is None:job.straight_since=now
                if now-job.straight_since>=job.cfg['stop_stable_s'] and self.driver.state.get('state')=='ready':
                    if self.stone_aim_ok(loader,state) and (getattr(job,"region",None) or job.tip_offset is None or job.arrived(state)):
                        self.stone_step('low_unload',state,now,capture)
                    else:self.plan_stone_alignment(state,now)
                return
            job.straight_since=None
            if not self.stone_arm(now):return
            steer=self.stone_steer_zero(state,now,front,rear,imu)
            self.axes=axes_from_command([0.,steer],self.settings);self.command=[0.,steer]
            self.driver.worker.update(self.axes);return
        # The first lowering command commits the scoop decision. After lowering,
        # keep normal motion interlocks without repeating the approach checks.
        if (getattr(job, 'region', None) is not None and self.phase == 'work_arming'
                and self.driver.state.get('state') == 'armed'
                and job.work_step == 'low_unload' and job.work_signal_elapsed == 0.):
            reference = getattr(job, 'scoop_reference_state', None)
            check_state = reference if reference is not None else state
            check_stamp = (getattr(job, 'scoop_reference_stamp', None)
                           if reference is not None else stamp)
            decision = self.assess_scoop(check_state, now, 'before_lowering', check_stamp)
            if not decision['accepted']:
                self.reject_scoop(decision, check_state, now, capture)
                return
            job.scoop_reference_state = None
            job.scoop_reference_stamp = None
        if job.work_step=='forward':
            # Preserve the position/field interlock independently of scoop fit.
            if (job.forward_elapsed == 0. and getattr(job, 'region', None) is not None
                    and self.phase == 'work_arming' and self.driver.state.get('state') == 'armed'
                    and (not within_boundary(state, self.cfg) or not job.region.inside(state))):
                self.stop('定位无效或铰接轴已超出场地边界，已停车', phase='fault')
                return
            if job.forward_tick is not None:
                self.log_insert_displacement(job, imu)
            if job.forward_elapsed>=job.insert_duration-1e-9:
                self.stone_step('high_load',state,now,capture);return
            remaining=job.insert_duration-job.forward_elapsed
            straight_time=min(remaining,max(0.,FORWARD_BEFORE_RECENTER_S-job.forward_elapsed))
            predicted=state.copy()
            recentered = state.copy()
            speed=self.cfg['navigation']['nominal_drive_speed']
            geometry=self.cfg['geometry']
            rate_limit = math.radians(self.cfg['navigation']['max_steer_rate_deg'])
            insert_outside = recenter_outside = False
            for duration,recenter in ((straight_time,False),(remaining-straight_time,True)):
                if duration<=0:continue
                steps=math.ceil(duration/.1)
                dt_step=duration/steps
                for _ in range(steps):
                    predicted=advance(predicted,speed,0.,dt_step,geometry)
                    insert_outside |= not within_boundary(predicted, self.cfg)
                    rate=np.clip(-recentered[3]/dt_step,-rate_limit,rate_limit) if recenter else 0.
                    recentered=advance(recentered,speed,rate,dt_step,geometry)
                    recenter_outside |= not within_boundary(recentered, self.cfg)
            warning = ('；提醒：前进插入或回中的预测轨迹超出场地' if insert_outside or recenter_outside else '')
            if not self.stone_arm(now):return
            first_leg = straight_time > 1e-9
            steer=0. if first_leg else self.stone_steer_zero(state,now,front,rear,imu)
            self.axes=axes_from_command([1.,steer],self.settings);self.command=[1.,steer]
            job.insert_deadline=now+(straight_time if first_leg else remaining)
            self.driver.worker.update(self.axes,deadline=job.insert_deadline);job.forward_tick=now
            leg = 'hold_angle' if first_leg else 'recenter'
            if getattr(job,'insert_leg',None) != leg:
                job.insert_leg=leg
                self.stone_event('insert_leg_started', leg=leg, elapsed_s=job.forward_elapsed,
                                 total_s=job.insert_duration, axes=list(self.axes))
            self.log_insert_displacement(job, imu)
            action='前进插入' if first_leg else '前进插入并回中'
            self.reason = '%s，累计 %.2f / %.2f 秒%s' % (action, job.forward_elapsed, job.insert_duration, warning)
            return
        if job.work_signal_elapsed >= job.cfg['work_signal_seconds']:
            self.account_stone_signal(now,stop=True)
            self.stone_event('work_signal_complete',step=job.work_step,
                elapsed_s=job.work_signal_elapsed,completion_basis='timed_command',posture=job.last_posture)
            if job.work_step=='low_unload':
                self.stone_step('forward',state,now,capture)
            else:
                self.stop('铲臂和铲斗定时指令已完成，控制输出已回中',phase='arrived',preserve_task=True)
                job.stage='done';job.started=False;job.action=None
                self.cfg['navigation'].pop('goal_articulation_deg',None)
                self.stone_event('stone_task_complete',forward_elapsed_s=job.forward_elapsed,
                    work_pulses=job.pulses,completion_basis='timed_command')
            return
        job.action=job.work_step
        if not self.stone_arm(now):return
        if job.work_anchor is None:
            job.work_anchor = state.copy()
            self.stone_event('manual_work_anchor', step=job.work_step, vehicle_state=state.tolist())
        commands={
            'low_unload':((2,'lift_down_v',-1),(3,'bucket_unload_v',-1)),
            'high_load':((2,'lift_up_v',1),(3,'bucket_load_v',1)),
            'high_unload':((2,'lift_up_v',1),(3,'bucket_unload_v',-1)),
        }
        axes=[0,0,0,0]
        for axis,key,sign in commands[job.work_step]:
            axes[axis]=min((sign*i for i in range(1,1001)),
                key=lambda v:abs(target_voltage(axis,v)-job.cfg[key]))
        self.axes=tuple(axes);self.command=[0.,0.]
        self.driver.worker.update(self.axes)
        job.work_signal_tick=now
        self.reason='铲臂、铲斗同时发送：%.2f / %.2f 秒'%(job.work_signal_elapsed,job.cfg['work_signal_seconds'])

    def log_insert_displacement(self, job, imu):
        stamp = imu.get('position_sample_mcu_s')
        if stamp is None or stamp == job.insert_last_sample:
            return
        xy = np.asarray(imu['rear_xy_m'], float)
        if job.insert_start_xy is None:
            job.insert_start_xy = xy.copy()
        delta = xy-job.insert_start_xy
        self.stone_event('insert_displacement', sample_mcu_s=stamp, rear_xy_m=xy.tolist(),
                         delta_xy_m=delta.tolist(), elapsed_command_s=job.forward_elapsed)
        job.insert_last_sample = stamp
