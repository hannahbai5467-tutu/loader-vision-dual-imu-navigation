"""Live navigation output interlocks. Call while holding the engine lock."""
import json
import math
import time

from artic_nav.gear import ShiftStop, SteeringWatch, confirmed_axes


ZERO = (0, 0, 0, 0)


class MotionGuardMixin:
    def reset_motion_guard(self, *, new_task=False):
        self.shift_stop = None
        self.shift_deadline = None
        self.shift_target = None
        self.leg_origin = None
        self.received_direction = 0
        self.steering_watch = SteeringWatch()
        self.motion_note = ''
        if new_task:
            self.guard_origin = None
            self.guard_attempts = 0
        if self.controller is not None:
            self.controller.managed_shifts = self.mode == 'real'

    def motion_event(self, name, now, state, **extra):
        self.log.write(json.dumps(dict(
            timestamp_utc=time.time(), monotonic_s=now, event=name,
            path_index=self.controller.index, pose=state.tolist(),
            ack_axes=self.driver.state.get('ack_axes'), **extra),
            ensure_ascii=False, allow_nan=False)+'\n')

    def guard_replan(self, state, now, reason):
        # Failed recovery from the same spot must not start an endless series
        # of autonomous reverse attempts. Steering alone is not travel.
        if self.guard_origin is None or math.dist(state[:2], self.guard_origin) > .12:
            self.guard_origin = state[:2].copy()
            self.guard_attempts = 0
        self.guard_attempts += 1
        self.motion_event('motion_guard_recovery',now,state,reason=reason,attempt=self.guard_attempts)
        if self.guard_attempts > 2:
            self.stop(reason+'，同一位置连续恢复失败，已停止任务',phase='failed')
        else:
            self.queue_route_replan(state, reason)

    def begin_shift(self, point, state, now):
        # The supervisor can start this hold while an old solve is outstanding.
        # Only the control loop (never the supervisor) can finish it.
        self.command = [0.,0.]
        self.axes = ZERO
        self.command_deadline = 0.
        self.command_target_articulation = None
        self.reverse_pulse_end = None
        self.shift_deadline = self.shift_target = None
        self.driver.zero()
        self.shift_stop = ShiftStop(point, now)
        self.reason = '等待换向，'+self.shift_stop.reason
        self.motion_event('shift_neutral_requested',now,state,**point.details())

    def hold_if_due(self, state, now):
        if self.shift_stop is not None:
            self.axes = ZERO
            self.command = [0.,0.]
            self.command_deadline = 0.
            self.driver.zero()
            return True
        if self.leg_origin is None:
            self.leg_origin = state[:2].copy()
        ack = confirmed_axes(self.driver.state,now)
        if ack and ack[0]:
            self.received_direction = 1 if ack[0]>0 else -1
        if self.shift_deadline is not None and now >= self.shift_deadline:
            self.begin_shift(self.shift_target, state, now)
            return True
        point = self.controller.change_point(state)
        if point and point.brake_now:
            self.begin_shift(point, state, now)
            return True
        return False

    def service_shift(self, state, imu, stamp, now):
        if not self.hold_if_due(state, now):
            return False
        stop = self.shift_stop
        if not stop.stable(now, self.driver.state, state, stamp, imu):
            self.reason = '等待换向，'+stop.reason
            return True
        point = self.controller.change_point(state)
        # The normal 10 cm route deviation trigger does not cover a missed
        # 3.5 cm gate. Evaluate the next leg independently even inside that gap.
        dx,dy = state[:2]-self.leg_origin
        progress = stop.point.direction*(dx*math.cos(state[2])+dy*math.sin(state[2]))
        travelled = self.received_direction==stop.point.direction and progress>=.015
        valid = stop.valid_continuation(point, self.path, state, travelled=travelled)
        self.motion_event('shift_stopped',now,state,change_index=stop.point.end,
                          neutral_ack_s=stop.neutral, capture_s=stamp, speed_m_s=stop.speed,
                          distance_m=math.dist(self.path[stop.point.end,:2],state[:2]),
                          along_m=point.along if point else None, leg_progress_m=float(progress),
                          received_direction=self.received_direction, continue_path=bool(valid))
        if not valid:
            self.guard_replan(state,now,'已停稳，换向点与停车位置不符')
            return True
        self.controller.finish_shift(point.end)
        self.shift_stop = None
        self.leg_origin = state[:2].copy()
        self.received_direction = 0
        self.steering_watch = SteeringWatch()
        self.last_real = None
        self.speed = 0.
        self.motion_anchor = state.copy()
        self.motion_at = now
        self.reason = self.motion_note = '已停稳，重新计算下一段指令'
        self.motion_event('shift_confirmed',now,state,**point.details())
        # Re-enter the loop on a fresh measurement, without any old command.
        return True

    def limit_shift_output(self, state, now):
        """Recheck a solved command against the current pose before publishing."""
        if self.hold_if_due(state,now):
            return True
        point = self.controller.change_point(state)
        if point is None:
            return False
        drive = self.command[0]
        if (drive==0. and point.distance < .10 and
                getattr(self.controller,'stop_turn_target',None) is None):
            self.begin_shift(point,state,now)
            return True
        if drive >= 0. or point.direction >= 0:
            return False
        nav = self.cfg['navigation']
        cap = min(point.reverse_cap(nav),self.controller.reverse_ceiling or nav['nominal_drive_speed'])
        self.controller.reverse_ceiling = cap
        speed = min(-drive*nav['nominal_drive_speed'],cap)
        self.command[0] = -speed/nav['nominal_drive_speed']
        # Once the last lease is short, neither another solve nor another
        # reading of the same image can move its end further into the future.
        cutoff = point.cutoff(now,speed)
        if cutoff <= now + self.command_ttl and (
                self.shift_deadline is None or cutoff < self.shift_deadline):
            self.shift_target, self.shift_deadline = point, cutoff
        if self.shift_deadline is not None and self.shift_deadline-now <= .05:
            self.begin_shift(point,state,now)
            return True
        return False

    def allow_steering(self, state, now):
        reason = self.steering_watch.check(
            self.axes,now,intentional_turn=self.controller.stop_turn_target is not None)
        if reason is None:
            return True
        self.driver.zero()
        self.motion_event('stationary_guard',now,state,reason=reason,blocked_axes=self.axes,
                          turns=list(self.steering_watch.sides))
        self.guard_replan(state,now,reason)
        return False

    def motion_status(self, now, pose=None):
        """Present the post-cutoff request and its latest fresh SET receipt."""
        if self.phase != 'running':
            return None
        if self.mode=='real':
            axes = self.axes if now < self.command_deadline else ZERO
            ack = confirmed_axes(self.driver.state, now)
        else:
            axes = tuple(self.command)
            ack = axes
        drive, turn = axes[:2]
        if self.shift_stop:
            code, label, detail = 'shift_wait','等待换向',self.shift_stop.reason
        elif drive:
            direction = '前进' if drive > 0 else '倒车'
            if ack and ack[0]*drive>0:
                code, label, detail = 'driving','行驶中',direction
            else:
                code, label, detail = 'pending_drive','等待行走回执',direction
        elif ack and ack[0]:
            code, label, detail = 'neutral_pending','等待回中','已请求停止行走'
        elif turn:
            code, label = 'stationary_steer','停车纠偏'
            detail = '仅转向' if ack and not ack[0] and ack[1]*turn>0 else '等待转向回执'
        elif ack is None or ack[1]:
            code, label, detail = 'neutral_pending','等待回中','已请求停止行走和转向'
        elif self.motion_note:
            code, label, detail = 'waiting','等待执行',self.motion_note
        else:
            code, label, detail = 'neutral','行走回中','等待下一条有效指令'
        if pose is None:
            pose = self.pose
        if self.goal is not None and pose is not None:
            detail += ' · 距目标 %.3f m' % math.dist(pose[:2],self.goal[:2])
        return dict(state=code,label=label,detail=detail,requested_axes=axes,ack_axes=ack)
