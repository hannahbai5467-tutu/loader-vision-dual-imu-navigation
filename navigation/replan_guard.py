"""Hand off search results to the stopped vehicle's supervisor, never to actuators."""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import monotonic
from typing import Callable

import numpy as np
from artic_nav.geometry import within_boundary


class VisionPositionUnavailable(ValueError):
    def __init__(self, message, details):
        super().__init__(message)
        self.details = details


@dataclass
class PendingPath:
    ticket: int
    phase: str
    accept: Callable
    cancelled: Callable


@dataclass
class HeadingWait:
    ticket: int
    since: float
    deadline: float
    previous_reason: str
    gap: dict


class ReplanGuard:
    """All methods run under the navigation lock. A wait never renews output."""
    pending_path = None
    heading_wait = None

    def page_heartbeat_expired(self):
        navigation=self.cfg.get('navigation',{})
        if not navigation.get('heartbeat_stop',True):
            return False
        last_heartbeat=self.lease
        return monotonic()-last_heartbeat>navigation.get('heartbeat_timeout_s',.8)

    def clear_plan_checks(self):
        self.pending_path = None
        self.heading_wait = None

    def _neutral_confirmed(self):
        d = self.driver.state
        return (not self.driver.first_fault and d.get('state') == 'ready' and d.get('output_known')
                and tuple(d.get('ack_axes') or ()) == (0,)*4
                and tuple(d.get('ack_codes') or ()) == (1986,)*4)

    def _heading_note(self, event, now, **data):
        self.stone_event(event, monotonic_s=now, epoch=self.epoch, phase=self.phase,
                         path_ready=self.pending_path is not None, **data)

    def hold_for_heading(self, error, now):
        """Only the missing right bracket for a measured camera fix qualifies."""
        if self.mode != 'real' or not isinstance(error, VisionPositionUnavailable):
            return False
        gap = (error.details or {}).get('heading_gap')
        if not gap:
            return False
        job = self.stone_job
        on_route = self.route_pending and self.phase in ('waiting_replan', 'replanning_route')
        aligning = (job is not None and job.started and job.stage == 'work'
                    and job.work_step == 'alignment_plan' and self.pending_path is not None)
        if not (on_route or self.phase == 'replanning_recovery' or aligning):
            return False
        if self.page_heartbeat_expired() or self.driver.first_fault:
            self.stop('重规划等待期间页面心跳中断或控制器故障，已停车', phase='fault')
            return True
        if not self._neutral_confirmed():
            if self.heading_wait is not None or self.pending_path is not None:
                self.stop('等待航向时控制器未确认回中，已停车', phase='fault')
                return True
            return False
        self.driver.zero()
        self.command, self.axes, self.command_deadline = [0., 0.], (0,)*4, 0.
        wait = self.heading_wait
        if wait is None:
            grace = float(self.settings.get('replan_heading_wait_s', .35))
            if not 0. < grace <= .5:
                return False
            # Keep the original stability check for a search that has not started.
            if self.phase == 'waiting_replan':
                self.route_stable_pose = self.route_stable_since = None
            wait = self.heading_wait = HeadingWait(self.epoch, now, now+grace, self.reason, gap)
            self._heading_note('replan_heading_wait', now, gap=gap, max_wait_s=grace)
        if wait.ticket != self.epoch or now >= wait.deadline:
            self._heading_note('replan_heading_expired', now, elapsed_s=now-wait.since)
            self.clear_plan_checks()
            return False
        if gap['rear']['boot_id'] != wait.gap['rear']['boot_id']:
            self.stop('等待航向时 STM32 已重启，请重新建立起点', phase='fault')
            return True
        # New failing frames update the minimum acceptable observation, never the deadline.
        if gap['capture_monotonic_s'] >= wait.gap['capture_monotonic_s']:
            wait.gap = gap
        self.reason = '已停车，等待相机拍摄时刻的后车架 IMU 实测航向'
        return True

    def replan_measurement_ready(self, imu, now):
        wait = self.heading_wait
        if wait is None:
            return True
        self.driver.zero()
        if wait.ticket != self.epoch:
            self.clear_plan_checks()
            return False
        if self.page_heartbeat_expired() or not self._neutral_confirmed():
            raise ValueError('等待航向时心跳或回中状态异常，已停车')
        if now >= wait.deadline:
            self._heading_note('replan_heading_expired', now, elapsed_s=now-wait.since)
            self.clear_plan_checks()
            raise VisionPositionUnavailable('等待后架实测航向超时，重新确认停车位姿', {})
        gap = wait.gap
        rear = (imu or {}).get('rear_observation')
        if not rear:
            return False
        if rear['boot_id'] != gap['rear']['boot_id']:
            raise ValueError('等待航向时 STM32 已重启，请重新建立起点')
        capture = imu.get('position_capture_monotonic_s')
        sample = imu.get('sample_monotonic_s')
        target = imu.get('position_sample_mcu_s')
        source = rear.get('source_s')
        if (not imu.get('state_valid') or not imu.get('data_valid') or imu.get('data_origin') != 'vision_xy'
                or not all(isinstance(t, (int, float)) and math.isfinite(t) for t in (capture, sample, target, source))
                or not 0 <= now-capture <= self.settings['vision_max_age_s']
                or not 0 <= now-sample <= self.settings['imu_max_age_s']
                or capture < gap['capture_monotonic_s']
                or source <= gap['rear']['source_s'] or source < max(target, gap['requested_source_s'])):
            return False
        self._heading_note('replan_heading_restored', now, elapsed_s=now-wait.since,
                           capture_monotonic_s=capture, rear=rear)
        self.heading_wait = None
        self.reason = wait.previous_reason
        return True

    def queue_plan_check(self, ticket, accept, cancelled, now):
        if ticket != self.epoch or cancelled():
            return
        self.pending_path = PendingPath(ticket, self.phase, accept, cancelled)
        self._heading_note('replan_path_ready', now)

    def apply_checked_plan(self, current, now):
        """Run the existing per-goal checks with a fresh supervisor measurement."""
        candidate = self.pending_path
        if candidate is None or self.heading_wait is not None:
            return
        self.pending_path = None
        if candidate.ticket != self.epoch or candidate.phase != self.phase or candidate.cancelled():
            return
        if self.page_heartbeat_expired():
            raise ValueError('重新规划期间页面失联，已停车')
        if self.mode == 'real' and not self._neutral_confirmed():
            raise ValueError('重新规划期间控制器未确认四轴回中，已停车')
        if (np.shape(current) != (4,) or not np.isfinite(current).all()
                or not within_boundary(current, self.cfg)):
            raise ValueError('重新规划完成时位姿无效或超出场地，已停车')
        candidate.accept(current, now)
