"""One stationary WORLD fix followed by propagation on the shared STM32 clock."""
from dataclasses import replace
from collections import deque
import time

import numpy as np

from .contracts import wrap
from .heading_reference import HeadingReferenceView, calibrated_yaw
from .eskf import DualImuESKF
from .joint_eskf import omit_missing_bias
from .raw_stream import RawBatchClient
from .rear_odometry import RearOdometry, planar
from .runtime import LocalizationRuntime, visual_observation
from .time_alignment import SourceClock


def missing_calibration(cfg, *, optional_biases=False):
    keys = ['specific_force_sign', 'hinge_std_m', 'reference_window_s']
    keys += ['initial_std.' + field for field in
             ('position_m', 'velocity_m_s', 'attitude_rad', 'gyro_bias_rad_s', 'accel_bias_m_s2')]
    for side in ('front', 'rear'):
        keys += [side + '.' + field for field in
                 ('rotation_body_from_sensor', 'sensor_from_pivot_body_m', 'accel_bias_sensor_m_s2')]
        keys += [side + '.noise_parameters.' + field for field in
                 ('accel_density', 'gyro_density', 'gyro_bias_walk', 'accel_bias_walk')]
    if cfg.get('position_mode') == 'rear_imu_displacement':
        keys = ['specific_force_sign', 'reference_window_s', 'straight_rear_to_bucket_m', 'rear_static_deadband_m_s2',
                'front.rotation_body_from_sensor', 'rear.rotation_body_from_sensor']
    missing = []
    for key in keys:
        value = cfg
        for part in key.split('.'):
            value = value.get(part) if isinstance(value, dict) else None
        if value is None and omit_missing_bias(cfg,key) == optional_biases:
            missing.append(key)
    return missing


class MissingHeadingBracket(ValueError):
    """No measurement at the requested instant and no valid interpolation pair."""


class SpiNavigation(LocalizationRuntime):
    def configure(self):
        cfg = self.config
        self.source = 'visual_origin_then_spi_dual_imu'
        self.confirmed_at = None
        self.has_locked_origin = False
        self.plan_requested = not hasattr(self.vision_feed, 'collection_start')
        self.travel_state = 'origin'
        self.neutral_at = self.settled_at = None
        self.sent_drive = False
        self.stop_fixes = deque(maxlen=128)
        self.last_camera_stamp = float("-inf")
        self.fusion_detail = {}
        self.max_unobserved_s = float(cfg.get('max_visual_coast_s', 4.))
        if not np.isfinite(self.max_unobserved_s) or self.max_unobserved_s <= 0:
            raise ValueError('视觉失联推算时长必须为正数')
        self.heading_view_factory = HeadingReferenceView
        self.navigation_heading_view = None
        self.camera_heading_reference = None
        self.latest = {}
        self.ingested_at = {}
        self.clock_offsets = deque(maxlen=128)
        self.missing = missing_calibration(cfg)
        self.config_reason = ('待填写实测定位参数：' + ', '.join(self.missing)) if self.missing else None
        if not cfg.get('enabled'):
            self.config_reason = 'SPI 惯性定位未启用'
        # Integration is on unwrapped MCU time. Map the single visual fix to
        # this clock from paired local reception times only while stationary.
        self.clock = SourceClock(0., source_time_only=True)
        self.rear_mode = cfg.get('position_mode') == 'rear_imu_displacement'
        self.vision_xy_only = self.settings.get('vision_xy_only', False)
        self.camera_fix = None
        self.visual_delay = None
        if self.vision_xy_only and not self.rear_mode:
            self.config_reason = '视觉坐标模式需要 SPI 双 IMU 航向配置'
        self.backend = RearOdometry() if self.rear_mode else DualImuESKF()
        if self.rear_mode:
            self.source = 'vision_xy' if self.vision_xy_only else 'rear_imu_displacement'
        self.raw = RawBatchClient(cfg['raw_source']['url'], self.receive, self.discontinuity, 0.)
        self.transition('WAITING_CONFIG' if self.config_reason else 'WAITING_RAW',
                        self.config_reason or '等待双 IMU 数据')

    def reset_camera_motion(self):
        self.camera_fix = None
        if self.visual_delay is not None:
            self.visual_delay.reset()

    def discontinuity(self, reason):
        with self.lock:
            self.reset_camera_motion()
            self.reference = self.last_estimate = self.confirmed_at = None
            self.latest.clear()
            self.ingested_at.clear()
            self.clock_offsets.clear()
            self.samples.clear()
            self.observations.clear()
            self.stop_fixes.clear()
            self.settled_at = self.neutral_at = None
            self.travel_state = 'origin'
            self.clock = SourceClock(0., source_time_only=True)
            self.transition('WAITING_CONFIG' if self.config_reason else 'WAITING_REFERENCE',
                            self.config_reason or reason)

    def receive(self, sample):
        with self.lock:
            if self.clock.boot is not None and sample.boot_id != self.clock.boot:
                self.discontinuity('STM32 已重启，请静止后重建起点')
            previous = self.latest.get(sample.sensor)
            try:
                row = self.clock.align(sample)
                if previous and self.reference and (
                    row.time_host_s - previous.time_host_s > self.settings['imu_max_age_s']
                    or sample.host_received_monotonic_s - previous.sample.host_received_monotonic_s
                    > self.settings['imu_max_age_s']
                ):
                    self.discontinuity('IMU 积分区间缺失，请静止后重建起点')
                    return
                self.latest[sample.sensor] = row
                ingested = time.monotonic()
                self.ingested_at[sample.sensor] = ingested
                age = ingested - sample.host_received_monotonic_s
                timing = getattr(self, 'timing', None)
                if timing is not None and (age >= .100 or row.sequence_gap >= 3):
                    timing.record('imu_delivery', ingested, sensor=sample.sensor,
                                  sequence=sample.sequence, missing=row.sequence_gap, boot_id=sample.boot_id,
                                  received_monotonic_s=sample.host_received_monotonic_s,
                                  receiver_to_navigation_ms=1000*age, source_s=row.time_host_s)
                self.clock_offsets.append(sample.host_received_monotonic_s - row.time_host_s)
                self.samples.append(row)
                if self.reference:
                    self.ingest_imu(row)
                elif not self.config_reason and self.confirmed_at is None and len(self.latest) == 2:
                    if not self.plan_requested:
                        self.transition('WAITING_PLAN', '等待点击规划后采集起点')
                    elif self.rear_mode:
                        self.confirmed_at = sample.host_received_monotonic_s
                        self.transition('INITIALIZING', '自动采集车辆起点，等待有效视觉坐标与双 IMU 采样窗口')
                    else:
                        self.transition('WAITING_REFERENCE', '等待静止确认和视觉起点')
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                if 'Duplicate/out-of-order' not in str(exc):
                    self.discontinuity(str(exc))

    def begin_plan(self, since):
        with self.lock:
            if self.config_reason:
                raise ValueError(self.config_reason)
            self.reset_camera_motion()
            self.reference = self.last_estimate = None
            self.observations.clear()
            self.stop_fixes.clear()
            self.has_locked_origin = False
            self.neutral_at = self.settled_at = None
            self.travel_state = 'origin'
            self.plan_requested = True
            self.confirmed_at = since
            self.transition('INITIALIZING', '正在采集本次规划的视觉起点与双 IMU')

    def cancel_acquisition(self):
        with self.lock:
            self.reset_camera_motion()
            self.plan_requested = False
            self.reference = self.last_estimate = self.confirmed_at = None
            self.observations.clear()
            self.travel_state = 'origin'
            self.transition('WAITING_PLAN', '等待点击规划后采集起点')

    def request_reference(self, stationary_confirmed):
        with self.lock:
            if stationary_confirmed is not True:
                raise ValueError('请先确认车辆静止')
            if self.config_reason:
                raise ValueError(self.config_reason)
            if self.rear_mode:
                # Older terminal clients may still send this request after a fix.
                return
            self.reference = self.last_estimate = None
            self.confirmed_at = time.monotonic()
            self.transition('INITIALIZING', '保持静止，等待确认后采集的视觉与双 IMU')

    def observe_drive(self, kind, value):
        """Follow written travel frames and MCU-confirmed neutral, including work/return."""
        if kind not in ('tx', 'tx_timed', 'state', 'closed', 'error', 'io_error'):
            return
        if kind == 'io_error' and self.visual_delay is None:
            return
        if kind == 'tx_timed':
            written_at, value = value
            kind = 'tx'
        else:
            written_at = time.monotonic()
        with self.lock:
            if kind in ('closed', 'error', 'io_error') and self.visual_delay is not None:
                self.sent_drive = False
                self.visual_delay.written(written_at, 0)
                return
            if kind == 'tx':
                if value.startswith(b'SET '):
                    fields = value.split()
                    drive, turning = int(fields[1]), int(fields[2]) != 0
                elif value == b'STOP\n':
                    drive, turning = 0, False
                else:
                    return
                self.sent_drive = drive != 0
                if self.vision_xy_only:
                    if self.visual_delay is not None:
                        self.visual_delay.written(written_at, drive, turning)
                    return  # Keep the translation integrator held; yaw still updates.
                if (self.sent_drive or turning) and self.rear_mode and self.reference and self.travel_state != 'moving':
                    self.backend.release(self.mcu_time(time.monotonic()))
                    self.stop_fixes.clear()
                    self.neutral_at = self.settled_at = None
                    self.travel_state = 'moving'
                    self.reason = 'IMU 推算中，等待行驶期间的视觉位置'
                return
            if self.travel_state == 'origin' or not self.reference:
                return
            neutral = (kind == 'state' and not self.sent_drive and value.get('output_known')
                       and value.get('state') in ('armed','ready') and value.get('ack_axes')
                       and not any(value['ack_axes'][:2]) and not any(value['target'][:2]))
            if neutral:
                if self.neutral_at is None:
                    self.neutral_at = time.monotonic()
                    self.travel_state = 'settling'
                    self.reason = '行走已回中，等待车辆停稳'
            elif self.neutral_at is not None:
                self.neutral_at = self.settled_at = None
                self.stop_fixes.clear()
                self.travel_state = 'moving'
                self.backend.release(self.mcu_time(time.monotonic()))

    def mcu_time(self, mono):
        # A late radio packet should not shift the exposure time of a camera frame.
        return mono - min(self.clock_offsets)

    def imu_quiet_between(self, start, end):
        # Check coverage and motion on both acquisition clocks, including
        # the samples bracketing the complete interval of visual evidence.
        for side in ('front', 'rear'):
            rows = []
            for row in reversed(self.samples):
                if row.sample.sensor != side:
                    continue
                if row.time_host_s >= end:
                    rows = [row]
                else:
                    rows.append(row)
                    if row.time_host_s <= start:
                        break
            if (not rows or rows[0].time_host_s < end or rows[-1].time_host_s > start
                    or not self.static_imu_window(rows[::-1], end-start)):
                return False
        return True

    def update_travel_vision(self, vision, now):
        stamp = vision.get('capture_monotonic_s')
        if (not isinstance(stamp, (float,int)) or not np.isfinite(stamp)
                or not 0 <= now-stamp <= self.settings.get('vision_max_age_s', 1.2)
                or not self.fresh_pair(now)):
            self.stop_fixes.clear()
            return
        if stamp <= self.last_camera_stamp:
            return
        t = self.mcu_time(stamp)
        rear = self.backend.rear_at(t)
        if rear is None or t > self.latest['front'].time_host_s:
            return  # Try again if the camera frame preceded IMU delivery.
        self.last_camera_stamp = stamp
        if t <= self.backend.drive_start_mcu_s or t <= self.backend.filter_time:
            return
        candidates = [v for v in vision.get('loaders', []) if v.get('position', {}).get('valid')]
        if vision.get('status') != 'running' or vision.get('world_units') != 'm' or len(candidates) != 1:
            self.stop_fixes.clear()
            return
        marker = np.asarray(candidates[0]['position'].get('ground_xy_m'), dtype=float)
        if marker.shape != (2,) or not np.isfinite(marker).all():
            self.stop_fixes.clear()
            return
        pivot = marker - self.settings['marker_offset_m'] * np.array([np.cos(rear[0]), np.sin(rear[0])])
        if not self.pivot_in_field(pivot):
            self.stop_fixes.clear()
            return
        settings = self.config.get('stationary_detection') or {}
        tolerance = settings.get('visual_motion_m') or .01
        window = max(.25, settings.get('window_s') or .5)
        if self.stop_fixes and (stamp-self.stop_fixes[-1][0] > self.settings.get('vision_max_age_s',1.2)
                or any(np.linalg.norm(pivot-p) > tolerance for _,p in self.stop_fixes)):
            self.stop_fixes.clear()
        self.stop_fixes.append((stamp,pivot))
        while len(self.stop_fixes) > 3 and self.stop_fixes[1][0] <= stamp-window:
            self.stop_fixes.popleft()
        first = self.stop_fixes[0][0]
        stationary = (len(self.stop_fixes) >= 3 and stamp-first >= window
                      and self.imu_quiet_between(self.mcu_time(first),t))
        # Only lock at the present time after confirmed neutral, three *post-stop*
        # exposures, and quiet IMUs extending through the newest aligned sample.
        latest = min(row.time_host_s for row in self.latest.values())
        if (stationary and self.neutral_at is not None and first >= self.neutral_at+.5
                and self.imu_quiet_between(self.mcu_time(first), latest)):
            self.backend.hold(np.median([p for _,p in self.stop_fixes],axis=0))
            self.travel_state = 'corrected'
            self.reason = '已按停车后视觉坐标校正并锁位'
            accepted = True
        else:
            accepted = self.backend.update_planar(t, rear, pivot, stationary)
            if accepted:
                self.reason = '双 IMU 与视觉位置融合' if not stationary else '已按拍摄时刻确认静止并校正速度'
        self.fusion_detail = dict(capture_monotonic_s=stamp, age_s=now-stamp,
                                  pivot_xy_m=pivot.tolist(), stationary=stationary, accepted=accepted)
        if accepted:
            self.visual_count += 1

    def run(self):
        while not self.stop_event.wait(.05):
            with self.lock:
                if self.confirmed_at is None and self.travel_state not in ('moving','settling','waiting_visual'):
                    continue
                try:
                    self.tick(self.vision_feed.snapshot(), time.time(), time.monotonic())
                except (ValueError, KeyError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    self.stop_fixes.clear()
                    self.reason = str(exc)

    def stable_visual_window(self, obs, window):
        history = self.observations
        t = obs.capture_time_host_s
        if history and obs.frame_id != history[-1].frame_id:
            dt = t - history[-1].capture_time_host_s
            if dt <= 0 or dt > max(window, self.settings['imu_max_age_s']):
                history.clear()
        if not history or obs.frame_id != history[-1].frame_id:
            history.append(obs)
        cutoff = t - window
        while len(history) > 1 and history[1].capture_time_host_s <= cutoff:
            history.popleft()
        if len(history) < 2 or history[0].capture_time_host_s > cutoff:
            return False
        settings = self.config.get('stationary_detection') or {}
        tolerance = settings.get('visual_motion_m') or .01
        pivot = np.asarray(obs.pivot_world_m)
        return all(np.linalg.norm(pivot - row.pivot_world_m) <= tolerance for row in history)

    def static_imu_window(self, rows, window):
        settings = self.config.get('stationary_detection') or {}
        gyro_limit = settings.get('gyro_max_rad_s') or .02
        accel_limit = settings.get('accel_spread_m_s2') or .15
        times = [r.time_host_s for r in rows]
        if len(times) < 3 or max(np.diff(times)) > min(.25, window):
            return False
        gyro = np.array([r.sample.gyro_sensor_rad_s for r in rows])
        accel = np.array([r.sample.accel_sensor_m_s2 for r in rows])
        return (np.max(np.linalg.norm(gyro, axis=1)) <= gyro_limit
                and np.max(np.linalg.norm(accel - accel.mean(axis=0), axis=1)) <= accel_limit)

    def headings_at(self, brackets, anchor):
        # Evaluate the installed calibration at the actual samples bracketing the
        # camera capture. Live reception freshness is checked separately in tick.
        readings = []
        for pair in zip(*brackets):
            view = self.heading_view_factory(self.settings['imu_max_age_s'])
            for row in pair:
                view.receive(row.sample)
            stamp = max(row.sample.host_received_monotonic_s for row in pair)
            result = view.snapshot(stamp)
            if result['state'] != 'ready':
                raise ValueError(result['reason'])
            readings.append(result)
        before, after = readings
        if before.get('captured_utc') != after.get('captured_utc'):
            raise ValueError('航向基准已经更新，等待下一帧')
        headings = []
        for key, (left, right) in zip(('front_deg', 'rear_deg'), brackets):
            yaw = np.deg2rad(before[key])
            fraction = (anchor-left.time_host_s)/(right.time_host_s-left.time_host_s)
            headings.append(wrap(yaw+fraction*wrap(np.deg2rad(after[key])-yaw)))
        return headings

    def tick(self, vision, now_wall, now_mono):
        with self.lock:
            if self.rear_mode and self.reference and self.travel_state in ('moving','settling','waiting_visual'):
                self.update_travel_vision(vision, now_mono)
                return
            if self.confirmed_at is None or len(self.latest) != 2:
                return
            if self.rear_mode and self.sent_drive:
                self.confirmed_at = now_mono
                self.observations.clear()
                return
            window = float(self.config['reference_window_s'])
            if not np.isfinite(window) or window <= 0:
                raise ValueError('reference_window_s 必须为正数')
            if vision.get('status') != 'running' or not vision.get('capture_epoch'):
                self.observations.clear()
                raise ValueError('等待视觉起点坐标')
            capture = float(vision['capture_epoch']) - now_wall + now_mono
            if capture < self.confirmed_at + window:
                return
            rows = [r for r in self.samples if r.sample.host_received_monotonic_s >= self.confirmed_at]
            if not rows or not self.fresh_pair(now_mono):
                return
            # Minimum observed delay estimates the shared epoch; any residual
            # one-way latency affects the stationary anchor only, never IMU dt.
            offset = min(r.sample.host_received_monotonic_s - r.time_host_s for r in rows)
            anchor = capture - offset
            first = []
            brackets = []
            for side in ('front', 'rear'):
                group = [r for r in rows if r.sample.sensor == side]
                if not group or group[0].time_host_s > anchor - window or group[-1].time_host_s < anchor:
                    return
                window_rows = [r for r in group if anchor-window <= r.time_host_s < anchor]
                if not window_rows:
                    return
                left = window_rows[-1]
                right = next(r for r in group if r.time_host_s >= anchor)
                brackets.append((left, right))
                window_rows.append(right)
                if self.rear_mode and self.has_locked_origin:
                    # Include the sample bracketing the left edge to detect a gap there.
                    left = next(r for r in reversed(group) if r.time_host_s <= anchor-window)
                    check = ([left] if left is not window_rows[0] else []) + window_rows
                    if not self.static_imu_window(check, window):
                        self.reason = '自动采集起点：等待连续且静止的双 IMU 样本'
                        return
                if self.rear_mode:
                    after = [r.time_host_s for r in group if r.time_host_s > anchor]
                    if after and max(np.diff([anchor] + after)) > self.settings['imu_max_age_s']:
                        self.reason = '自动采集起点：等待数据间断后的新视觉帧'
                        return
                first.extend(window_rows)
            headings = self.headings_at(brackets, anchor)
            try:
                obs = visual_observation(vision, self.settings['marker_offset_m'], now_wall, now_mono,
                                         self.loader_selector, self.settings.get('field_polygon_m'), headings)
            except (ValueError, KeyError, TypeError):
                self.observations.clear()
                raise
            if self.rear_mode and self.has_locked_origin and not self.stable_visual_window(obs, window):
                self.reason = '自动采集起点：等待多个视觉帧确认车辆位置稳定'
                return
            if self.rear_mode:
                from stone_task import bucket_tip
                loader = self.loader_selector.select(vision['loaders'], vision['capture_epoch'])
                tip, source = bucket_tip(loader)
                if source != '3_4':
                    raise ValueError('建立基准需要看清铲斗前缘的 3、4 号点')
                length = float(self.config['straight_rear_to_bucket_m'])
                if not np.isfinite(length) or length <= 0:
                    raise ValueError('后 IMU 至铲斗前缘距离无效')
                obs = self.backend.set_geometry(tip, loader['position']['ground_xy_m'], obs,
                                                length, self.settings['marker_offset_m'],
                                                use_imu_heading=self.vision_xy_only)
            self.last_camera_stamp = float("-inf")
            self.fusion_detail = {}
            self.initialize(replace(obs, capture_time_host_s=anchor), first, True, self.config)
            self.reset_camera_motion()
            try:
                for row in rows:
                    if row.time_host_s > anchor:
                        self.ingest_imu(row)
            except Exception:
                self.discontinuity('基准后双 IMU 推算失败，请重新初始化')
                raise
            self.confirmed_at = None
            self.has_locked_origin = True
            if self.vision_xy_only:
                self.transition('VISION_POSITION', '车辆坐标来自相机，航向和铰接角来自双 IMU')
                return
            self.transition('INERTIAL_PREDICTION', '已锁定视觉起点；后 IMU 推算位移'
                            if self.rear_mode else '已锁定视觉起点；后续位置由 SPI 双 IMU 推算')
            if self.rear_mode:
                self.reason = '已锁定视觉起点，等待首条行走指令'

    def fresh_pair(self, now):
        limit = self.settings['imu_max_age_s']
        return len(self.latest) == 2 and all(
            0 <= now-row.sample.host_received_monotonic_s <= limit for row in self.latest.values()
        ) and abs(self.latest['front'].time_host_s-self.latest['rear'].time_host_s) <= limit

    def pivot_in_field(self, pivot):
        if self.settings.get('allow_visual_outside_field', False):
            return True
        polygon = self.settings.get('field_polygon_m')
        if polygon is None:
            return True
        poly = np.asarray(polygon)
        edges = np.roll(poly, -1, axis=0) - poly
        cross = edges[:, 0]*(pivot[1]-poly[:, 1]) - edges[:, 1]*(pivot[0]-poly[:, 0])
        return np.all(cross >= 0) or np.all(cross <= 0)

    def calibrated_yaw_at(self, side, stamp, reference):
        right = None
        for row in reversed(self.samples):
            if row.sample.sensor != side:
                continue
            if row.time_host_s > stamp:
                right = row
                continue
            yaw = calibrated_yaw(reference, row.sample)
            if row.time_host_s == stamp:
                return yaw
            if right is not None:
                dt = right.time_host_s - row.time_host_s
                if dt <= self.settings['imu_max_age_s']:
                    delta = wrap(calibrated_yaw(reference, right.sample) - yaw)
                    return wrap(yaw + delta * (stamp-row.time_host_s) / dt)
            break
        raise MissingHeadingBracket('等待指定时刻的双 IMU 航向')

    def rear_observation(self):
        row = self.latest.get('rear')
        if row is None:
            return None
        return dict(boot_id=row.sample.boot_id, sequence=row.sample.sequence,
                    source_s=row.time_host_s, received_monotonic_s=row.sample.host_received_monotonic_s,
                    ingested_monotonic_s=self.ingested_at.get('rear'))

    def camera_pose(self, attitude, now):
        scene = self.vision_feed.snapshot()
        read_at = time.monotonic()
        timing = getattr(self, 'timing', None)
        stamp = scene.get('capture_monotonic_s')
        max_age = self.settings.get('vision_max_age_s', 1.2)
        def unavailable(reason):
            if timing is not None:
                timing.vision(scene, read_at, max_age, reason)
            return dict(data_valid=True, state_valid=False, vision_position_stale=True,
                        data_origin='vision_xy', reason=reason)
        if (scene.get('status') != 'running' or scene.get('source') != '0'
                or scene.get('world_units') != 'm' or not isinstance(stamp,(float,int))
                or not 0 <= now-stamp <= max_age):
            return unavailable('等待相机 0 的新鲜 WORLD 坐标')
        if self.navigation_heading_view is None:
            self.navigation_heading_view = self.heading_view_factory(self.settings['imu_max_age_s'])
        try:
            reference = self.navigation_heading_view.saved()
            aligned = min(self.backend.last.values())
            front, rear = (self.calibrated_yaw_at(side, aligned, reference) for side in ('front','rear'))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            return dict(data_valid=True, state_valid=False, data_origin='vision_xy', reason=str(exc))
        if reference is not self.camera_heading_reference:
            self.camera_fix = None
            if self.visual_delay is not None:
                self.visual_delay.clear_fixes()
            self.camera_heading_reference = reference
        previous = self.camera_fix
        if previous is not None and stamp < previous[0]:
            return unavailable('视觉帧时间倒退，等待新帧')
        candidates = [v for v in scene.get('loaders', []) if v.get('position', {}).get('valid')]
        if len(candidates) != 1:
            return unavailable('等待唯一有效的车辆视觉坐标')
        if previous is None or stamp > previous[0]:
            try:
                marker = np.asarray(candidates[0]['position'].get('ground_xy_m'), dtype=float)
            except (TypeError, ValueError):
                return unavailable('车辆视觉坐标无效')
            if marker.shape != (2,) or not np.isfinite(marker).all():
                return unavailable('车辆视觉坐标无效')
            capture_mcu = self.mcu_time(stamp)
            try:
                rear_at_capture = self.calibrated_yaw_at('rear', capture_mcu, reference)
            except MissingHeadingBracket as exc:
                result = unavailable(str(exc))
                rear_sample = self.rear_observation()
                # Only a missing *newer* sample can clear this wait. A bad reference,
                # an expired pair or a hole in older history follows the normal policy.
                if rear_sample and rear_sample['source_s'] < capture_mcu:
                    gap = dict(frame_id=scene.get('frame_id'), capture_monotonic_s=stamp,
                               requested_source_s=capture_mcu, rear=rear_sample,
                               shortfall_ms=(capture_mcu-rear_sample['source_s'])*1000)
                    result['heading_gap'] = gap
                    if timing is not None:
                        timing.record('camera_heading_gap', read_at, **gap)
                return result
            except ValueError as exc:
                return unavailable(str(exc))
            rotation = planar(rear_at_capture)
            pivot = marker - rotation[:,0] * self.settings['marker_offset_m']
            if not self.pivot_in_field(pivot):
                return unavailable('车辆视觉坐标超出场地')
            rear_xy = pivot - rotation @ self.backend.rear_to_pivot
            velocity = None
            if previous is not None and stamp-previous[0] <= max_age:
                velocity = (pivot-previous[1]) / (stamp-previous[0])
            self.camera_fix = (stamp, pivot, rear_xy, velocity, capture_mcu)
        fix_stamp, pivot, rear_xy, velocity, capture_mcu = self.camera_fix
        if self.visual_delay is not None:
            raw = pivot
            offset = min(self.clock_offsets)
            pivot, estimated_at, mode = self.visual_delay.project(
                fix_stamp, raw, min(now, aligned + offset), self.samples, reference, offset)
            if not self.pivot_in_field(pivot):
                return unavailable('补偿后的车辆坐标超出场地')
            # Preserve rear_xy_m paired with position_sample_mcu_s for the
            # original per-camera-frame insertion displacement log.
            estimated_rear = pivot - planar(rear) @ self.backend.rear_to_pivot
            # Exposure time must remain unchanged for freshness, reverse gating
            # and verification that a new frame was taken AFTER stopping.
            attitude['position_estimate_monotonic_s'] = estimated_at
            attitude['vision_delay'] = dict(
                mode=mode, capture_monotonic_s=fix_stamp, estimate_monotonic_s=estimated_at,
                age_s=now-fix_stamp, raw_xy_m=raw.tolist(), offset_xy_m=(pivot-raw).tolist(),
                estimated_rear_xy_m=estimated_rear.tolist(),
                forward_speed_m_s=self.visual_delay.speed(1), reverse_speed_m_s=self.visual_delay.speed(-1))
        alpha = wrap(front - rear)
        attitude['channels']['front']['heading_deg'] = float(np.rad2deg(front))
        attitude['channels']['rear']['heading_deg'] = float(np.rad2deg(rear))
        attitude.update(data_origin='vision_xy', reason='视觉位置与双 IMU 姿态',
                        rear_observation=self.rear_observation(),
                        articulation_deg=float(np.rad2deg(alpha)),
                        heading_reference_file=self.navigation_heading_view.signature[0].name,
                        vehicle_state=[*pivot, front, alpha], rear_xy_m=rear_xy.tolist(),
                        position_sample_mcu_s=capture_mcu, position_capture_monotonic_s=fix_stamp,
                        velocity_world_m_s=None if velocity is None else [*velocity, 0.])
        if timing is not None:
            timing.vision(scene, read_at, max_age, None)
        return attitude

    def snapshot(self):
        with self.lock:
            now = time.monotonic()
            data_valid = self.fresh_pair(now)
            if self.reference is None:
                return dict(data_valid=data_valid, state_valid=False, reason=self.reason, data_origin='live_spi_eskf')
            if data_valid:
                offset = min(self.clock_offsets)
                if (self.rear_mode and self.backend.fixed_pivot is None
                        and now-offset-self.backend.filter_time > self.max_unobserved_s):
                    return dict(data_valid=True, state_valid=False, vision_position_stale=True,
                                reason='等待新的有效视觉坐标恢复定位', data_origin='live_spi_rear_odometry')
                attitude = self.backend.attitude() if self.rear_mode else self.attitude_snapshot(now-offset)
                if attitude and now-offset-attitude['sample_monotonic_s'] > self.settings['imu_max_age_s']:
                    attitude = None
                if attitude:
                    attitude['data_valid'] = True
                    attitude['sample_monotonic_s'] += offset
                    if self.vision_xy_only:
                        return self.camera_pose(attitude, now)
                    estimate = self.backend.estimate()
                    attitude['vehicle_state'] = estimate.navigation_state()
                    attitude['velocity_world_m_s'] = estimate.velocity_world_m_s
                    self.last_estimate = estimate
                    return attitude
            return dict(data_valid=data_valid, state_valid=False, reason='MISSING_OR_STALE_IMU', data_origin='live_spi_eskf')

    def status(self):
        with self.lock:
            info = super().status()
            info.update(auto_origin=self.rear_mode, travel_state=self.travel_state,
                        pending=self.missing if self.missing else ([] if self.reference else ['stationary_reference']),
                        omitted_bias_terms=missing_calibration(self.config, optional_biases=True),
                        integration_clock='unwrapped_stm32_seconds', visual_updates=self.visual_count,
                        travel_visual_update=dict(self.fusion_detail))
            return info
