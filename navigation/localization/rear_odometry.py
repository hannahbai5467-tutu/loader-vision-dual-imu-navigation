"""Rear IMU translation and two independent attitudes on the shared MCU clock."""
from collections import deque
from dataclasses import replace
import math

import numpy as np

from .contracts import WorldEstimate, wrap
from .joint_eskf import exp_so3
from .mounts import SensorMount


def planar(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


class RearOdometry:
    def set_geometry(self, tip_xy, marker_xy, obs, length, marker_offset):
        # In the front frame, tip - marker = [arm, 0] - R(-alpha)[marker_offset, 0].
        # Its lateral component is known from the IMU articulation alone.
        alpha = wrap(obs.front_yaw_rad - obs.rear_yaw_rad)
        delta = tip_xy - np.asarray(marker_xy, dtype=float)
        distance = float(np.linalg.norm(delta))
        lateral = marker_offset * math.sin(alpha)
        if not np.isfinite(distance) or distance <= abs(marker_offset):
            raise ValueError('等待车身标记与铲斗前缘能区分方向的 WORLD 坐标')
        front = wrap(math.atan2(delta[1], delta[0]) - math.asin(lateral / distance))
        rear = wrap(front - alpha)
        arm = math.sqrt(distance**2 - lateral**2) + marker_offset * math.cos(alpha)
        if not 0 < arm < length:
            raise ValueError('视觉铰接轴到铲斗前缘的距离与实测车长不符，等待下一帧')
        pivot = marker_xy - planar(rear) @ np.array([marker_offset, 0.])
        self.pivot_to_tip = np.array([arm, 0.])
        self.rear_to_pivot = np.array([length, 0.]) - self.pivot_to_tip
        self.start = pivot - planar(rear) @ self.rear_to_pivot
        return replace(obs, pivot_world_m=(*pivot, 0.), front_yaw_rad=front, rear_yaw_rad=rear)

    def initialize(self, reference, calibration):
        self.sign = calibration['specific_force_sign']
        if self.sign not in (-1, 1):
            raise ValueError('Invalid specific force sign')
        self.position = self.start.copy()
        self.velocity = np.zeros(2)
        self.mount, self.level, self.yaw, self.bias, self.last, self.history = {}, {}, {}, {}, {}, {}
        self.accel_deadband = float(calibration['rear_static_deadband_m_s2'])
        if not np.isfinite(self.accel_deadband) or self.accel_deadband < 0:
            raise ValueError('静止加速度噪声范围无效')
        self.previous_accel = np.zeros(2)
        self.visual_std = float(calibration.get('visual_position_std_m') or .02)
        self.accel_density = float(calibration.get('planar_accel_noise_density') or .12)
        if not all(np.isfinite(v) and v > 0 for v in (self.visual_std, self.accel_density)):
            raise ValueError('平面定位噪声参数必须是有限正数')
        self.fixed_pivot = np.array(reference.pivot_world_m[:2], dtype=float)
        self.drive_start_mcu_s = reference.time_host_s
        for side, yaw in [('front', reference.front_yaw_rad), ('rear', reference.rear_yaw_rad)]:
            mount = SensorMount(calibration[side]['rotation_body_from_sensor'], [0., 0., 0.]).rotation
            self.mount[side] = mount
            self.bias[side] = mount @ reference.gyro_static_mean_sensor_rad_s[side]
            f = self.sign * mount @ reference.accel_static_reference_sensor_m_s2[side]
            if not np.all(np.isfinite(f)) or np.linalg.norm(f) < 1.:
                raise ValueError('静止窗口的重力方向无效')
            roll = math.atan2(f[1], f[2])
            pitch = math.atan2(-f[0], math.hypot(f[1], f[2]))
            self.level[side] = exp_so3([0,pitch,0]) @ exp_so3([roll,0,0])
            self.yaw[side] = yaw
            if side == 'rear':
                self.static_force = f
            self.last[side] = reference.time_host_s
            self.history[side] = deque(maxlen=256)
            self.record(side, reference.time_host_s, yaw, 0.)

    def record(self, side, t, yaw, rate):
        self.history[side].append((t, np.r_[yaw, rate, self.position, self.velocity]))

    def hold(self, pivot):
        self.fixed_pivot = np.array(pivot[:2], dtype=float)
        self.position = self.fixed_pivot - planar(self.yaw['rear']) @ self.rear_to_pivot
        self.velocity.fill(0.)
        self.previous_accel.fill(0.)
        # The aligned estimate may still interpolate rows from before this fix.
        for _, row in self.history['rear']:
            row[2:4] = self.fixed_pivot - planar(row[0]) @ self.rear_to_pivot
            row[4:6] = 0.

    def release(self, mcu_time):
        if self.fixed_pivot is not None:
            self.drive_start_mcu_s = mcu_time
            self.filter_time = mcu_time
            # X and Y have identical, independent position/velocity covariances.
            self.pv_cov = np.diag([self.visual_std**2, .03**2])
            self.fixed_pivot = None

    def rear_at(self, t):
        """Rear yaw, yaw rate, WORLD x/y and velocity at camera exposure."""
        history = self.history['rear']
        if not history[0][0] <= t <= history[-1][0]:
            return None
        right_t, right = history[-1]
        for left_t, left in reversed(history):
            if t == left_t:
                return left.copy()
            if left_t < t:
                dt = t - left_t
                w = dt / (right_t - left_t)
                sample = left + w * (right - left)
                sample[0] = wrap(left[0] + w * wrap(right[0] - left[0]))
                # Reconstruct backwards from the right sample with the same
                # constant acceleration that produced the IMU integration step.
                sample[2:4] = right[2:4] - .5 * (right_t-t) * (sample[4:6]+right[4:6])
                return sample
            right_t, right = left_t, left

    def update_planar(self, t, rear, pivot_xy, stationary, *, visual_std=None, detail=None):
        if self.fixed_pivot is not None or t <= self.filter_time:
            return False
        dt = t - self.filter_time
        transition = np.array([[1., dt], [0., 1.]])
        process = self.accel_density**2 * np.array([[dt**3/3, dt**2/2], [dt**2/2, dt]])
        cov = transition @ self.pv_cov @ transition.T + process
        residual = pivot_xy - (rear[2:4] + planar(rear[0]) @ self.rear_to_pivot)
        # A less reliable fix gets a smaller gain, never a wider outlier gate.
        if residual @ residual > 16 * (cov[0,0] + self.visual_std**2):
            return False
        if visual_std is None:
            visual_std = self.visual_std
        variance = cov[0,0] + visual_std**2
        gain = cov[:,0] / variance
        if detail is not None:
            detail['position_gain'] = float(gain[0])
        delta = np.outer(gain, residual)
        cov = cov - np.outer(gain, cov[0])
        if stationary:
            # Condition on zero rear velocity at exposure, never at arrival.
            gain = cov[:,1] / cov[1,1]
            delta -= np.outer(gain, rear[4:6] + delta[1])
            cov -= np.outer(gain, cov[1])
        self.pv_cov = (cov + cov.T) / 2
        self.filter_time = t
        # Acceleration and headings are independent of x/y and velocity. For
        # every later IMU sample the exact replay is dp + (sample_t-t)*dv.
        history = self.history['rear']
        for stamp, row in history:
            if stamp >= t:
                row[2:4] += delta[0] + (stamp-t)*delta[1]
                row[4:6] += delta[1]
        if all(stamp != t for stamp, _ in history):
            rear[2:4] += delta[0]
            rear[4:6] += delta[1]
            if len(history) == history.maxlen:
                history.popleft()
            index = next(i for i,(stamp,_) in enumerate(history) if stamp > t)
            history.insert(index, (t, rear))
        self.position = history[-1][1][2:4].copy()
        self.velocity = history[-1][1][4:6].copy()
        return True

    def predict(self, row):
        s, t = row.sample, row.time_host_s
        side = s.sensor
        dt = t - self.last[side]
        if dt <= 0:
            raise ValueError('Duplicate/out-of-order IMU')
        mount = self.mount[side]
        gyro = mount @ s.gyro_sensor_rad_s - self.bias[side]
        rate = float(self.level[side][2] @ gyro)
        yaw = wrap(self.yaw[side] + rate * dt)
        if side == 'rear' and self.fixed_pivot is not None:
            self.position = self.fixed_pivot - planar(yaw) @ self.rear_to_pivot
        elif side == 'rear' and t > self.drive_start_mcu_s:
            dt = min(dt, t - self.drive_start_mcu_s)
            # On a level floor, keep the tilt measured at the stationary start.
            # Re-integrating roll/pitch gyro bias leaks gravity into horizontal speed.
            force = self.sign * mount @ s.accel_sensor_m_s2 - self.static_force
            acc = planar(yaw) @ (self.level[side] @ force)[:2]
            if np.linalg.norm(acc) <= self.accel_deadband:
                acc = np.zeros(2)
            a = (self.previous_accel + acc) / 2
            self.position += self.velocity * dt + .5 * a * dt**2
            self.velocity += a * dt
            self.previous_accel = acc
        self.yaw[side], self.last[side] = yaw, t
        self.record(side, t, yaw, rate)

    def aligned(self):
        t = min(self.last.values())
        values = {}
        for side, history in self.history.items():
            right = history[-1]
            for left in reversed(history):
                if left[0] <= t:
                    a = left[1]
                    if t > left[0]:
                        delta = right[1] - a
                        delta[0] = wrap(delta[0])
                        a = a + delta * ((t-left[0])/(right[0]-left[0]))
                    values[side] = a
                    break
                right = left
            else:
                raise ValueError('等待双 IMU 时间对齐')
        return t, values

    def estimate(self):
        t, channels = self.aligned()
        front, rear = channels['front'], channels['rear']
        arm = planar(rear[0]) @ self.rear_to_pivot
        pivot = rear[2:4] + arm
        velocity = rear[4:6] + rear[1] * np.array([-arm[1], arm[0]])
        if self.fixed_pivot is not None:
            pivot, velocity = self.fixed_pivot, (0., 0.)
        return WorldEstimate(t, (*pivot, 0.), (*velocity, 0.), front[0], rear[0],
                             True, 'rear_imu_displacement')

    def attitude(self):
        t, values = self.aligned()
        return dict(state_valid=True, reason='后 IMU 位移与双车架航向',
                    data_origin='live_spi_rear_odometry', sample_monotonic_s=t,
                    position_sample_mcu_s=t, rear_xy_m=values['rear'][2:4].tolist(),
                    pivot_to_tip_m=self.pivot_to_tip.tolist(),
                    channels={n:dict(heading_deg=math.degrees(v[0]),heading_rate_deg_s=math.degrees(v[1]))
                              for n,v in values.items()},
                    articulation_deg=math.degrees(wrap(values['front'][0]-values['rear'][0])),
                    alignment_source_delay_s=0., warnings=[])
