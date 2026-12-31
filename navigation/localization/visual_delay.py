"""Reconstruct a camera fix at the time of the aligned IMUs, without extrapolating
past a neutral command. All public times are Pi CLOCK_MONOTONIC seconds.
"""
from collections import deque
import math
from statistics import median

import numpy as np

from artic_nav.geometry import advance
from .contracts import wrap
from .heading_reference import calibrated_yaw


class VisualDelay:
    # SET is normally refreshed every 50 ms. Do not extend a lost motion stream
    # beyond the serial session's 300 ms acknowledgement timeout.
    COMMAND_GAP_S = .30
    MAX_IMU_GAP_S = .25
    SPEED_WINDOW_S = .30

    def __init__(self, geometry, nominal_speed, drive_fraction):
        self.geometry = geometry
        self.nominal = float(nominal_speed)
        self.drive_fraction = drive_fraction
        self.commands = deque(maxlen=512)
        self.reset()

    def reset(self):
        self.commands.clear()
        self.clear_fixes()

    def clear_fixes(self):
        self.anchor = None
        self.last_stamp = None
        self.speeds = {1: deque(maxlen=5), -1: deque(maxlen=5)}

    def written(self, stamp, axis, steering=False):
        """Only successfully written SET/STOP frames enter the motion history."""
        if self.commands and stamp < self.commands[-1][0]:
            self.reset()
        self.commands.append((stamp, self.drive_fraction(axis), bool(steering)))

    def speed(self, direction):
        samples = self.speeds[direction]
        return median(samples) if samples else self.nominal

    def _segments(self, start, end):
        """Clip the written command stream to [exposure, aligned IMU time]."""
        segments = []
        for t, drive, turning in reversed(self.commands):
            if t >= end:
                continue
            stop = min(end, t + self.COMMAND_GAP_S)
            begin = max(start, t)
            if stop > begin and (drive or turning):
                segments.append((begin, stop, drive))
            if t <= start:
                break
            end = t
        segments.reverse()
        return segments

    @staticmethod
    def _angles(times, samples, reference, offset):
        # Read just the bracketing history. UARTs can arrive at different times.
        rows = {'front': [], 'rear': []}
        for row in reversed(samples):
            side = rows[row.sample.sensor]
            if not side or side[-1][0] > times[0]:
                try:
                    heading = calibrated_yaw(reference, row.sample)
                except ValueError:
                    # Bad history must not invalidate an otherwise usable fix
                    # or contaminate a speed calibration after a sensor reset.
                    return None
                side.append((row.time_host_s + offset, heading))
            if all(x and x[-1][0] <= times[0] for x in rows.values()):
                break
        result = []
        for side in rows.values():
            if not side or side[-1][0] > times[0]+1e-8 or side[0][0] < times[-1]-1e-8:
                return None
            stamps, angles = zip(*reversed(side))
            if any(b-a > VisualDelay.MAX_IMU_GAP_S for a,b in zip(stamps, stamps[1:])):
                return None
            result.append(np.interp(times, stamps, np.unwrap(angles)))
        return result

    def _learn(self, stamp, pivot, samples, reference, offset):
        # A camera delta at the pivot includes rotation of the front axle arm.
        # Compare *axle* displacement to integrated drive direction, not the
        # magnitude of noisy frame-to-frame XY differences.
        if self.last_stamp == stamp:
            return
        self.last_stamp = stamp
        anchor = self.anchor
        if anchor is not None and stamp - anchor[0] < self.SPEED_WINDOW_S:
            return
        self.anchor = (stamp, pivot.copy())
        if anchor is None or not 0 < stamp - anchor[0] <= 1.2:
            return
        start, previous = anchor
        parts = self._segments(start, stamp)
        if not parts:
            return
        direction = 1 if parts[0][2] > 0 else -1
        if (any(u*direction <= 0 for _,_,u in parts) or
                sum(b-a for a,b,_ in parts) < stamp-start-1e-6):
            return  # A pause, reversal or missing command invalidates this fit.
        times = [start] + [b for _,b,_ in parts]
        yaw = self._angles(times, samples, reference, offset)
        if yaw is None:
            return
        front = yaw[0]
        unit = lambda a: np.array([math.cos(a), math.sin(a)])
        axle_delta = pivot - previous + self.geometry['front_length']*(unit(front[-1])-unit(front[0]))
        exposure = sum((b-a)*u*unit((front[i]+front[i+1])*.5)
                       for i,(a,b,u) in enumerate(parts))
        norm2 = float(exposure @ exposure)
        if norm2 < .15**2:
            return
        speed = float(axle_delta @ exposure) / norm2
        if (.5*self.nominal <= speed <= 1.5*self.nominal and
                np.linalg.norm(axle_delta - speed*exposure) <= .025):
            self.speeds[direction].append(speed)

    def project(self, stamp, pivot, end, samples, reference, offset):
        """Always replay from the unmodified observation, including repeated reads."""
        position = pivot.copy()
        if end <= stamp:
            return position, stamp, 'awaiting_imu'
        self._learn(stamp, pivot, samples, reference, offset)
        parts = self._segments(stamp, end)
        if not parts:
            return position, end, 'neutral'
        times = [t for a,b,_ in parts for t in (a,b)]
        yaw = self._angles(times, samples, reference, offset)
        if yaw is None:
            return position, stamp, 'imu_history_gap'
        front, rear = yaw
        speeds = {sign:self.speed(sign) for sign in (-1,1)}
        for i,(a,b,u) in enumerate(parts):
            k = 2*i
            dt = b-a
            alpha = wrap(front[k] - rear[k])
            rate = wrap(front[k+1] - rear[k+1] - alpha) / dt
            v = u * speeds[1 if u >= 0 else -1]
            # Honor the measured yaw and joint at each boundary, not a free
            # running model heading. The model advances XY only.
            position = advance([*position,front[k],alpha],v,rate,dt,self.geometry)[:2]
        return position, end, 'replayed'
