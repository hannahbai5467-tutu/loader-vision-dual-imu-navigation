"""Geometry and output interlocks at a change of travel direction.

Distances are metres at the pivot. Times use the Pi monotonic clock.
Nothing in this module issues serial commands or authorizes motion.
"""
from collections import deque
from dataclasses import dataclass
import math

from .geometry import wrap


def gear_span(path, index):
    """Velocity in row j describes the movement *into* j, including at a cusp."""
    direction = path[index, 4] or path[min(index + 1, len(path)-1), 4]
    direction = int(direction > 0) - int(direction < 0)
    end = next((j-1 for j in range(index+1, len(path)) if path[j,4]*direction < 0), len(path)-1)
    return direction, end


@dataclass(frozen=True)
class ChangePoint:
    end: int
    direction: int
    distance: float
    along: float
    stop_at: float

    RADIUS = .035
    CRAWL = .065

    @classmethod
    def near(cls, path, arc, index, state, nav, *, span=None):
        direction, end = span if span is not None else gear_span(path, index)
        if not direction or end == len(path)-1 or arc[end] - arc[index] > .24:
            return None
        dx, dy = path[end,:2] - state[:2]
        distance = math.hypot(dx, dy)
        if distance > .18 and index < end-1:
            return None
        along = direction * (dx*math.cos(state[2]) + dy*math.sin(state[2]))
        half_step = .5*nav['nominal_drive_speed']/nav['control_hz']
        return cls(end, direction, distance, float(along), half_step)

    @property
    def stop_due(self):
        return self.along <= self.stop_at

    @property
    def brake_now(self):
        # Reverse has a variable working band. At crawl speed one output tick
        # plus one SET interval is shorter than half a fixed forward step.
        limit = min(self.stop_at,self.CRAWL*.10) if self.direction<0 else self.stop_at
        return self.along <= limit

    def reverse_cap(self, nav):
        """Reserve travel for output delay plus braking, d = v*t + v²/(2a)."""
        nominal = nav['nominal_drive_speed']
        if self.direction >= 0:
            return nominal
        if self.brake_now:
            return 0.
        decel = nav.get('preview', {}).get('acceleration_m_s2', .45)
        reserve = decel * .25
        speed = math.sqrt(reserve**2 + 2*decel*(self.along-.004)) - reserve
        # The slow band is a ceiling, never a minimum demand on the actuator.
        return min(nominal, max(self.CRAWL, speed))

    def cutoff(self, now, speed):
        """Budget the last reverse output, including one 50 ms SET interval."""
        return now + max(0., (self.along-.002)/max(self.CRAWL, speed) - .05)

    def details(self):
        return dict(change_index=self.end, direction=self.direction,
                    distance_m=self.distance, along_m=self.along)


def confirmed_axes(driver, now):
    """A request or a pre-existing DISARMED status is not a live SET receipt."""
    stamp = driver.get('last_ack')
    axes = driver.get('ack_axes')
    if (driver.get('state') == 'armed' and driver.get('output_known') and
            stamp is not None and 0 <= now-stamp < .3 and axes is not None and len(axes)==4):
        return tuple(axes)
    return None


class ShiftStop:
    """Hold both axes neutral through the SET receipt and post-stop observations."""
    def __init__(self, point, now):
        self.point = point
        self.requested = now
        self.neutral = None
        self.history = deque(maxlen=64)
        self.speed = None
        self.reason = '等待控制器确认行走和转向回中'

    def stable(self, now, driver, pose, stamp, imu):
        if now-self.requested > 5.:
            raise ValueError('换向时未能确认停稳，已停止任务')
        if (confirmed_axes(driver, now) != (0,0,0,0) or driver['last_ack'] <= self.requested
                or any(driver.get('target') or ())):
            self.neutral = None
            self.history.clear()
            self.reason = '等待控制器确认行走和转向回中'
            return False
        if self.neutral is None:
            self.neutral = driver['last_ack']
        self.reason = '等待停车后拍摄的新画面'
        if stamp is None or not self.neutral < stamp <= now:
            return False
        channels = imu['channels']
        rates = [channels[k]['heading_rate_deg_s'] for k in ('front','rear')]
        self.reason = '正在确认位置和双 IMU 已稳定'
        if any(not math.isfinite(x) or abs(x)>4. for x in rates):
            self.history.clear()
            return False
        if self.history and stamp <= self.history[-1][0]:
            return False
        # Check the original exposure, never extrapolated xy or multiple reads
        # of one camera frame. Differencing adjacent noisy fixes alone is brittle.
        xy = (imu.get('vision_delay') or {}).get('raw_xy_m',pose[:2])
        if not all(math.isfinite(x) for x in xy):
            self.history.clear()
            return False
        if self.history and stamp-self.history[-1][0] > .5:
            self.history.clear()
        self.history.append((stamp, tuple(xy), float(pose[2]), float(pose[3])))
        while len(self.history)>3 and stamp-self.history[1][0] >= .35:
            self.history.popleft()
        first, start, yaw, joint = self.history[0]
        if len(self.history)<3 or stamp-first<.35:
            return False
        self.speed = math.dist(xy,start)/(stamp-first)
        return self.speed < .025 and all(
            math.dist(p,start)<=.018 and abs(wrap(h-yaw))<=math.radians(2)
            and abs(j-joint)<=math.radians(2) for _,p,h,j in self.history)

    def valid_continuation(self, point, path, pose, *, travelled=False):
        if point is None or self.point.end != point.end or self.point.direction != point.direction:
            return False
        # A slow reverse can settle a few mm short of the prediction. Only
        # after both measured travel and a reverse SET receipt, allow up to
        # 20 mm shortfall, still inside the original 35 mm position tolerance.
        limit = .020 if point.direction<0 and travelled else point.stop_at
        if point.distance >= point.RADIUS or point.along > limit:
            return False
        # A 12 mm waypoint may be just behind a short stop. Inspect
        # at most one more waypoint, without looking across another shift.
        direction, end = gear_span(path,point.end+1)
        dx,dy = path[min(point.end+2,end), :2]-pose[:2]
        return direction == -point.direction and direction*(dx*math.cos(pose[2])+dy*math.sin(pose[2])) > 0.


class SteeringWatch:
    """Detect repeated opposing steering requests without any travel demand."""
    def __init__(self):
        self.sides = deque(maxlen=4)
        self.idle_since = None

    def check(self, axes, now, *, intentional_turn=False):
        drive, turn = axes[:2]
        if drive:
            self.sides.clear()
            self.idle_since = None
            return None
        if self.idle_since is None:
            self.idle_since = now
        if turn:
            side = 1 if turn>0 else -1
            if self.sides and self.sides[-1][0] == side:
                self.sides.pop()
            self.sides.append((side, now))
            if len(self.sides)==4 and now-self.sides[0][1] <= 3.:
                return '停车纠偏时转向连续换边，已回中'
        if not intentional_turn and now-self.idle_since >= 6.:
            return '连续 6 秒无行走指令，已回中'
        return None
