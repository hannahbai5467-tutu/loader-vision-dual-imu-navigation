"""Protocol and state machine for the delivered G431 MCP4728 firmware."""
from collections import deque
import re

AXES = (
    ('drive', '车辆前后', 'A / U1第6脚', '后退', '前进', False),
    ('steer', '车辆转向', 'B / U1第7脚', '左转', '右转', True),
    ('lift', '铲臂升降', 'D / U1第9脚', '下降', '上升', True),
    ('bucket', '铲斗收放', 'C / U1第8脚', '卸载', '装载', False),
)
ZERO = (0, 0, 0, 0)
STATUS = re.compile(r'^(DISARMED|ARMED|FAULT) OUTPUT=(WRITTEN|UNKNOWN) (?:TARGET_)?CODE=(\d+),(\d+),(\d+),(\d+) I2C_ERR=(\d+)$')

def checked_axes(values):
    if len(values) != 4:
        raise ValueError('需要四个控制量')
    result = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, int) or not -1000 <= v <= 1000:
            raise ValueError('每轴必须为 -1000～1000 的整数')
        result.append(v)
    return tuple(result)

def firmware_axes(values):
    """UI drive/steer/lift/bucket -> unchanged MCU's original SET fields."""
    drive, steer, lift, bucket = checked_axes(values)
    return drive, steer, -bucket, -lift

def set_frame(values):
    return ('SET %d %d %d %d\n' % firmware_axes(values)).encode('ascii')

def physical_codes(values):
    """DAC codes in MCU STATUS order A/B/C/D; UI axes remain logical."""
    drive, steer, lift, bucket = checked_axes(values)
    return (target_code(0, drive), target_code(1, steer),
            target_code(3, bucket), target_code(2, lift))

def target_code(index, command):
    if index not in range(4):
        raise ValueError('通道错误')
    checked_axes((command, 0, 0, 0))
    x = command if AXES[index][5] else -command
    mv = 1600 + (1700 * x + 500) // 1000 if x >= 0 else 1600 - (1600 * -x + 500) // 1000
    return min(4095, (mv * 4096 + 1650) // 3300)

def target_voltage(index, command):
    return target_code(index, command) * 3.3 / 4096

class Session:
    """Pure, testable state machine. Serial I/O is owned by one worker thread."""
    def __init__(self, now):
        self.state = 'handshake'
        self.phase = 'stop'
        self.target = ZERO
        self.ack_axes = None
        self.ack_codes = None
        self.output_known = False
        self.continuous = True
        self.period = .05
        self.next_send = now
        self.deadline = now + 1.0
        self.last_status = now
        self.last_ack = None
        self.last_line = '等待 MCU 应答'
        self.reason = ''
        self.motion_count = 0
        self.ack_count = 0
        self.pending = deque()
        self.outgoing = deque([b'STOP\n'])
        self.events = deque()
        self.buffer = bytearray()

    def update_target(self, values):
        self.target = checked_axes(values)

    def configure(self, continuous, period_ms):
        if isinstance(period_ms, bool) or not isinstance(period_ms, int) or not 20 <= period_ms <= 200:
            raise ValueError('发送周期必须为20～200ms')
        self.continuous = bool(continuous)
        self.period = period_ms / 1000

    def arm(self, now):
        if self.state != 'ready':
            return False
        self.target = ZERO
        self.outgoing.clear()
        self.pending.clear()
        self.state = 'arming'
        self.deadline = now + .4
        self.outgoing.append(b'ARM\n')
        self.events.append(('reset', '使能前四路回中'))
        return True

    def stop(self, now, reason='已请求停止回中'):
        self.target = ZERO
        self.pending.clear()
        self.outgoing.clear()
        self.state = 'stopping'
        self.phase = 'stop'
        self.deadline = now + .6
        self.reason = reason
        self.outgoing.append(b'STOP\n')
        self.events.append(('reset', reason))

    def once(self, now):
        if self.state != 'armed':
            return False
        self._motion(now)
        return True

    def _motion(self, now):
        if len(self.pending) >= 4:
            return
        self.outgoing.append(set_frame(self.target))
        self.pending.append((self.target, now))
        self.motion_count += 1
        self.next_send = now + self.period

    def feed(self, data, now):
        self.buffer.extend(data)
        if len(self.buffer) > 4096:
            self.buffer.clear()
            self.stop(now, 'MCU应答过长，已请求停止')
            return
        while b'\n' in self.buffer:
            raw, _, rest = self.buffer.partition(b'\n')
            self.buffer = bytearray(rest)
            try:
                text = raw.rstrip(b'\r').decode('ascii')
            except UnicodeDecodeError:
                self.stop(now, 'MCU应答编码异常')
                continue
            self._line(text, now)

    def _line(self, text, now):
        self.last_line = text
        if text != 'OK SET':
            self.events.append(('rx', text))
        if text == 'OK STOP':
            self.last_ack = now
            self.ack_axes = ZERO
            self.ack_codes = (1986,) * 4
            self.output_known = True
            if self.state in ('handshake', 'stopping') and self.phase == 'stop':
                self.phase = 'status'
                self.outgoing.append(b'STATUS\n')
            return
        match = STATUS.fullmatch(text)
        if match:
            state, known, *numbers = match.groups()
            codes = tuple(map(int, numbers[:4]))
            err = int(numbers[4])
            if any(c > 4095 for c in codes):
                self.stop(now, 'MCU返回非法DAC码值')
                return
            self.last_ack = now
            self.output_known = known == 'WRITTEN'
            self.ack_codes = codes if self.output_known else None
            if state == 'FAULT' or not self.output_known or err:
                self.state = 'fault'
                self.target = ZERO
                self.pending.clear()
                self.outgoing.clear()
                self.events.append(('reset', 'MCU / DAC故障，请检查接线'))
            elif self.state in ('handshake', 'stopping') and self.phase == 'status':
                if state != 'DISARMED' or codes != (1986,) * 4:
                    self.stop(now, 'MCU未确认四路中位')
                else:
                    self.state = 'ready'
                    self.reason = 'MCU已确认回中，等待使能'
                    self.target = ZERO
            elif self.state == 'fault' and state == 'DISARMED' and codes == (1986,) * 4:
                self.state = 'ready'
                self.reason = '故障已恢复，需要重新使能'
            elif self.state == 'armed' and state != 'ARMED':
                self.stop(now, 'MCU已取消使能')
            return
        if text == 'OK ARM' and self.state == 'arming':
            self.state = 'armed'
            self.target = ZERO
            self.reason = '已使能'
            self.last_ack = now
            self._motion(now)  # Keep the 500ms firmware deadline alive immediately.
            return
        if text == 'OK SET':
            if self.state == 'armed' and self.pending:
                self.ack_axes, _ = self.pending.popleft()
                self.ack_codes = physical_codes(self.ack_axes)
                self.output_known = True
                self.last_ack = now
                self.ack_count += 1
            return
        if text.startswith('ERR') or text.startswith('STOP TIMEOUT') or text.startswith('RECOVERED'):
            if self.state not in ('stopping', 'fault'):
                self.stop(now, text)
            if text.startswith('ERR DAC'):
                self.output_known = False
                self.ack_codes = None

    def tick(self, now, ui_fresh=True):
        if self.state in ('armed', 'arming') and not ui_fresh:
            self.stop(now, '界面长时间无响应，已请求停止')
        if self.state in ('handshake', 'arming', 'stopping') and now >= self.deadline:
            if self.state == 'arming':
                self.stop(now, '使能应答超时')
            else:
                self.state = 'fault'
                self.output_known = False
                self.target = ZERO
                self.pending.clear()
                self.outgoing.clear()
                self.events.append(('reset', 'MCU未确认回中，请检查串口与供电'))
        if self.state == 'armed':
            if self.pending and now - self.pending[0][1] >= .3:
                self.stop(now, '运动应答超时，已请求停止')
            elif self.continuous and now >= self.next_send:
                self._motion(now)
        if self.state in ('ready', 'fault') and now - self.last_status >= 1.0:
            self.last_status = now
            self.outgoing.append(b'STATUS\n')

    def drain(self):
        frames = list(self.outgoing)
        self.outgoing.clear()
        return frames
