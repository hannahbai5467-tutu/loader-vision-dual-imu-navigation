"""A single-owner serial thread; no Tk calls and no motion replay on reconnect."""
import queue
import threading
import time
from protocol import Session, ZERO, target_code

class DemoPort:
    """Offline emulator of the UNCHANGED MCU wire protocol, not the UI axes.

    target stores the firmware's original four SET fields. It deliberately
    does not reverse the PC mapping, so STATUS remains physical A/B/C/D.
    Never opens a COM port.
    """
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.rx = bytearray()
        self.is_open = True
        self.armed = False
        self.target = ZERO
        self.last_set = clock()
        self.history = []

    def _timeout(self):
        if self.armed and self.clock() - self.last_set >= .5:
            self.armed = False
            self.target = ZERO
            self.rx.extend(b'STOP TIMEOUT\r\n')

    @property
    def in_waiting(self):
        self._timeout()
        return len(self.rx)

    def read(self, count):
        self._timeout()
        data = bytes(self.rx[:count])
        del self.rx[:count]
        return data

    def write(self, data):
        self.history.append(bytes(data))
        for line in data.decode('ascii').splitlines():
            if line == 'STOP':
                self.armed = False
                self.target = ZERO
                reply = 'OK STOP'
            elif line == 'STATUS':
                codes = ','.join(str(target_code(i,v)) for i,v in enumerate(self.target))
                reply = f'{"ARMED" if self.armed else "DISARMED"} OUTPUT=WRITTEN CODE={codes} I2C_ERR=0'
            elif line == 'ARM':
                self.armed = True
                self.target = ZERO
                self.last_set = self.clock()
                reply = 'OK ARM'
            elif line.startswith('SET '):
                values = tuple(map(int, line.split()[1:]))
                if not self.armed:
                    reply = 'ERR NOT_ARMED'
                elif len(values) != 4 or any(abs(v)>1000 for v in values):
                    reply = 'ERR FORMAT STOP'
                    self.armed = False
                    self.target = ZERO
                else:
                    self.target = values
                    self.last_set = self.clock()
                    reply = 'OK SET'
            else:
                reply = 'ERR FORMAT STOP'
            self.rx.extend((reply+'\r\n').encode('ascii'))
        return len(data)

    def close(self):
        self.is_open = False

class SerialWorker(threading.Thread):
    def __init__(self, port, demo=False, factory=None):
        super().__init__(daemon=True, name='G431 serial')
        self.port_name = port
        self.demo = demo
        self.factory = factory
        self.messages = queue.Queue(maxsize=200)
        self.commands = queue.Queue(maxsize=20)
        self.stop_request = threading.Event()
        self.neutral_check = threading.Event()
        self.close_request = threading.Event()
        self.lock = threading.Lock()
        self.target = ZERO
        self.target_deadline = None
        self.continuous = True
        self.period_ms = 50
        self.timed_tx = False
        self.ui_heartbeat = time.monotonic()
        self.port = None

    def update(self, target=None, continuous=None, period_ms=None, *, deadline=None):
        with self.lock:
            if target is not None:
                self.target = tuple(target)
                self.target_deadline = deadline
            if continuous is not None:
                self.continuous = continuous
            if period_ms is not None:
                self.period_ms = period_ms
            self.ui_heartbeat = time.monotonic()

    def request(self, command):
        if command == 'stop':
            with self.lock:
                self.target = ZERO
            self.stop_request.set()
        else:
            try:
                self.commands.put_nowait(command)
            except queue.Full:
                self.stop_request.set()

    def shutdown(self):
        self.stop_request.set()
        self.close_request.set()

    def emit(self, kind, value):
        try:
            self.messages.put_nowait((kind, value))
        except queue.Full:
            # A blocked UI cannot accumulate unbounded state or keep driving.
            self.stop_request.set()

    def write(self, data):
        started=time.monotonic()
        try:
            if self.port.write(data) != len(data):
                raise OSError('串口未完整发送数据')
        except Exception as exc:
            # Record the failed transfer before cleanup replaces state with closed.
            # Never retry/replay a motion frame after a partial or timed-out write.
            self.emit('io_error',{'operation':'write','frame':data.decode('ascii',errors='replace').strip(),
                'started_s':started,'elapsed_ms':round((time.monotonic()-started)*1000,3),'port':self.port_name,
                'error':f'{type(exc).__name__}: {exc}'})
            raise

    def run(self):
        try:
            if self.factory is not None:
                self.port = self.factory()
            elif self.demo:
                self.port = DemoPort()
            else:
                import serial
                self.port = serial.Serial(port=None, baudrate=115200, timeout=0, write_timeout=.25)
                self.port.dtr = False
                self.port.rts = False
                self.port.port = self.port_name
                self.port.open()
                self.port.reset_input_buffer()
            self.emit('opened', self.port_name)
            session = Session(time.monotonic())
            last_snapshot = 0.0
            checking_neutral = status_sent = False
            while not self.close_request.is_set():
                now = time.monotonic()
                if self.stop_request.is_set():
                    self.stop_request.clear()
                    while not self.commands.empty():
                        try: self.commands.get_nowait()
                        except queue.Empty: break
                    session.stop(now)
                with self.lock:
                    if self.target_deadline is not None and now >= self.target_deadline:
                        self.target = ZERO
                        self.target_deadline = None
                    target, continuous, period, heartbeat = self.target, self.continuous, self.period_ms, self.ui_heartbeat
                session.configure(continuous, period)
                session.update_target(target)
                try:
                    action = self.commands.get_nowait()
                except queue.Empty:
                    action = None
                if action == 'arm':
                    with self.lock: self.target = ZERO
                    session.arm(now)
                elif action == 'once':
                    session.once(now)
                elif action == 'status':
                    session.outgoing.append(b'STATUS\n')
                waiting = min(4096, self.port.in_waiting)
                if waiting:
                    session.feed(self.port.read(waiting), now)
                # Accept only a status received AFTER we wrote STATUS in this STOP exchange.
                confirmed = (checking_neutral and status_sent and waiting and session.state == 'ready'
                             and any(kind == 'rx' and value == 'DISARMED OUTPUT=WRITTEN CODE=1986,1986,1986,1986 I2C_ERR=0'
                                     for kind, value in session.events))
                if self.neutral_check.is_set():
                    self.neutral_check.clear()
                    if session.state == 'ready':
                        session.stop(now)
                        checking_neutral, status_sent = True, False
                    else:
                        self.emit('neutral_reset_result', False)
                session.tick(now, now-heartbeat < .50)
                for frame in session.drain():
                    self.write(frame)
                    if self.timed_tx:
                        # Stamp the successful write here, before the driver's
                        # asynchronous queue and any contention with the solver.
                        self.emit('tx_timed', (time.monotonic(), frame))
                    else:
                        self.emit('tx', frame)
                    if checking_neutral and frame == b'STOP\n':
                        status_sent = confirmed = False
                    if checking_neutral and frame == b'STATUS\n':
                        status_sent = True
                while session.events:
                    kind, data = session.events.popleft()
                    if kind == 'reset':
                        with self.lock: self.target = ZERO
                        if checking_neutral and data != '已请求停止回中':
                            self.emit('neutral_reset_result', False)
                            checking_neutral = False
                    self.emit(kind, data)
                if checking_neutral and (confirmed or session.state == 'fault'):
                    self.emit('neutral_reset_result', bool(confirmed))
                    checking_neutral = False
                if now-last_snapshot >= .08:
                    last_snapshot = now
                    self.emit('state', dict(state=session.state, reason=session.reason,
                         target=session.target, ack_axes=session.ack_axes, ack_codes=session.ack_codes,
                         output_known=session.output_known, last_line=session.last_line,
                         last_ack=session.last_ack, motion_count=session.motion_count, ack_count=session.ack_count))
                time.sleep(.005)
        except Exception as exc:
            self.emit('error', f'{type(exc).__name__}: {exc}')
        finally:
            if self.port is not None:
                try:
                    if self.port.is_open:
                        self.write(b'STOP\n')
                        response = bytearray()
                        deadline = time.monotonic() + .18
                        while time.monotonic() < deadline:
                            waiting = min(2048, self.port.in_waiting)
                            if waiting:
                                response.extend(self.port.read(waiting))
                                if b'OK STOP\r\n' in response:
                                    break
                            time.sleep(.005)
                        self.emit('close_result', '断开前MCU已确认STOP' if b'OK STOP\r\n' in response else '断开前STOP未获确认，当前输出未知')
                except Exception:
                    pass
                try: self.port.close()
                except Exception: pass
            self.emit('closed', None)
