"""Asynchronous, run-local diagnostics. All durations use the Pi monotonic clock."""
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path


def _read_text(path):
    try:
        return path.read_text(encoding='ascii').strip()
    except (OSError, ValueError):
        return ''


def _integer(value, base=10):
    try:
        return int(value, base)
    except ValueError:
        return None


class _SystemHealth:
    def __init__(self, vision_pid, proc=Path('/proc'), sysfs=Path('/sys')):
        self.proc = proc
        self.sysfs = sysfs
        self.pids = {'navigation': os.getpid(), 'vision': vision_pid}
        self.ticks_per_second = os.sysconf('SC_CLK_TCK')
        self.firmware = shutil.which('vcgencmd')
        self.previous = None

    def _cpu_ticks(self):
        lines = _read_text(self.proc / 'stat').splitlines()
        if not lines or not lines[0].startswith('cpu '):
            return None
        ticks = [_integer(value) for value in lines[0].split()[1:9]]
        if len(ticks) < 5 or None in ticks:
            return None
        return sum(ticks), ticks[3] + ticks[4]

    def _process_ticks(self, pid):
        if pid is None:
            return None
        # The process name is parenthesized and can contain spaces or parentheses.
        values = _read_text(self.proc / str(pid) / 'stat').rpartition(')')[2].split()
        if len(values) < 20:
            return None
        user, system, started = map(_integer, (values[11], values[12], values[19]))
        return (user + system, started) if None not in (user, system, started) else None

    def _firmware_value(self, *args):
        if self.firmware is None:
            return None
        try:
            result = subprocess.run([self.firmware, *args], capture_output=True, text=True,
                                    check=True, timeout=.5)
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
        return result.stdout.partition('=')[2].strip() or None

    def sample(self, now):
        cpu = self._cpu_ticks()
        processes = {name: self._process_ticks(pid) for name, pid in self.pids.items()}
        cpu_pct = window = None
        process_pct = dict.fromkeys(self.pids)
        if self.previous is not None:
            last_at, last_cpu, last_processes = self.previous
            window = now - last_at
            if cpu is not None and last_cpu is not None:
                elapsed = cpu[0] - last_cpu[0]
                idle = cpu[1] - last_cpu[1]
                if elapsed > 0:
                    cpu_pct = round(100 * min(1., max(0., 1 - idle / elapsed)), 1)
            for name, ticks in processes.items():
                previous = last_processes[name]
                if (window > 0 and ticks is not None and previous is not None
                        and ticks[1] == previous[1] and ticks[0] >= previous[0]):
                    process_pct[name] = round(100 * (ticks[0] - previous[0]) / (window * self.ticks_per_second), 1)
        self.previous = now, cpu, processes
        temp = _integer(_read_text(self.sysfs / 'class/thermal/thermal_zone0/temp'))
        policy_freq = _integer(_read_text(self.sysfs / 'devices/system/cpu/cpufreq/policy0/scaling_cur_freq'))
        arm_clock = _integer(self._firmware_value('measure_clock', 'arm') or '')
        flags = self._firmware_value('get_throttled')
        mask = _integer(flags or '', 16)
        return dict(sample_window_s=window, system_cpu_pct=cpu_pct,
                    navigation_cpu_pct=process_pct['navigation'], vision_cpu_pct=process_pct['vision'],
                    navigation_pid=self.pids['navigation'], vision_pid=self.pids['vision'],
                    cpu_temp_c=None if temp is None else temp / 1000,
                    arm_clock_hz=arm_clock, cpu_policy_freq_khz=policy_freq, throttled_flags=flags,
                    cpu_throttled=None if mask is None else bool(mask & 0x4),
                    undervoltage=None if mask is None else bool(mask & 0x1))


class TimingLog:
    def __init__(self, directory, *, vision_pid=None):
        self.path = directory / 'timing.jsonl'
        self.pending = queue.Queue(maxsize=8192)
        self.stopping = threading.Event()
        self.pulse_lock = threading.Lock()
        self.previous_pulse = None
        self.drops = 0
        self.writer = threading.Thread(target=self._write, name='navigation timing log', daemon=True)
        self.writer.start()
        self.health_thread = None
        if sys.platform == 'linux':
            self.health_thread = threading.Thread(target=self._log_system_health, args=(vision_pid,),
                                                  name='navigation system health', daemon=True)
            self.health_thread.start()

    def _log_system_health(self, vision_pid):
        health = _SystemHealth(vision_pid)
        while not self.stopping.is_set():
            now = time.monotonic()
            self.record('system_health', now, **health.sample(now))
            self.stopping.wait(max(0., now + 5. - time.monotonic()))

    def record(self, event, stamp, **data):
        if self.stopping.is_set():
            return
        row = dict(timestamp_utc=time.time() - (time.monotonic() - stamp), monotonic_s=stamp, event=event, **data)
        try:
            self.pending.put_nowait(row)
        except queue.Full:
            self.drops += 1

    def heartbeat(self):
        # Serialize only the timestamp pair, independently of the navigation lock.
        with self.pulse_lock:
            now = time.monotonic()
            previous = self.previous_pulse
            self.previous_pulse = now
        self.record('heartbeat', now, gap_ms=None if previous is None else (now - previous) * 1000)

    @contextmanager
    def lock_wait(self, lock, loop, site):
        started = time.monotonic()
        try:
            with lock:
                acquired = time.monotonic()
                try:
                    yield
                finally:
                    released = time.monotonic()
        finally:
            if 'released' in locals():
                self.record('lock_wait', acquired, loop=loop, site=site,
                            wait_ms=(acquired - started) * 1000, held_ms=(released - acquired) * 1000)

    def vision(self, scene, read_at, limit, reason):
        def elapsed(start, end):
            if all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start, end)):
                return (end - start) * 1000
            return None
        capture = scene.get('capture_monotonic_s')
        ready = scene.get('result_ready_monotonic_s')
        self.record('vision_read', read_at, frame_id=scene.get('frame_id'), camera_status=scene.get('status'),
                    source=scene.get('source'), units=scene.get('world_units'), camera_error=scene.get('error'),
                    max_age_s=limit, accepted=reason is None, reason=reason,
                    capture_monotonic_s=capture, ready_monotonic_s=ready,
                    capture_to_nav_ms=elapsed(capture, read_at), capture_to_result_ms=elapsed(capture, ready),
                    result_to_nav_ms=elapsed(ready, read_at))

    def _write(self):
        try:
            with self.path.open('x', encoding='utf-8') as stream:
                while True:
                    try:
                        row = self.pending.get(timeout=0.25)
                    except queue.Empty:
                        if self.stopping.is_set():
                            break
                        continue
                    batch = [row]
                    while len(batch) < 256:
                        try:
                            batch.append(self.pending.get_nowait())
                        except queue.Empty:
                            break
                    dropped = self.drops
                    if dropped != getattr(self, '_reported', 0):
                        batch.append(dict(event='timing_overflow', timestamp_utc=time.time(), dropped_total=dropped))
                        self._reported = dropped
                    stream.writelines(json.dumps(item, ensure_ascii=False) + '\n' for item in batch)
                    stream.flush()
        except OSError as exc:
            self.stopping.set()
            print(f'Cannot save navigation timings: {exc}', file=sys.stderr, flush=True)

    def close(self):
        self.stopping.set()
        if self.health_thread is not None:
            self.health_thread.join(timeout=2)
        self.writer.join(timeout=3)
