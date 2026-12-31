"""Best-effort service-lifetime telemetry; never called by a control loop."""
from __future__ import annotations

import atexit
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time

_locks = {}
_locks_guard = threading.Lock()


def log_lock(path):
    with _locks_guard:
        return _locks.setdefault(str(Path(path).resolve()), threading.Lock())


def _text(path):
    try:
        return Path(path).read_text(encoding='ascii').strip()
    except (OSError, ValueError):
        return None


def _number(value, base=10):
    try:
        return int(value, base)
    except (ValueError, TypeError):
        return None


class HealthSampler:
    def __init__(self, proc='/proc', sysfs='/sys', command=None):
        self.proc, self.sysfs = Path(proc), Path(sysfs)
        self.firmware = command if command is not None else shutil.which('vcgencmd')
        try:
            self.ticks = os.sysconf('SC_CLK_TCK')
        except (AttributeError, OSError, ValueError):
            self.ticks = None
        self.previous = None

    def _cpu(self):
        try:
            fields = (_text(self.proc / 'stat') or '').splitlines()[0].split()
            if fields[0] != 'cpu' or len(fields) < 9:
                return None
            ticks = [int(x) for x in fields[1:9]]  # guest already included in user/nice
            return sum(ticks), ticks[3] + ticks[4]
        except (IndexError, ValueError):
            return None

    def _process(self, pid):
        if pid is None:
            return None
        try:
            # Fields 14,15,22 after the final ')' tolerate spaces in comm.
            fields = (_text(self.proc / str(pid) / 'stat') or '').rpartition(')')[2].split()
            return int(fields[11]) + int(fields[12]), int(fields[19])
        except (IndexError, ValueError):
            return None

    def _vc(self, *args):
        if not self.firmware:
            return None
        try:
            result = subprocess.run([self.firmware, *args], capture_output=True,
                                    text=True, timeout=.5, check=True)
            return result.stdout.partition('=')[2].strip() or None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    def sample(self, now, navigation_pid, vision_pid, planner_pid=None):
        pids = {'navigation': navigation_pid, 'vision': vision_pid, 'planner': planner_pid}
        cpu = self._cpu()
        processes = {name: self._process(pid) for name, pid in pids.items()}
        row = {'sample_window_s': None, 'system_cpu_pct': None,
               'navigation_cpu_pct': None, 'vision_cpu_pct': None,
               'navigation_pid': navigation_pid, 'vision_pid': vision_pid,
               'planner_pid': planner_pid, 'planner_cpu_pct': None}
        if self.previous:
            last_at, last_cpu, last_processes, last_pids = self.previous
            window = now - last_at
            row['sample_window_s'] = window
            if cpu and last_cpu and cpu[0] > last_cpu[0] and cpu[1] >= last_cpu[1]:
                row['system_cpu_pct'] = round(100 * max(0., min(1.,
                    1 - (cpu[1] - last_cpu[1]) / (cpu[0] - last_cpu[0]))), 2)
            for name, current in processes.items():
                old = last_processes[name]
                if (window > 0 and self.ticks and current and old and
                        last_pids[name] == pids[name] and current[1] == old[1] and current[0] >= old[0]):
                    row[name + '_cpu_pct'] = round(100 * (current[0] - old[0]) / (window * self.ticks), 2)
        self.previous = now, cpu, processes, pids
        temp = _number(_text(self.sysfs / 'class/thermal/thermal_zone0/temp'))
        policy = _number(_text(self.sysfs / 'devices/system/cpu/cpufreq/policy0/scaling_cur_freq'))
        flags = self._vc('get_throttled')
        mask = _number(flags, 16)
        row.update(cpu_temp_c=None if temp is None else temp / 1000,
                   arm_clock_hz=_number(self._vc('measure_clock', 'arm')),
                   cpu_policy_freq_khz=policy, throttled_flags=flags,
                   cpu_throttled=None if mask is None else bool(mask & 4),
                   undervoltage=None if mask is None else bool(mask & 1),
                   frequency_capped=None if mask is None else bool(mask & 2),
                   soft_temperature_limit=None if mask is None else bool(mask & 8),
                   throttled_since_boot=None if mask is None else bool(mask & (1 << 18)),
                   undervoltage_since_boot=None if mask is None else bool(mask & (1 << 16)),
                   fan_rpm=None, fan_pwm=None)
        for directory in (self.sysfs / 'class/hwmon').glob('hwmon*'):
            if _text(directory / 'name') == 'pwmfan':
                row.update(fan_rpm=_number(_text(directory / 'fan1_input')),
                           fan_pwm=_number(_text(directory / 'pwm1')))
                break
        return row


class SystemHealthRecorder:
    def __init__(self, run_directory, source_root, interval=5., sampler=None):
        self.run_directory = Path(run_directory)
        self.source_root = Path(source_root)
        self.path = self.run_directory / 'navigation/timing.jsonl'
        self.interval = interval
        self.vision_pid = None
        self.planner = None
        self.sampler = sampler or HealthSampler()
        self.stopping = threading.Event()
        self.sample_done = threading.Event()
        self.pending = queue.Queue(maxsize=256)
        self.dropped = 0
        self.error = None
        self.version = None
        self.writer = threading.Thread(target=self._write, daemon=True, name='system health writer')
        self.worker = threading.Thread(target=self._sample, daemon=True, name='system health sampler')
        self.writer.start()
        self.worker.start()
        atexit.register(self.close)

    def _versions(self):
        manifest = {}
        snapshot = self.run_directory / 'program_snapshot'
        files = list(self.source_root.glob('*.py'))
        # Preserve the exact planning thresholds and fitted scoop model for
        # offline replay alongside the program that produced each run.
        files.extend([self.source_root/'config/navigation.yaml', self.source_root/'scoop_model.json'])
        for name in ('vision', 'localization', 'artic_nav', 'g431', 'config'):
            directory = self.source_root / name
            # vision includes a vendored training tree; it is not run by this
            # service. The runtime's direct modules and calibration are kept.
            files.extend(directory.glob('*.py') if name == 'vision' else directory.rglob('*.py'))
            files.extend(directory.glob('*.json'))
        for path in files:
            try:
                content = path.read_bytes()
                relative = path.relative_to(self.source_root)
                manifest[str(relative)] = hashlib.sha256(content).hexdigest()
                dest = snapshot / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)
            except OSError:
                continue
        for path in (self.source_root / 'vision').glob('*'):
            if path.suffix in ('.onnx', '.hef', '.npz') and path.is_file():
                try:
                    with path.open('rb') as stream:
                        manifest[str(path.relative_to(self.source_root))] = hashlib.file_digest(stream, 'sha256').hexdigest()
                except OSError:
                    pass
        self.version = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        data = {'program_version': self.version, 'source_root': str(self.source_root), 'sha256': manifest}
        (self.run_directory / 'system_health_version.json').write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

    def _sample(self):
        next_at = time.monotonic()
        try:
            while not self.stopping.is_set():
                stamp, epoch = time.monotonic(), time.time()
                try:
                    args = () if self.planner is None else (self.planner.pid,)
                    row = self.sampler.sample(stamp, os.getpid(), self.vision_pid, *args)
                except Exception as exc:
                    row = {name: None for name in ('system_cpu_pct', 'navigation_cpu_pct',
                           'vision_cpu_pct', 'cpu_temp_c', 'arm_clock_hz', 'cpu_policy_freq_khz',
                           'throttled_flags', 'cpu_throttled', 'undervoltage', 'sample_window_s')}
                    row.update(navigation_pid=os.getpid(), vision_pid=self.vision_pid,
                               planner_pid=getattr(self.planner, 'pid', None), planner_cpu_pct=None,
                               sampling_error=f'{type(exc).__name__}: {exc}')
                row.update(event='system_health', timestamp_utc=epoch,
                           utc_iso=datetime.fromtimestamp(epoch, timezone.utc).isoformat(),
                           monotonic_s=stamp, sample_interval_s=self.interval,
                           program_version=self.version, dropped_samples=self.dropped)
                try:
                    report = self.run_directory / 'inference_backends.json'
                    row['inference_backends'] = json.loads(report.read_text(encoding='utf-8')) if report.exists() else None
                except (OSError, ValueError):
                    row['inference_backends'] = None
                try:
                    self.pending.put_nowait(row)
                except queue.Full:
                    self.dropped += 1
                next_at += self.interval
                # Slow unavailable sensors never cause a busy catch-up loop.
                if next_at < time.monotonic():
                    next_at = time.monotonic() + self.interval
                self.stopping.wait(max(0., next_at - time.monotonic()))
        finally:
            self.sample_done.set()

    def _write(self):
        try:
            self._versions()
        except Exception as exc:
            self.error = str(exc)
        row = None
        while not (self.sample_done.is_set() and self.pending.empty() and row is None):
            try:
                if row is None:
                    row = self.pending.get(timeout=.2)
                if not self.path.parent.exists():
                    if self.sample_done.is_set():
                        self.path.parent.mkdir(parents=True, exist_ok=True)
                    else:
                        self.stopping.wait(.1)
                        continue
                row['program_version'] = self.version
                with log_lock(self.path):
                    with self.path.open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                row = None
            except queue.Empty:
                continue
            except Exception as exc:
                self.error = str(exc)
                row = None
                if self.sample_done.is_set():
                    break
                self.stopping.wait(.5)

    def close(self):
        self.stopping.set()
        self.worker.join(timeout=2.)
        self.writer.join(timeout=3.)


def start_health(run_directory, source_root):
    """Even thread-creation failure must not prevent the service from starting."""
    try:
        return SystemHealthRecorder(run_directory, source_root)
    except Exception as exc:
        print(f'system_health unavailable: {type(exc).__name__}: {exc}', flush=True)
        class UnavailableRecorder:
            vision_pid = None
            def close(self):
                pass
        return UnavailableRecorder()
