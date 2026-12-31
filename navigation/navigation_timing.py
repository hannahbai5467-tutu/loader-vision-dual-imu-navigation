"""Asynchronous, run-local diagnostics. All durations use the Pi monotonic clock."""
import json
import math
import queue
import sys
import threading
import time
from contextlib import contextmanager
from system_health import log_lock


class TimingLog:
    def __init__(self, directory):
        self.path = directory / 'timing.jsonl'
        self.pending = queue.Queue(maxsize=8192)
        self.stopping = threading.Event()
        self.pulse_lock = threading.Lock()
        self.previous_pulse = None
        self.drops = 0
        self.writer = threading.Thread(target=self._write, name='navigation timing log', daemon=True)
        self.writer.start()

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
            with self.path.open('a', encoding='utf-8') as stream:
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
                    with log_lock(self.path):
                        stream.writelines(json.dumps(item, ensure_ascii=False) + '\n' for item in batch)
                        stream.flush()
        except OSError as exc:
            self.stopping.set()
            print(f'Cannot save navigation timings: {exc}', file=sys.stderr, flush=True)

    def close(self):
        self.stopping.set()
        self.writer.join(timeout=3)
