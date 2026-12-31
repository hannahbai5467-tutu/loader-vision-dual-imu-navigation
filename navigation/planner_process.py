"""One geometry-only Hybrid A* process per service. The parent owns all motion."""
from __future__ import annotations

from concurrent.futures import CancelledError
from copy import copy
import multiprocessing as mp
import os
import threading
import time

import numpy as np

from artic_nav.goal_region import StoneRegion
from artic_nav.planner import HybridAStar, PlanningError


class PlannerUnavailable(RuntimeError):
    """A transport failure is not a search that found no feasible path."""


def _endpoint(callback):
    """Only pass the geometric goal checks. Never pickle the engine or a closure."""
    if callback is None:
        return None
    from stone_task import StoneJob
    owner = getattr(callback, '__self__', None)
    name = getattr(callback, '__name__', None)
    if isinstance(owner, StoneRegion) and name == 'accepts':
        return owner.accepts
    if isinstance(owner, StoneJob) and name in ('arrived', 'faces_stone_center', 'scoop_correction_endpoint'):
        target = copy(owner)
        # Keep only the attributes used by StoneJob's geometric predicates.
        target.__dict__ = {k: v for k, v in vars(owner).items() if k in (
            'region', 'tip_offset', 'center', 'target', 'tip', 'heading', 'cfg', 'stage',
            'trigger', 'rejected_scoop_pose', 'scoop_pose_rejected', 'check_scoop_on_arrival')}
        return getattr(target, name)
    raise ValueError('无法隔离的规划终点条件')


def _serve(pipe, abort):
    """Runs after spawn, without inherited controller, radio or camera handles."""
    try:
        if hasattr(os, 'nice'):
            try:
                os.nice(3)
            except OSError:
                pass
        pipe.send(('ready', os.getpid()))
        while True:
            request = pipe.recv()
            if request is None:
                return
            number, cfg, args, options = request
            start = time.monotonic()
            planner = HybridAStar(cfg, cancelled=lambda: bool(abort.value))
            try:
                result = planner.plan(*args, **options)
                kind = 'path'
            except CancelledError:
                kind, result = 'cancelled', None
            except PlanningError as exc:
                kind, result = 'no_path', str(exc)
            except Exception as exc:
                kind, result = 'failed', f'{type(exc).__name__}: {exc}'
            pipe.send((number, kind, result, planner.expanded, time.monotonic() - start,
                       planner.approach))
    except (EOFError, BrokenPipeError, OSError):
        pass
    finally:
        pipe.close()


class ProcessSearch:
    """Matches the HybridAStar.plan API used for normal and corrective routes."""
    def __init__(self, worker, cfg, cancelled):
        self.worker, self.cancelled = worker, cancelled
        self.cfg = {key: cfg[key] for key in ('geometry', 'navigation')}

    def plan(self, start, goal, margin=None, accept_endpoint=None, region=None, **options):
        # Keep a private copy: the control loop may replace its live pose array
        # while the planner process is running, and the returned path is checked
        # against the exact start that was sent.
        args = (np.array(start, float, copy=True), np.array(goal, float, copy=True),
                margin, _endpoint(accept_endpoint), region)
        return self.worker.search(self.cfg, args, options, self.cancelled)


class PlannerProcess:
    """Serialize RPCs on planning threads only. Never wait on this pipe in the control loop."""
    def __init__(self, timing=None):
        self.timing = timing
        self._context = mp.get_context('spawn')
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._number = 0
        self._proc = self._pipe = None
        self.pid = None
        self._start()

    def _start(self):
        parent, child = self._context.Pipe()
        self._abort = self._context.RawValue('b', 0)
        proc = self._context.Process(target=_serve, args=(child, self._abort),
                                     name='loader-hybrid-astar', daemon=True)
        try:
            proc.start()
            self._pipe, self._proc = parent, proc
            child.close()
            if not parent.poll(20.) or parent.recv() != ('ready', proc.pid):
                raise PlannerUnavailable('独立规划进程启动超时')
            self.pid = proc.pid
        except BaseException:
            child.close()
            parent.close()
            self._retire()
            raise

    def _retire(self):
        proc, pipe = self._proc, self._pipe
        self._proc = self._pipe = self.pid = None
        if pipe is not None:
            pipe.close()
        if proc is not None:
            proc.join(timeout=.3)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.)
            if not proc.is_alive():
                proc.close()

    def search(self, cfg, args, options, cancelled):
        def obsolete():
            return self._closed.is_set() or (cancelled is not None and cancelled())

        with self._lock:
            if obsolete():
                raise CancelledError()
            if self._proc is None or not self._proc.is_alive():
                self._retire()
                self._start()
            if obsolete():
                raise CancelledError()
            self._number += 1
            number = self._number
            self._abort.value = 0
            start = time.monotonic()
            timeout = float(cfg['navigation']['rpc_timeout_seconds'])
            if self.timing:
                self.timing.record('planner_search_started', start, planner_pid=self.pid, request=number)
            try:
                self._pipe.send((number, cfg, args, options))
                cancelled_at = None
                while not self._pipe.poll(.02):
                    now = time.monotonic()
                    if obsolete():
                        self._abort.value = 1
                        cancelled_at = cancelled_at or now
                        if now - cancelled_at > .5:
                            self._retire()
                            raise CancelledError()
                    if not self._proc.is_alive() or now - start > timeout:
                        raise PlannerUnavailable('独立规划进程退出或超时')
                reply, kind, result, expanded, elapsed, approach = self._pipe.recv()
                if reply != number or kind not in ('path', 'cancelled', 'no_path', 'failed'):
                    raise PlannerUnavailable('规划进程返回了非本轮结果')
            except (EOFError, OSError, PlannerUnavailable) as exc:
                self._retire()
                if obsolete():
                    raise CancelledError() from exc
                raise PlannerUnavailable('独立规划进程通信异常，保持停车') from exc
            if self.timing:
                self.timing.record('planner_search_finished', time.monotonic(), planner_pid=self.pid,
                                   request=number, status=kind, expanded=expanded, approach=approach,
                                   search_ms=1000*elapsed, total_ms=1000*(time.monotonic()-start))
            if obsolete() or cancelled_at is not None or kind == 'cancelled':
                raise CancelledError()
            if kind == 'no_path':
                raise PlanningError(result)
            if kind == 'failed':
                raise PlannerUnavailable(result)
            if not isinstance(result, np.ndarray) or result.ndim != 2 or result.shape[1] != 6:
                raise PlannerUnavailable(f'独立规划进程返回的路径格式无效：{type(result).__name__} {getattr(result, "shape", None)}')
            if len(result) < 2:
                raise PlannerUnavailable(f'独立规划进程返回的路径点数不足：{len(result)}')
            if not np.isfinite(result).all():
                raise PlannerUnavailable('独立规划进程返回的路径包含 NaN/Inf')
            if not np.allclose(result[0, :4], args[0], rtol=0., atol=1e-8):
                raise PlannerUnavailable('独立规划进程返回的路径起点与请求起点不一致')
            return result

    def close(self):
        self._closed.set()
        with self._lock:
            if self._pipe is not None:
                try:
                    self._pipe.send(None)
                except (BrokenPipeError, OSError):
                    pass
            self._retire()
