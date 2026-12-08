from concurrent.futures import CancelledError
from pathlib import Path
import threading

import numpy as np
import yaml
from artic_nav.planner import HybridAStar
from core import Engine
from stone_task import StoneTaskMixin


cfg = yaml.safe_load(Path("config/navigation.yaml").read_text())
cfg["navigation"].update(boundary_mode="pivot_path",
                         boundary_polygon_m=[[-2, -2], [2, -2], [2, 2], [-2, 2]])
start = np.zeros(4)
goal = np.array([.4, 0., 0.])
reached = threading.Event()
release = threading.Event()
exited = threading.Event()


def cancelled():
    if planner.expanded >= 2:
        reached.set()
        return release.wait(5)
    return False


def compute():
    try:
        planner.plan(start, [1., .8, 1.])
    except CancelledError:
        exited.set()


planner = HybridAStar(cfg, cancelled=cancelled)
worker = threading.Thread(target=compute, daemon=True)
worker.start()
assert reached.wait(5), "search did not expand two nodes"
release.set()
worker.join(2)
assert exited.is_set() and not worker.is_alive(), "obsolete search remained active"
expected = HybridAStar(cfg).plan(start, goal)
actual = HybridAStar(cfg, cancelled=lambda: False).plan(start, goal)
np.testing.assert_array_equal(expected, actual)
print("PASS cancelled during expansion; fresh search returned identical path", flush=True)
