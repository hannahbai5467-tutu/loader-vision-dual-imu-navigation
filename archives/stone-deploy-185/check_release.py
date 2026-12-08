import math
from unittest.mock import Mock

import numpy as np
import yaml

from artic_nav.goal_region import StoneRegion
from core import Engine, ROOT
from scoop_feasibility import evaluate, load_model
from stone_task import StoneJob


cfg = yaml.safe_load((ROOT / "config/navigation.yaml").read_text())
polygon = [[-2., -2.], [2., -2.], [2., 2.], [-2., 2.]]
cfg["navigation"].update(boundary_mode="pivot_path", boundary_polygon_m=polygon)
job = StoneJob.__new__(StoneJob)
job.cfg = {"stop_stable_s": .3}
job.center = np.array([.319441131328608, -.4936817967800703])
job.region = StoneRegion(job.center, polygon, cfg["geometry"])
job.reset_work()
job.stage = "navigation"
job.trigger = None
job.started = job.check_scoop_on_arrival = True
job.stone_index = 1
state = np.array([0., 0., 0., math.radians(25.442866121726627)])
assert job.region.stopped_min == .50 and job.region.stopped_max == .60
assert load_model()["id"] == "scoop_conflict_185_coverage"
assert evaluate(state, job.center)["accepted"]
incident = [-.4348643721871828, -.6342434222362305, math.radians(145.07369811317406),
            math.radians(-25.60637970783727)]
assert not evaluate(incident, [-.73218, -.153883])["accepted"]
e = Mock(spec=Engine)
e.mode, e.cfg, e.stone_job, e.goal_region = "real", cfg, job, job.region
assert Engine.region_arrival(e, state, {})
e.begin_stone_work.assert_called_once_with(state, trigger="approach_distance_stop")
e.driver = Mock()
e.driver.state = {"state": "ready"}
e.stopped_vision_ready.side_effect = lambda s, t, stamp: Engine.stopped_vision_ready(e, s, t, stamp)
Engine.service_stopped_heading(e, state, 11., {}, 10.6)
assert "第一帧" in e.reason and not e.stone_step.called
Engine.service_stopped_heading(e, state, 11.3, {}, 11.1)
assert "下一帧" in e.reason and not e.stone_step.called
Engine.service_stopped_heading(e, state, 11.7, {}, 11.5)
e.stone_step.assert_called_once_with("low_unload", state, 11.7, {})
assert any(call.args[0] == "stage1_scoop_stop" for call in e.stone_event.call_args_list)

# At the observed frame age, limit the remaining output time from the measured radius.
job.center = np.zeros(2)
job.region = StoneRegion(job.center, polygon, cfg["geometry"])
imu = dict(position_capture_monotonic_s=10., velocity_world_m_s=[-.20, 0.])
assert not job.approach_stop([.70, 0., math.pi, 0.], imu, 10.4, .25)
deadline = job.approach_drive_deadline(10.4, steering_required=True)
assert math.isclose(deadline, 10.58)
assert job.approach_drive_deadline(10.62, steering_required=True) == deadline
assert job.approach_stop([.65, 0., math.pi, 0.], imu, 10.4, .25)
print("PASS model, first feasible stop, fresh frame, handoff, pulse deadline")
