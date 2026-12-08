import json
import math
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import yaml

sys.path.insert(0, str(Path.cwd()/'g431'))
import transport
from core import Engine
from artic_nav.goal_region import StoneRegion
from stone_task import StoneJob, SCOOP_STOP_TARGET_M

assert Path(transport.__file__).resolve() == Path.cwd()/'g431/transport.py'
live = Path.home()/'projects/loader-vision-xy-single-frame'
records = [json.loads(line) for line in
           (live/'runs/20261203T101923_211157Z/navigation/navigation.jsonl').open()]
cfg = yaml.safe_load(Path('config/navigation.yaml').read_text())
settings = json.loads(Path('config/live.json').read_text())
poly = settings['field_polygon_m']
cfg['navigation'].update(boundary_mode=settings['boundary_mode'], boundary_polygon_m=poly)
speed = cfg['navigation']['nominal_drive_speed']
count = 0
for r in records:
    if r.get('event') == 'stone_sequence_started':
        job = StoneJob.__new__(StoneJob)
        job.reset_work()
        job.center = np.array(r['stone_center_m'])
        job.region = StoneRegion(job.center, poly, cfg['geometry'])
        job.check_scoop_on_arrival = job.started = True
        s = np.array(r['vehicle_state'])
        direction = s[:2]-job.center
        direction /= np.linalg.norm(direction)
        now = r['stop_request_monotonic_s']
        imu = dict(position_capture_monotonic_s=r['approach_capture_monotonic_s'],
                   velocity_world_m_s=-direction)  # stress the bound at 1 m/s
        assert not job.approach_stop(s, imu, now, speed)
    elif r.get('event') == 'stone_stopped_radius':
        now = r['monotonic_s']
        s[:2] = r['pivot_world_m']
        e = Mock(spec=Engine)
        e.cfg, e.stone_job, e.goal_region = cfg, job, job.region
        e.goal = job.region.target(s)
        e.path = np.array([[*s,0.,0.],[*s,speed,0.]])
        e.controller = Mock(index=0, forward_only=True, stop_turn_threshold_rad=.2)
        e.path_deviation_requires_replan.return_value = False
        assert Engine.resume_stone_approach(e, s, now)
        imu['position_capture_monotonic_s'] = r['position_capture_monotonic_s']
        assert not job.approach_stop(s, imu, now, speed)
        begin = now + 1.2  # waiting for arm must not consume forward time
        deadline = job.approach_drive_deadline(begin, steering_required=True)
        duration = (r['distance_m'] - SCOOP_STOP_TARGET_M) / speed
        assert abs(deadline-begin-duration) < 1e-7
        assert not job.approach_stop(s, imu, begin+.05, speed)
        assert deadline == job.approach_drive_deadline(begin+.05, steering_required=True)
        s[:2] = job.center + direction * .57
        imu['position_capture_monotonic_s'] = begin+.06
        assert job.approach_stop(s, imu, begin+.09, speed)
        print('REPLAY cm / budget s', round(r['distance_m']*100,2), round(duration,3))
        count += 1
assert count == 5

for elapsed, expected in ((.36,True),(.499,True),(.500,False),(.501,False)):
    worker = transport.SerialWorker('replay', demo=True)
    worker.ui_heartbeat = 8.-elapsed
    calls = []
    def capture(now, fresh):
        calls.append(fresh)
        raise OSError('end of demo sample')
    with patch.object(transport.time, 'monotonic', return_value=8.), patch.object(
            transport.Session, 'tick', side_effect=capture):
        worker.run()
    assert calls == [expected], (elapsed, calls)
print('PASS five stops, command timing, fresh position cutoff, 500 ms serial deadline')
