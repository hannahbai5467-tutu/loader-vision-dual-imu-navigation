"""Boundary/deviation recovery with synthetic sensors and an in-memory MCU."""
import json
import time
import threading
import unittest
from unittest.mock import Mock, patch
import numpy as np
import test_control_scheduling as fixtures
from core import path_distance


class RouteRecoveryTests(unittest.TestCase):
    setUp=fixtures.SchedulingTests.setUp
    tearDown=fixtures.SchedulingTests.tearDown
    wait_for=fixtures.SchedulingTests.wait_for
    start_slow=fixtures.SchedulingTests.start_slow

    def move(self,x,y):
        if not hasattr(self,'original_snapshot'):self.original_snapshot=self.vision.snapshot
        def snapshot():
            value=self.original_snapshot();value['loaders'][0]['position']['ground_xy_m']=[x+.015,y]
            return value
        self.vision.snapshot=snapshot

    def prepare(self):
        self.engine.settings=dict(self.engine.settings,replan_retry_interval_s=.15,replan_stop_stable_s=.1)
        self.start_slow();self.goal=self.engine.goal.copy()

    @staticmethod
    def planned(start,goal,*args):
        return np.array([[*start,.1,0.],[*goal,0.,.1,0.]])

    def test_segment_distance_avoids_false_alarm_between_sparse_points(self):
        path=np.array([[0,0],[1,0],[1,1]])
        self.assertAlmostEqual(path_distance(np.array([.5,.02]),path),.02)
        self.assertAlmostEqual(path_distance(np.array([.5,.02]),path,2),.5)

    def test_normal_driving_deviation_stops_replans_and_resumes_same_goal(self):
        with patch('core.HybridAStar.plan',side_effect=self.planned) as planner:
            self.prepare();self.move(0,.15)
            self.wait_for(lambda:self.engine.route_pending)
            self.wait_for(lambda:not self.port.armed)
            self.assertEqual(self.port.target,(0,0,0,0))
            self.assertGreaterEqual(self.engine.last_route_issue['path_error_m'],.08)
            self.controller.release.set()
            self.wait_for(lambda:self.engine.phase=='running',5)
            np.testing.assert_array_equal(self.engine.goal,self.goal)
            np.testing.assert_allclose(planner.call_args.args[0][:2],[0,.15])
            self.assertEqual(self.engine.route_replans,1)
            events=[json.loads(l)['event'] for l in self.engine.output.joinpath('navigation.jsonl').read_text().splitlines() if '"event"' in l]
            self.assertIn('route_replan_requested',events)
            self.assertIn('route_resume_replanned_path',events)

    def test_boundary_keeps_task_waiting_and_retries_without_unsafe_motion(self):
        with patch('core.HybridAStar.plan',side_effect=self.planned):
            self.prepare();self.move(-.98,0)
            self.wait_for(lambda:self.engine.route_pending)
            self.controller.release.set()
            self.wait_for(lambda:self.engine.route_replans>=2,4)
            self.assertIn(self.engine.phase,('waiting_replan','replanning_route'))
            self.assertFalse(self.port.armed);self.assertEqual(self.port.target,(0,0,0,0))
            self.assertIn('边界',self.engine.route_trigger)
            np.testing.assert_array_equal(self.engine.goal,self.goal)
            self.move(0,.15)
            self.wait_for(lambda:self.engine.phase=='running',5)

    def test_fusion_deviation_waits_for_stopped_camera_then_resumes_original_path(self):
        fusion = Mock(watch_route_stop=False)
        fusion.stopped_route_fix.return_value = None
        self.engine.route_fusion = fusion
        with patch('core.HybridAStar.plan', side_effect=self.planned) as planner:
            self.prepare()
            original_path = self.engine.path
            self.move(0, .15)
            self.wait_for(lambda: self.engine.route_pending)
            self.controller.release.set()
            self.wait_for(lambda: fusion.stopped_route_fix.called)
            self.assertFalse(self.port.armed)
            planner.assert_not_called()
            with self.engine.lock:
                self.move(0, .01)
                fusion.stopped_route_fix.return_value = dict(
                    frame_id=82, capture_monotonic_s=time.monotonic(),
                    pivot_xy_m=[0., .01], current_pivot_after_m=[0., .01])
            self.wait_for(lambda: self.engine.phase=='running', 5)
            self.assertFalse(fusion.watch_route_stop)
            planner.assert_not_called()
            self.assertIs(self.engine.path, original_path)
            self.assertEqual(self.engine.route_replans, 0)
            np.testing.assert_allclose(self.engine.goal, self.goal)
            events = [json.loads(line) for line in (self.engine.output/'navigation.jsonl').read_text().splitlines()]
            self.assertTrue(any(e.get('event') == 'route_deviation_pause' for e in events))
            start = next(e for e in events if e.get('event') == 'route_resume_original_path')
            self.assertEqual(start['vision_frame_id'], 82)
            self.assertAlmostEqual(start['confirmed_path_error_m'], .01)

    def test_planning_failure_retains_goal_and_retries(self):
        calls=[]
        def plan(start,goal,*args):
            calls.append(1)
            if len(calls)<2:raise ValueError('no feasible path')
            return self.planned(start,goal)
        with patch('core.HybridAStar.plan',side_effect=plan):
            self.prepare();self.move(0,.15);self.controller.release.set()
            self.wait_for(lambda:self.engine.route_replans>=2,4)
            self.wait_for(lambda:self.engine.phase=='running',4)
            np.testing.assert_array_equal(self.engine.goal,self.goal)

    def test_fusion_losing_camera_while_planning_keeps_outputs_neutral(self):
        entered, release = threading.Event(), threading.Event()
        def plan(start, goal, *args):
            entered.set()
            release.wait(3)
            return self.planned(start, goal)
        fusion = Mock(watch_route_stop=False)
        fix = dict(frame_id=91, capture_monotonic_s=time.monotonic(),
                   pivot_xy_m=[0., .15], current_pivot_after_m=[0., .15])
        fusion.stopped_route_fix.return_value = fix
        self.engine.route_fusion = fusion
        with patch('core.HybridAStar.plan', side_effect=plan):
            try:
                self.prepare()
                self.move(0, .15)
                self.controller.release.set()
                self.assertTrue(entered.wait(3))
                fusion.stopped_route_fix.return_value = None
                release.set()
                self.wait_for(lambda: self.engine.phase == 'waiting_replan')
                self.assertFalse(self.port.armed)
                self.assertEqual(self.port.target, (0, 0, 0, 0))
                fusion.stopped_route_fix.return_value = fix
                self.wait_for(lambda: self.engine.phase == 'running', 5)
            finally:
                release.set()

    def test_manual_stop_cancels_inflight_route_plan(self):
        entered=threading.Event();release=threading.Event()
        def blocked(start,goal,*args):
            entered.set();release.wait(4);return self.planned(start,goal)
        with patch('core.HybridAStar.plan',side_effect=blocked):
            try:
                self.prepare();self.move(0,.15);self.controller.release.set()
                self.assertTrue(entered.wait(3))
                self.engine.stop('manual stop');release.set();time.sleep(.5)
                self.assertEqual(self.engine.phase,'stopped');self.assertFalse(self.port.armed)
                self.assertFalse(self.engine.route_pending)
            finally:release.set()

    def test_page_loss_cancels_waiting_route_task(self):
        with patch('core.HybridAStar.plan',side_effect=ValueError('no path')):
            self.prepare();self.move(0,.15)
            self.wait_for(lambda:self.engine.route_pending);self.controller.release.set()
            self.pulse_stop.set();self.wait_for(lambda:self.engine.phase=='fault',2)
            self.assertFalse(self.engine.route_pending);self.assertFalse(self.port.armed)

    def test_sensor_loss_preserves_route_replan_intent(self):
        with patch('core.HybridAStar.plan',side_effect=self.planned):
            self.prepare();self.move(0,.15)
            self.wait_for(lambda:self.engine.route_pending);self.vision.valid=False;self.controller.release.set()
            time.sleep(.5)
            self.assertTrue(self.engine.route_pending);self.assertFalse(self.port.armed)
            self.vision.valid=True;self.wait_for(lambda:self.engine.phase=='running',5)
            self.assertGreaterEqual(self.engine.route_replans,1)

    def test_controller_disconnect_cancels_route_task(self):
        self.prepare();self.move(0,.15)
        self.wait_for(lambda:self.engine.route_pending);self.engine.driver.close()
        self.wait_for(lambda:self.engine.phase=='fault',2)
        self.controller.release.set()
        self.assertFalse(self.engine.route_pending);self.assertFalse(self.port.armed)
