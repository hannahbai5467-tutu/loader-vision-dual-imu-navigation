"""8771 manual stage integration with synthetic vision/IMUs and an in-memory MCU."""
import time
import unittest
from unittest.mock import patch

import numpy as np
from mission import MissionRuntime
from terminal_test import Session
import test_control_scheduling as fixtures


class ManualTests(unittest.TestCase):
    wait_for = fixtures.SchedulingTests.wait_for

    def setUp(self):
        fixtures.SchedulingTests.setUp(self)
        self.mission = MissionRuntime(self.engine, {})

    def tearDown(self):
        self.mission.close()
        fixtures.SchedulingTests.tearDown(self)

    def test_ring_manual_navigation_and_measured_load_gate(self):
        m,e=self.mission,self.engine
        original=self.vision.snapshot
        def scene():
            v=original()
            v['stones']=[dict(index=1,position=dict(valid=True,ground_xy_m=[.67,0.]))]
            return v
        self.vision.snapshot=scene
        m.prepare()
        self.wait_for(lambda:e.phase=='planned')
        m.select_stage(1)
        self.wait_for(lambda:m.fsm.state=='DONE')
        self.assertFalse(self.port.armed)
        m.select_stage(2)
        self.wait_for(lambda:m.fsm.state=='LOW_UNLOAD',3.)
        self.assertNotIn('STRAIGHTEN',[new for _,new in m.fsm.history])
        self.assertIsNotNone(m.job.region)
        self.assertEqual(m.job.cfg['work_signal_seconds'],3.)
        self.assertAlmostEqual(m.job.forward_elapsed,0.)

    def test_auto_inside_arc_verifies_alignment_before_work(self):
        m,e=self.mission,self.engine
        original=self.vision.snapshot
        def scene():
            v=original()
            v['stones']=[dict(index=1,position=dict(valid=True,ground_xy_m=[.67,0.]))]
            return v
        self.vision.snapshot=scene
        m.prepare()
        self.wait_for(lambda:e.phase=='planned')
        self.wait_for(lambda:e.driver.state.get('state')=='ready' and not e.driver.worker.stop_request.is_set())
        m.start()
        self.wait_for(lambda:m.fsm.state=='LOW_UNLOAD',3.)
        self.assertNotIn('STRAIGHTEN',[new for _,new in m.fsm.history])
        self.assertEqual(m.job.cfg['work_signal_seconds'],7.)
        self.assertTrue(all(not cmd.startswith(b'SET 125 ') for cmd in self.port.history))

    def test_load_cycle_timed_outputs_then_stop(self):
        m, e = self.mission, self.engine
        m.select_stage(2)
        self.wait_for(lambda: m.fsm.state == 'LOW_UNLOAD' and all(e.axes[2:]))
        job = m.job
        self.assertEqual(job.cfg['work_signal_seconds'], 3.)
        self.assertEqual(job.cfg['forward_seconds'], 1.)
        self.assertEqual(e.axes[:2], (0, 0))
        self.wait_for(lambda: self.port.target[0] != 0, 6.)
        self.assertEqual(self.port.target[2:], (0, 0))
        self.wait_for(lambda: m.fsm.state == 'HIGH_LOAD' and all(e.axes[2:]), 4.)
        self.wait_for(lambda: m.fsm.state == 'DONE' and not self.port.armed, 5.)
        self.assertEqual(job.forward_elapsed, 1.)
        self.assertEqual(job.work_signal_elapsed, 3.)
        self.assertEqual(self.port.target, (0, 0, 0, 0))
        self.assertEqual([s for _, s in m.fsm.history], ['SWITCHING','LOW_UNLOAD','FORWARD_INSERT','HIGH_LOAD','DONE'])

    def test_preempt_while_forward_then_high_unload(self):
        m, e = self.mission, self.engine
        m.select_stage(2)
        self.wait_for(lambda: self.port.target[0] != 0, 6.)
        previous, home = m.job, m.home.copy()
        m.select_stage(4)
        self.assertEqual(previous.stage, 'cancelled')
        self.wait_for(lambda: m.fsm.state == 'HIGH_UNLOAD' and all(e.axes[2:]), 3.)
        self.assertEqual(e.axes[:2], (0, 0))
        self.assertEqual(m.job.cfg['work_signal_seconds'], 7.)
        np.testing.assert_array_equal(m.home, home)
        self.wait_for(lambda: m.fsm.state == 'DONE' and not self.port.armed, 9.)
        self.assertEqual(self.port.target, (0, 0, 0, 0))

    def test_goals_remain_distinct_across_interruptions(self):
        m, e = self.mission, self.engine
        target = np.array([.28, .02, .08]); e.goal=target.copy(); e.phase='planned'
        def plan(goal):
            e.goal = goal.copy()
            e.phase = 'planning'
        with patch.object(e, 'set_goal', side_effect=plan) as planner:
            m.select_stage(1)
            self.wait_for(lambda: planner.call_count == 1)
            np.testing.assert_array_equal(e.goal, target)
            home=m.home.copy()
            m.select_stage(3)
            self.wait_for(lambda: m.fsm.state == "DONE")
            self.assertEqual(planner.call_count, 1)
            np.testing.assert_array_equal(m.home, home)
            self.wait_for(lambda: m.fsm.state == 'DONE')
            m.select_stage(1)
            self.wait_for(lambda: planner.call_count == 2)
            np.testing.assert_array_equal(e.goal, target)

    def test_both_navigation_legs_stop_without_starting_work(self):
        e, m = self.engine, self.mission
        original = self.vision.snapshot
        x = [0.]
        def scene():
            vision = original()
            vision['loaders'][0]['position']['ground_xy_m'][0] += x[0]
            return vision
        self.vision.snapshot = scene
        pose = e.current()
        e.goal = pose[:3].copy(); e.goal[0] += .15; e.phase = 'planned'
        def path(start, goal, job):
            return np.array([[*start, 1., 0.], [*goal, 0., 1., 0.]])
        with patch.object(e, 'plan_path', side_effect=path):
            for stage, offset in [(1, .15), (3, 0.)]:
                m.select_stage(stage)
                if stage == 1:
                    self.wait_for(lambda: e.phase == 'running', 4.)
                x[0] = offset
                self.wait_for(lambda: m.fsm.state == 'DONE' and not self.port.armed, 3.)
                self.assertIsNone(e.stone_job)
                self.assertEqual(self.port.target, (0, 0, 0, 0))

    def test_missing_goals_and_stop_before_ack(self):
        m, e = self.mission, self.engine
        with self.assertRaisesRegex(ValueError, '目标点'): m.select_stage(1)
        with self.assertRaisesRegex(ValueError, '出发位置'): m.select_stage(3)
        with e.lock:
            m.select_stage(2)
            m.select_stage(4)
            m.cancel('stop'); e.stop('stop')
        time.sleep(.3)
        self.assertEqual(m.fsm.state, 'CANCELLED')
        self.assertFalse(self.port.armed)
        self.assertIsNone(m.job)

    def test_heartbeat_loss_cancels(self):
        m = self.mission
        m.select_stage(4)
        self.wait_for(lambda: self.port.armed)
        self.pulse_stop.set()
        self.wait_for(lambda: m.fsm.state == 'CANCELLED' and not self.port.armed)
        self.assertEqual(self.port.target, (0, 0, 0, 0))

    def test_stage_two_reissues_stop_without_two_second_cancel(self):
        e, m = self.engine, self.mission
        with e.lock:
            m.select_stage(2)
            old = time.monotonic() - 3.
            m.pending_stop = (old, e.epoch)
            m.last_stop_request = old
            e.driver.events.clear()
            with patch.object(e.driver.worker.stop_request, 'is_set', return_value=False), patch.object(e.driver, 'zero') as zero:
                m.tick()
                zero.assert_called_once_with(disarm=True)
            self.assertEqual(m.fsm.state, 'SWITCHING')
            self.assertIsNone(e.stone_job)

    def test_handoff_waits_for_post_stop_frame_and_anchors_on_output(self):
        e, m = self.engine, self.mission
        original = self.vision.snapshot
        stale = time.monotonic()
        fresh = [False]
        x = [0.]
        def scene():
            v = original()
            v['capture_monotonic_s'] = time.monotonic() if fresh[0] else stale
            v['loaders'][0]['position']['ground_xy_m'][0] += x[0]
            return v
        self.vision.snapshot = scene
        m.select_stage(2)
        self.wait_for(lambda: m.neutral_since is not None)
        time.sleep(.55)
        self.assertEqual(m.fsm.state, 'SWITCHING')
        self.assertFalse(self.port.armed)
        x[0] = .06
        fresh[0] = True
        self.wait_for(lambda: all(self.port.target[2:]))
        self.assertEqual(e.stone_job.work_step, 'low_unload')
        x[0] += .04
        self.wait_for(lambda: e.stone_job.work_signal_elapsed > .3)
        self.assertEqual(m.fsm.state, 'LOW_UNLOAD')
        self.assertTrue(all(self.port.target[2:]))

    def test_old_ack_cannot_start(self):
        e, m = self.engine, self.mission
        with e.lock:
            m.select_stage(4)
            old=m.pending_stop[0]-1.
            e.driver.events.clear(); e.driver.events.append(dict(kind='rx', value='OK STOP', time=old))
            m.tick()
            self.assertEqual(m.fsm.state, 'SWITCHING')
            m.pending_stop=(old-2.,e.epoch)
            m.tick()
            self.assertEqual(m.fsm.state, 'CANCELLED')


class ClientTests(unittest.TestCase):
    def test_switch_reuses_heartbeat(self):
        from unittest.mock import Mock
        client = Mock(); session = Session(client)
        try:
            session.select_stage(1); first=session.thread
            session.select_stage(2)
            self.assertIs(first, session.thread)
        finally:
            session.stop()
        self.assertEqual(client.request.call_args.args, ('stop',{}))
