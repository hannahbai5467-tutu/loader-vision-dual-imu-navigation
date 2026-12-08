"""Navigation keeps travel and steering concurrent; work/safety still stop."""
import copy
import unittest
import numpy as np
import yaml
from core import ROOT,axes_from_command
from artic_nav.controller import MPC
import test_control_scheduling as fixtures


class MovingTurnTests(unittest.TestCase):
    def controller(self,direction=1):
        cfg=yaml.safe_load((ROOT/'config/navigation.yaml').read_text())
        cfg['navigation']['keep_moving_while_tracking']=True
        cfg['navigation']['boundary_mode']='pivot_path'
        cfg['navigation']['boundary_polygon_m']=[[-1,-1],[1,-1],[1,1],[-1,1]]
        c=MPC(cfg)
        path=np.array([[direction*x,0.,0.,.2,direction*.12,0.] for x in np.linspace(0.,.8,41)])
        c.set_path(path)
        c.steering.observe([{'kind':'imu','time':10.,'front':{'gyro':[0,0,0]},'rear':{'gyro':[0,0,0]}}],[0,0])
        return c

    def test_forward_and_reverse_continue_while_steering(self):
        for direction in (1,-1):
            with self.subTest(direction=direction):
                c=self.controller(direction)
                u=c.control(np.zeros(4),np.array([direction*.8,0.,0.]),direction*.4,.015,10.)
                self.assertTrue(c.last_result['moving_tracking'])
                self.assertAlmostEqual(u[0],direction)
                self.assertGreater(u[1],0.)
                axes=axes_from_command(u,fixtures.SETTINGS)
                self.assertGreater(direction*axes[0],0);self.assertNotEqual(axes[1],0)

    def test_terminal_remains_free_to_stop(self):
        c=self.controller();c.index=len(c.path)-2
        c.path[:,3]=0.
        u=c.control(np.array([.8,0.,0.,0.]),np.array([.8,0.,0.]),0.,.015,10.)
        self.assertTrue(c.last_result['terminal']);self.assertFalse(c.last_result['moving_tracking'])
        self.assertAlmostEqual(u[0],0.,delta=.001)

    def test_task_one_deadband_uses_measured_angle_each_cycle(self):
        c = self.controller()
        c.tracking_deadband_rad = np.deg2rad(10.)
        for target, measured in [(4., 0.), (8., 0.), (-8., -3.), (0., 10.), (0., -10.)]:
            with self.subTest(target=target, measured=measured):
                c.path[:,3] = np.deg2rad(target)
                state = np.array([0., 0., 0., np.deg2rad(measured)])
                drive, steer = c.control(state, [.8,0,0], .1, .015, 10.)
                self.assertGreater(drive, 0.)
                self.assertEqual(steer, 0.)
                self.assertEqual(c.warm[0,1], 0.)

    def test_task_one_stops_before_turning_beyond_ten(self):
        for target, measured in [(10.01, 0.), (-10.01, 0.), (8., -8.)]:
            c = self.controller()
            c.tracking_deadband_rad = np.deg2rad(10.)
            c.n.update(stop_turn_confirm_stop=False, stop_turn_trigger_deg=15., stop_turn_settle_s=.3)
            c.path[:,3] = np.deg2rad(target)
            state = np.array([0., 0., 0., np.deg2rad(measured)])
            for now,speed in [(10., .1), (10.5, .1), (10.6, 0.), (10.95, 0.)]:
                np.testing.assert_array_equal(c.control(state,[.8,0,0],speed,.015,now), [0.,0.])
                self.assertAlmostEqual(c.stop_turn_target, np.deg2rad(target))
            self.assertEqual(c.stop_turn_phase, 'turning')

    def test_direction_change_keeps_stopping_phase(self):
        c=self.controller()
        c.set_path(np.array([[0,0,0,0,.12,0],[.03,0,0,0,.12,0],
                            [.02,0,0,0,-.12,0],[-.03,0,0,0,-.12,0],[-.06,0,0,0,-.12,0]]))
        c.control(np.array([.03,0.,0.,0.]),np.array([-.06,0.,0.]),.1,.015,10.)
        self.assertTrue(c.last_result['terminal']);self.assertFalse(c.last_result['moving_tracking'])

    def test_outbound_prediction_still_returns_neutral(self):
        c=self.controller();c.path[:,0]+=.99
        u=c.control(np.array([.99,0.,0.,0.]),np.array([1.79,0.,0.]),0.,.015,10.)
        self.assertFalse(c.last_result['safe']);np.testing.assert_array_equal(u,[0.,0.])


class MovingTurnEngineTests(unittest.TestCase):
    setUp=fixtures.SchedulingTests.setUp
    tearDown=fixtures.SchedulingTests.tearDown
    wait_for=fixtures.SchedulingTests.wait_for

    def test_live_setting_reaches_controller_configuration(self):
        self.assertTrue(self.engine.cfg['navigation']['keep_moving_while_tracking'])
        self.assertTrue(self.engine.cfg['navigation']['stop_before_turn'])
        self.assertTrue(self.engine.cfg['navigation']['allow_moving_turn'])
        self.assertEqual(self.engine.cfg['navigation']['stop_turn_trigger_deg'],15.)
