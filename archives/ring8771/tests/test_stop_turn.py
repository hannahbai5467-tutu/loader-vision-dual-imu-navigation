"""Stop, confirm stationary vision, adjust joint, then resume travel."""
import time
import unittest
import numpy as np
from artic_nav.controller import MPC
import test_moving_turn as moving_fixture
import test_control_scheduling as fixtures


class StopTurnTests(unittest.TestCase):
    def controller(self,direction=1):
        c=moving_fixture.MovingTurnTests().controller(direction)
        c.n.update(stop_before_turn=True,stop_turn_settle_s=.3,stop_turn_max_speed_m_s=.01,stop_turn_timeout_s=15.)
        return c

    def call(self,c,t,alpha=0.,speed=0.,direction=1):
        c.steering.observe([{'kind':'imu','time':t,'front':{'gyro':[0,0,0]},'rear':{'gyro':[0,0,0]}}],[0,0])
        return c.control(np.array([0.,0.,0.,alpha]),np.array([direction*.8,0.,0.]),speed,.015,t)

    def test_stop_then_turn_then_forward_and_reverse(self):
        for direction in (1,-1):
            with self.subTest(direction=direction):
                c=self.controller(direction)
                np.testing.assert_array_equal(self.call(c,10.,speed=.1,direction=direction),[0,0])
                np.testing.assert_array_equal(self.call(c,10.1,direction=direction),[0,0])
                np.testing.assert_array_equal(self.call(c,10.45,direction=direction),[0,0])
                np.testing.assert_array_equal(self.call(c,10.46,direction=direction),[0,0])
                u=self.call(c,10.47,direction=direction)
                self.assertEqual(u[0],0.);self.assertGreater(u[1],0.)
                self.assertEqual(c.last_result['stop_turn_state'],'turning')
                np.testing.assert_array_equal(self.call(c,10.5,alpha=.2,direction=direction),[0,0])
                np.testing.assert_array_equal(self.call(c,10.9,alpha=.2,direction=direction),[0,0])
                np.testing.assert_array_equal(self.call(c,11.,alpha=.2,direction=direction),[0,0])
                self.assertEqual(c.last_result['stop_turn_state'],'turn_complete')
                u=self.call(c,11.1,alpha=.2,direction=direction)
                self.assertGreater(direction*u[0],0.);self.assertEqual(u[1],0.)
                self.assertFalse(c.last_result['moving_tracking'])

    def test_motion_resets_stationary_confirmation(self):
        c=self.controller();self.call(c,10.);self.call(c,10.2,speed=.03)
        self.call(c,10.3);self.call(c,10.5)
        self.assertEqual(c.stop_turn_phase,'waiting_stop')
        self.call(c,10.7);self.assertEqual(c.stop_turn_phase,'turning')

    def test_turn_target_is_frozen_until_reached(self):
        c=self.controller();self.call(c,10.);self.call(c,10.4)
        c.path[:,3]=-.2
        self.call(c,10.5);u=self.call(c,10.6)
        self.assertEqual(c.stop_turn_target,.2);self.assertGreater(u[1],0.);self.assertEqual(u[0],0.)

    def test_timeout_and_set_path_reset(self):
        c=self.controller();self.call(c,10.)
        with self.assertRaisesRegex(ValueError,'转向超时'):self.call(c,26.)
        c.set_path(c.path.copy());self.assertIsNone(c.stop_turn_target);self.assertEqual(c.stop_turn_phase,'driving')

    def test_no_need_to_turn_does_not_pause_travel(self):
        c=self.controller();c.path[:,3]=0.
        u=self.call(c,10.)
        self.assertGreater(u[0],0.);self.assertEqual(u[1],0.)

    def test_stationary_turn_near_boundary_is_rejected(self):
        c=self.controller();c.path[:,0]=.999;c.path[:,3]=-.3
        state=np.array([.999,0.,0.,0.]);goal=np.array([.8,0.,0.])
        for t in (10.,10.4):c.control(state,goal,0.,.015,t)
        u=c.control(state,goal,0.,.015,10.5)
        self.assertFalse(c.last_result['safe']);np.testing.assert_array_equal(u,[0,0])


class StopTurnEngineTests(unittest.TestCase):
    setUp=fixtures.SchedulingTests.setUp
    tearDown=fixtures.SchedulingTests.tearDown
    wait_for=fixtures.SchedulingTests.wait_for

    def test_serial_turn_has_neutral_drive_and_manual_stop_cancels(self):
        c=MPC(self.engine.cfg)
        path=np.array([[x,0.,0.,.35,.12,0.] for x in np.linspace(0.,.6,31)])
        c.set_path(path)
        with self.engine.lock:
            self.engine.controller=c;self.engine.path=path;self.engine.goal=np.array([.6,0.,0.]);self.engine.phase='planned'
        self.engine.start();self.wait_for(lambda:self.port.target[1]!=0,4)
        self.assertEqual(self.port.target[0],0);self.assertEqual(self.engine.axes[0],0)
        self.engine.stop('manual');self.wait_for(lambda:not self.port.armed)
        time.sleep(.3);self.assertEqual(self.port.target,(0,0,0,0));self.assertEqual(self.engine.phase,'stopped')
