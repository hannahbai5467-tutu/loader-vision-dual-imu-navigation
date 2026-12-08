"""User-selected fixed pulse: no physical port is opened."""
import copy
import math
import unittest
import numpy as np
from core import axes_from_command
from protocol import target_voltage
from artic_nav.stopped_steering import StoppedSteeringPulse
from artic_nav.controller import MPC
from test_voltage_angle import SETTINGS
import test_control_scheduling as fixtures
import test_hybrid_turn as hybrid


class FixedPulseTests(unittest.TestCase):
    def gate(self):return StoppedSteeringPulse({'stop_turn_pulse':copy.deepcopy(SETTINGS['stop_turn_pulse'])})

    def update(self,p,t,error,stamp=10.):
        return p.update(t,0.,math.radians(error),stamp,stamp-.63,0.,math.radians(2.))

    def test_all_errors_use_150ms_without_stability_wait(self):
        for error in (-20.,-7.,-3.,3.,7.,20.):
            p=self.gate();p.reset(10.)
            self.assertEqual(self.update(p,10.,error),math.copysign(1.,error))
            self.assertAlmostEqual(p.deadline,10.15)
            self.assertNotEqual(p.cutoff(10.149),0.)
            self.assertEqual(p.cutoff(10.15),0.)

    def test_same_still_valid_sample_can_restart_after_neutral_interval(self):
        p=self.gate();p.reset(10.);self.update(p,10.,20.)
        self.assertEqual(p.cutoff(10.15),0.)
        self.assertEqual(self.update(p,10.16,20.),0.)
        self.assertEqual(self.update(p,10.201,20.),1.)
        self.assertAlmostEqual(p.deadline,10.351)

    def test_overcorrection_keeps_fixed_duration_and_voltage(self):
        p=self.gate();p.reset(10.);self.update(p,10.,20.)
        self.assertEqual(self.update(p,10.05,-3.,stamp=10.05),0.)
        self.assertEqual(self.update(p,10.11,-3.,stamp=10.05),-1.)
        self.assertAlmostEqual(p.deadline,10.26)

    def test_two_degrees_completes_without_two_new_samples(self):
        p=self.gate();p.reset(10.);self.update(p,10.,20.)
        self.assertEqual(self.update(p,10.05,2.,stamp=10.05),0.)
        self.assertTrue(p.done)

    def test_stale_and_nonfinite_data_neutralize_pulse(self):
        for stamp in (7.,float('nan')):
            p=self.gate();p.reset(10.);self.update(p,10.,20.)
            self.assertEqual(self.update(p,10.05,20.,stamp=stamp),0.)
            self.assertEqual(p.cutoff(10.05),0.)

    def test_pulse_voltage_mapping_only_applies_while_stationary(self):
        for steer,voltage in ((1.,0.),(-1.,3.)):
            axes=axes_from_command([0.,steer],SETTINGS,stopped_turn=True)
            self.assertEqual(axes[0],0)
            self.assertAlmostEqual(target_voltage(1,axes[1]),voltage,delta=.002)
            moving=axes_from_command([1.,steer],SETTINGS)
            low,high=SETTINGS['steering_voltage']['left_v' if steer>0 else 'right_v']
            self.assertTrue(low<=target_voltage(1,moving[1])<=high)
        self.assertEqual(axes_from_command([0.,0.],SETTINGS,stopped_turn=True),(0,0,0,0))
        with self.assertRaises(ValueError):axes_from_command([1.,1.],SETTINGS,stopped_turn=True)

    def test_live_controller_skips_stationary_and_new_sample_confirmation(self):
        c=hybrid.HybridTurnTests().controller(20.)
        c.n['stop_turn_confirm_stop']=False
        c.n['stop_turn_pulse']=copy.deepcopy(SETTINGS['stop_turn_pulse'])
        c.stop_turn_pulse=self.gate()
        # First neutral cycle is the stop request; speed is not a confirmation gate.
        state=np.zeros(4);goal=np.array([.8,0,0])
        np.testing.assert_array_equal(c.control(state,goal,.2,.015,10.),[0,0])
        self.assertEqual(c.stop_turn_phase,'turning')
        np.testing.assert_array_equal(c.control(state,goal,.2,.015,10.1),[0,1])
        state[3]=math.radians(18.1)
        np.testing.assert_array_equal(c.control(state,goal,0.,.015,10.2),[0,0])
        self.assertIsNone(c.stop_turn_target)
        self.assertGreater(c.control(state,goal,0.,.015,10.3)[0],0.)


class FixedPulseEngineTests(unittest.TestCase):
    setUp=fixtures.SchedulingTests.setUp
    tearDown=fixtures.SchedulingTests.tearDown
    wait_for=fixtures.SchedulingTests.wait_for

    def test_emulated_serial_receives_fixed_voltage_then_neutral(self):
        import threading
        c=MPC(self.engine.cfg);release=threading.Event();entered=threading.Event()
        c.set_path(np.array([[x,0,0,.35,.12,0] for x in np.linspace(0,.6,31)]))
        original=c.control
        def control(*args):
            if c.stop_turn_pulse.pulses:
                entered.set();release.wait(1.)
            return original(*args)
        c.control=control
        with self.engine.lock:
            self.engine.controller=c;self.engine.path=c.path;self.engine.goal=np.array([.6,0,0]);self.engine.phase='planned'
        try:
            self.engine.start();self.wait_for(lambda:self.port.target[1]!=0,3.)
            self.assertEqual(self.port.target[0],0)
            self.assertAlmostEqual(target_voltage(1,self.port.target[1]),0.,delta=.002)
            self.assertTrue(entered.wait(1.))
            self.wait_for(lambda:self.port.target==(0,0,0,0),.4)
        finally:
            self.engine.stop('test stop');release.set()
