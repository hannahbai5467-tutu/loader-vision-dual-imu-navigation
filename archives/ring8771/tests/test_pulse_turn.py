"""Include measured low-rate/delayed feedback, not only ideal instant sensors."""
import math
import time
import threading
import unittest
from artic_nav.stopped_steering import StoppedSteeringPulse
import test_stop_turn as integration
import numpy as np
from artic_nav.controller import MPC


class PulseTests(unittest.TestCase):
    def gate(self):return StoppedSteeringPulse({})
    def step(self,p,t,angle=0,target=20,stamp=None,measurement=None,rate=0):
        return p.update(t,math.radians(angle),math.radians(target),t if stamp is None else stamp,
                        t if measurement is None else measurement,math.radians(rate),math.radians(1))

    def test_no_repeated_or_pre_pulse_feedback_can_restart_motion(self):
        p=self.gate();self.assertEqual(self.step(p,.1),0);self.assertGreater(self.step(p,.2),0)
        self.assertEqual(p.cutoff(.31),0)
        for t in (.4,.8,1.,1.5):self.assertEqual(self.step(p,t,stamp=.2,measurement=.2),0)
        self.assertEqual(self.step(p,1.6,measurement=.3),0)
        self.assertEqual(self.step(p,1.7,measurement=1.),0)
        self.assertGreater(self.step(p,1.8,measurement=1.1),0)

    def test_crossing_neutralizes_before_opposite_pulse(self):
        p=self.gate();self.step(p,.1);self.step(p,.2)
        self.assertEqual(self.step(p,.21,angle=22),0)
        self.assertEqual(self.step(p,.22,angle=22),0)
        self.assertEqual(self.step(p,.7,angle=22),0)
        u=self.step(p,.8,angle=22)
        self.assertLess(u,0);self.assertLessEqual(abs(u),.08);self.assertEqual(p.reversals,1)

    def test_arrival_requires_two_stable_new_post_neutral_samples(self):
        p=self.gate();self.step(p,.1);self.step(p,.2);p.cutoff(.31)
        self.assertEqual(self.step(p,.7,angle=20,rate=20),0);self.assertFalse(p.done)
        self.step(p,.8,angle=20);self.assertFalse(p.done)
        self.step(p,.81,angle=20,stamp=.8);self.assertFalse(p.done)
        self.step(p,.9,angle=20);self.assertTrue(p.done)

    def test_near_target_pulse_is_shorter_and_weaker(self):
        far=self.gate();near=self.gate()
        for p,target in ((far,20),(near,2)):
            self.step(p,.1,target=target);self.step(p,.2,target=target)
        self.assertLess(near.deadline,far.deadline);self.assertLess(near.output,far.output)

    def test_delayed_low_rate_plant_converges_without_sustained_oscillation(self):
        # Reported samples every .64s, .63s delay, 80ms actuator lag and 120ms tail.
        # Nonzero commands can still produce 30deg/s, regardless of small amplitude.
        for start,target in ((20,-8.786),(-20,.214),(0,20),(0,-20)):
            with self.subTest(start=start,target=target):
                p=self.gate();angle=float(start);rate=0.;history=[];commands=[];u=0.
                observed=(0.,angle,0.,0.);next_sample=.64;stopped_at=None
                for i in range(1,9001):
                    t=i*.01;commands.append((t,u))
                    delayed=commands[max(0,len(commands)-9)][1]
                    desired=math.copysign(30.,delayed) if delayed else 0.
                    rate+=(desired-rate)*(1-math.exp(-.01/.12));angle+=rate*.01
                    history.append((t,angle,rate))
                    if t+1e-8>=next_sample:
                        measured=max(0.,t-.63);row=history[max(0,int(measured/.01)-1)]
                        observed=(t,row[1],row[2],row[0]);next_sample+=.64
                    if i%10==0:
                        stamp,a,w,mt=observed
                        u=self.step(p,t,angle=a,target=target,stamp=stamp,measurement=mt,rate=w)
                    if i%5==0:u=p.cutoff(t)
                    if p.done:stopped_at=t;break
                self.assertIsNotNone(stopped_at,(start,target,angle,p.diagnostics()))
                self.assertLessEqual(abs(angle-target),1.)
                self.assertLessEqual(p.reversals,3)
                self.assertLess(p.pulses,30)


class PulseEngineTests(unittest.TestCase):
    setUp=integration.StopTurnEngineTests.setUp
    tearDown=integration.StopTurnEngineTests.tearDown
    wait_for=integration.StopTurnEngineTests.wait_for

    def test_guard_ends_pulse_even_if_next_control_calculation_blocks(self):
        c=MPC(self.engine.cfg);release=threading.Event();entered=threading.Event()
        path=np.array([[x,0,0,.35,.12,0] for x in np.linspace(0,.6,31)]);c.set_path(path)
        original=c.control
        def control(*a):
            if c.stop_turn_pulse.pulses:
                entered.set();release.wait(1.)
            return original(*a)
        c.control=control
        with self.engine.lock:
            self.engine.controller=c;self.engine.path=path;self.engine.goal=np.array([.6,0,0]);self.engine.phase='planned'
        try:
            self.engine.start();self.wait_for(lambda:self.port.target[1]!=0,4)
            self.assertEqual(self.port.target[0],0)
            self.assertTrue(entered.wait(1.))
            self.wait_for(lambda:self.port.target==(0,0,0,0),.4)
            self.assertEqual(c.stop_turn_pulse.pulses,1)
        finally:
            self.engine.stop('test stop');release.set()
