"""Real-mode control scheduling using synthetic sensors and an in-memory MCU only."""
import json
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from core import Engine, ROOT
from transport import DemoPort

SETTINGS = json.loads((ROOT/'config/live.json').read_text(encoding='utf-8'))

class Vision:
    valid = True
    position_valid = True
    count = 1
    def snapshot(self):
        return {'status':'running','source':'0','world_units':'m',
                'capture_epoch':time.time() if self.valid else time.time()-5,
                'loaders':[{'position':{'valid':self.position_valid,'ground_xy_m':[.015,0.]},
                    'keypoints':[{'id':11,'valid':True,'confidence':.9},
                                 {'id':12,'valid':self.position_valid,'confidence':.9 if self.position_valid else .1}]}]*self.count}

class Imu:
    valid=True
    reason=''
    age=0.
    def snapshot(self):
        return {'state_valid':self.valid,'reason':self.reason,'sample_monotonic_s':time.monotonic()-self.age,'articulation_deg':0.,
                'channels':{n:{'heading_deg':0.,'heading_rate_deg_s':0.} for n in ('front','rear')}}

class SlowController:
    def __init__(self, block_after=0):
        self.entered=threading.Event();self.release=threading.Event();self.calls=0
        self.block_after=block_after;self.steering=self
    def observe(self,*args):pass
    def control(self,*args):
        self.calls+=1
        if self.calls>self.block_after:
            self.entered.set();self.release.wait(4)
        return np.array([.3,.1])

class SchedulingTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory();self.vision=Vision();self.port=DemoPort()
        self.engine=Engine(self.vision,Imu(),SETTINGS,Path(self.folder.name)/'run')
        self.engine.select_mode('real');self.engine.driver.connect('IN_MEMORY',factory=lambda:self.port)
        self.pulse_stop=threading.Event()
        def pulse():
            while not self.pulse_stop.wait(.05):self.engine.pulse()
        self.pulse_thread=threading.Thread(target=pulse,daemon=True);self.pulse_thread.start()
        self.wait_for(lambda:self.engine.driver.state.get('state')=='ready')
        self.controller=None
    def tearDown(self):
        self.engine.stop('test teardown')
        if self.controller:self.controller.release.set()
        self.pulse_stop.set();self.pulse_thread.join(1);self.engine.close();self.folder.cleanup()
    def wait_for(self,predicate,timeout=2):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            if predicate():return
            time.sleep(.01)
        self.fail(str(self.engine.snapshot()))
    def start_slow(self,block_after=0):
        self.controller=SlowController(block_after)
        with self.engine.lock:
            self.engine.controller=self.controller;self.engine.goal=np.array([.3,0,0])
            self.engine.path=np.array([[0,0,0,0,1,0],[.3,0,0,0,1,0]])
            self.engine.phase='planned'
        self.engine.start()
        self.assertTrue(self.controller.entered.wait(2),self.engine.reason)
    def test_slow_first_calculation_keeps_neutral_armed_then_accepts_command(self):
        self.start_slow();time.sleep(.65)
        self.assertTrue(self.port.armed,self.engine.reason)
        self.assertEqual(self.port.target,(0,0,0,0))
        self.assertEqual(self.engine.phase,'running',self.engine.reason)
        self.controller.release.set()
        self.wait_for(lambda:self.port.target[0]!=0)
    def test_angle_arrival_guard_neutralizes_steering_without_stopping_drive(self):
        self.start_slow();self.controller.angle_reached=lambda alpha:True
        self.controller.release.set();self.wait_for(lambda:self.port.target[0]!=0)
        self.assertEqual(self.port.target[1],0)
        self.assertTrue(self.port.armed)
    def test_right_turn_coasts_without_stopping_drive_and_resumes_if_short(self):
        original_control = SlowController.control
        def right_turn(controller, *args):
            original_control(controller, *args)
            return np.array([.3, -.5])
        with patch.object(SlowController, 'control', right_turn):
            self.start_slow()
            self.controller.last_result = {'target_articulation_rad': np.deg2rad(-12.56)}
            snapshot = self.engine.imu.snapshot
            def read():
                imu = snapshot()
                imu['articulation_deg'] = -9.9
                imu['channels']['front']['heading_rate_deg_s'] = front_rate
                return imu
            front_rate = -15.
            self.engine.imu.snapshot = read
            self.controller.release.set()
            self.wait_for(lambda: self.port.target[0] != 0)
            self.assertEqual(self.port.target[1], 0)
            front_rate = 0.
            self.wait_for(lambda: self.port.target[1] > 0)
            self.assertNotEqual(self.port.target[0], 0)
    def test_old_command_expires_to_neutral_while_calculation_is_blocked(self):
        self.start_slow(block_after=1)
        forward = f'SET {SETTINGS["forward_axis"]} '.encode()
        self.assertTrue(any(x.startswith(forward) for x in self.port.history))
        time.sleep(.5)
        self.assertEqual(self.port.target,(0,0,0,0))
        self.assertTrue(self.port.armed,self.engine.reason)
    def test_vision_loss_stops_during_blocked_calculation(self):
        self.start_slow();self.vision.valid=False
        self.wait_for(lambda:self.engine.phase=='waiting_vision',.6)
        self.assertIn('视觉定位过期',self.engine.reason)
        self.wait_for(lambda:not self.port.armed)
        self.controller.release.set();time.sleep(.2)
        self.assertEqual(self.port.target,(0,0,0,0))
    def test_expired_vision_recovers_same_path_after_stable_valid_data(self):
        self.start_slow();saved=self.engine.path;goal=self.engine.goal.copy()
        self.vision.valid=False
        self.wait_for(lambda:self.engine.phase=='waiting_vision')
        self.wait_for(lambda:not self.port.armed)
        detail=self.engine.snapshot()['last_vision_position_issue']
        self.assertEqual(detail['issue'],'localization_expired')
        self.assertGreater(detail['localization_age_s'],detail['maximum_age_s'])
        self.controller.release.set();time.sleep(.4)
        self.assertEqual(self.engine.phase,'waiting_vision');self.assertFalse(self.port.armed)
        self.vision.valid=True
        self.wait_for(lambda:self.engine.sensor_recovery_since is not None)
        self.vision.valid=False
        self.wait_for(lambda:self.engine.sensor_recovery_since is None)
        self.assertFalse(self.port.armed)
        self.vision.valid=True
        self.wait_for(lambda:self.engine.phase=='running',4)
        self.assertIs(self.engine.path,saved)
        np.testing.assert_array_equal(self.engine.goal,goal)
        self.wait_for(lambda:self.port.target[0]!=0,3)
    def test_manual_stop_after_expired_vision_cancels_resume(self):
        self.start_slow();self.vision.valid=False
        self.wait_for(lambda:self.engine.phase=='waiting_vision')
        self.engine.stop('manual cancel');self.vision.valid=True;self.controller.release.set()
        time.sleep(.6)
        self.assertEqual(self.engine.phase,'stopped');self.assertFalse(self.engine.resume_after_sensor)
        self.assertFalse(self.port.armed);self.assertEqual(self.port.target,(0,0,0,0))
    def test_page_loss_during_expired_vision_cancels_resume(self):
        self.start_slow();self.vision.valid=False
        self.wait_for(lambda:self.engine.phase=='waiting_vision');self.pulse_stop.set()
        self.wait_for(lambda:self.engine.phase=='fault',1.5)
        self.vision.valid=True;self.controller.release.set();time.sleep(.4)
        self.assertFalse(self.engine.resume_after_sensor);self.assertFalse(self.port.armed)
    def test_controller_disconnect_during_expired_vision_cancels_resume(self):
        self.start_slow();self.vision.valid=False
        self.wait_for(lambda:self.engine.phase=='waiting_vision');self.engine.driver.close()
        self.wait_for(lambda:self.engine.phase=='fault',1.5)
        self.vision.valid=True;self.controller.release.set();time.sleep(.4)
        self.assertFalse(self.engine.resume_after_sensor);self.assertFalse(self.port.armed)
    def test_expired_vision_displaced_recovery_replans_to_original_goal(self):
        with patch('core.HybridAStar.plan',side_effect=self.recovery_path) as planner:
            self.start_slow();goal=self.engine.goal.copy();self.vision.valid=False
            self.wait_for(lambda:self.engine.phase=='waiting_vision')
            original=self.vision.snapshot
            def displaced():
                value=original();value['loaders'][0]['position']['ground_xy_m']=[.015,.2];return value
            self.vision.snapshot=displaced;self.vision.valid=True;self.controller.release.set()
            self.wait_for(lambda:self.engine.recovery_replans==1,2)
            self.wait_for(lambda:self.engine.phase=='running',4)
            np.testing.assert_array_equal(planner.call_args.args[1],goal)
            np.testing.assert_allclose(self.engine.path[0,:2],[0.,.2],atol=1e-9)
    def test_position_loss_waits_then_resumes_same_path_with_frame_diagnostics(self):
        self.start_slow();saved=self.engine.path;self.vision.position_valid=False
        self.wait_for(lambda:self.engine.phase=='waiting_vision')
        self.wait_for(lambda:not self.port.armed)
        detail=self.engine.snapshot()['last_vision_position_issue']
        self.assertEqual(detail['detected_count'],1);self.assertEqual(detail['valid_position_count'],0)
        self.assertFalse(detail['loaders'][0]['keypoints_11_12'][1]['valid'])
        self.vision.position_valid=True;self.controller.release.set()
        self.wait_for(lambda:self.engine.phase=='running',4)
        self.assertIs(self.engine.path,saved);self.assertEqual(self.engine.replans,0)
        self.wait_for(lambda:self.port.target[0]!=0,3)
    def test_multiple_valid_vehicles_continue_selected_vehicle(self):
        self.start_slow();self.vision.count=2;self.controller.release.set()
        self.wait_for(lambda:self.port.target[0]!=0,3)
        self.assertEqual(self.engine.phase,'running')
        self.assertEqual(self.engine.loader_selector.status()['candidate_count'],2)
    def test_manual_stop_cancels_pending_vision_resume(self):
        self.start_slow();self.vision.count=0
        self.wait_for(lambda:self.engine.phase=='waiting_vision')
        self.engine.stop('manual cancel');self.vision.count=1;self.controller.release.set();time.sleep(.6)
        self.assertEqual(self.engine.phase,'stopped');self.assertFalse(self.port.armed)
    def test_page_loss_stops_during_blocked_calculation(self):
        self.start_slow();self.pulse_stop.set()
        self.wait_for(lambda:self.engine.phase=='fault',1.2)
        self.assertIn('页面',self.engine.reason)
        self.wait_for(lambda:not self.port.armed)
    def check_imu_wait(self,reason=None,age=0.):
        self.start_slow();self.engine.imu.reason=reason or '';self.engine.imu.valid=reason is None
        saved_path=self.engine.path;saved_goal=self.engine.goal.copy()
        self.engine.imu.age=age
        self.wait_for(lambda:self.engine.phase=='waiting_imu',.7)
        self.wait_for(lambda:not self.port.armed)
        self.assertEqual(self.port.target,(0,0,0,0))
        self.assertTrue(self.engine.resume_after_sensor)
        self.engine.imu.valid=True;self.engine.imu.age=0.;self.controller.release.set()
        self.wait_for(lambda:self.engine.phase=='running',4)
        self.wait_for(lambda:self.port.target[0]!=0,3)
        self.assertIsNone(self.engine.snapshot()['real_error'])
        self.assertIs(self.engine.path,saved_path)
        np.testing.assert_array_equal(self.engine.goal,saved_goal)
        self.assertEqual(self.engine.replans,0)
        self.assertTrue(self.port.armed)
    def test_fast_rotation_stops_then_automatically_resumes_original_path(self):
        self.check_imu_wait('FAST_ROTATION_ALIGNMENT_UNCERTAIN')
    def test_missing_imu_waits_without_fault(self):
        self.check_imu_wait('MISSING_OR_STALE_IMU')
    def test_expired_navigation_imu_waits_without_fault(self):
        self.check_imu_wait(age=3.)
    def test_manual_stop_cancels_pending_imu_resume(self):
        self.start_slow();self.engine.imu.valid=False;self.engine.imu.reason='MISSING_OR_STALE_IMU'
        self.wait_for(lambda:self.engine.phase=='waiting_imu')
        self.engine.stop('manual cancel');self.engine.imu.valid=True;self.controller.release.set()
        time.sleep(.7)
        self.assertEqual(self.engine.phase,'stopped');self.assertFalse(self.engine.resume_after_sensor)
        self.assertFalse(self.port.armed);self.assertEqual(self.port.target,(0,0,0,0))
    def test_page_loss_while_waiting_cancels_automatic_resume(self):
        self.start_slow();self.engine.imu.valid=False;self.engine.imu.reason='MISSING_OR_STALE_IMU'
        self.wait_for(lambda:self.engine.phase=='waiting_imu');self.pulse_stop.set()
        self.wait_for(lambda:self.engine.phase=='fault',1.2)
        self.engine.imu.valid=True;self.controller.release.set();time.sleep(.4)
        self.assertFalse(self.engine.resume_after_sensor);self.assertFalse(self.port.armed)
    def prepare_displaced_recovery(self):
        self.start_slow();self.engine.imu.valid=False;self.engine.imu.reason='MISSING_OR_STALE_IMU'
        self.wait_for(lambda:self.engine.phase=='waiting_imu')
        original=self.vision.snapshot
        def displaced():
            value=original();value['loaders'][0]['position']['ground_xy_m']=[.015,.2];return value
        self.vision.snapshot=displaced;self.engine.imu.valid=True;self.controller.release.set()
    @staticmethod
    def recovery_path(start,goal,*args):
        return np.array([[*start,.1,0.],[*goal,0.,.1,0.]])
    def test_departure_replans_from_measured_pose_to_original_goal(self):
        with patch('core.HybridAStar.plan',side_effect=self.recovery_path) as planner:
            self.prepare_displaced_recovery();goal=self.engine.goal.copy()
            self.wait_for(lambda:self.engine.recovery_replans==1,2)
            self.wait_for(lambda:self.engine.phase=='running',4)
            start=planner.call_args.args[0]
            np.testing.assert_allclose(start[:2],[0.,.2],atol=1e-9)
            np.testing.assert_array_equal(planner.call_args.args[1],goal)
            np.testing.assert_array_equal(self.engine.goal,goal)
            np.testing.assert_allclose(self.engine.path[0,:2],[0.,.2],atol=1e-9)
    def test_manual_stop_cancels_pending_recovery_plan(self):
        entered=threading.Event();release=threading.Event()
        def blocked(start,goal,*args):
            entered.set();release.wait(3);return self.recovery_path(start,goal)
        with patch('core.HybridAStar.plan',side_effect=blocked):
            try:
                self.prepare_displaced_recovery();self.assertTrue(entered.wait(2))
                self.assertEqual(self.engine.phase,'replanning_recovery')
                self.assertFalse(self.port.armed);self.assertEqual(self.port.target,(0,0,0,0))
                self.engine.stop('manual cancel');release.set();time.sleep(.4)
                self.assertEqual(self.engine.phase,'stopped');self.assertFalse(self.port.armed)
            finally:release.set()
    def test_failed_recovery_plan_remains_stopped(self):
        with patch('core.HybridAStar.plan',side_effect=ValueError('no feasible path')):
            self.prepare_displaced_recovery()
            self.wait_for(lambda: self.engine.phase == 'waiting_replan' and
                          'no feasible path' in self.engine.reason, 3)
            self.assertFalse(self.port.armed)
            self.assertEqual(self.port.target, (0, 0, 0, 0))
    def test_movement_during_recovery_plan_retries_from_new_pose(self):
        entered=threading.Event();release=threading.Event();starts=[]
        def blocked(start,goal,*args):
            starts.append(start.copy())
            if len(starts)==1:entered.set();release.wait(3)
            return self.recovery_path(start,goal)
        with patch('core.HybridAStar.plan',side_effect=blocked):
            try:
                self.prepare_displaced_recovery();self.assertTrue(entered.wait(2))
                original=self.vision.snapshot
                def displaced_again():
                    value=original();value['loaders'][0]['position']['ground_xy_m']=[.015,.25];return value
                self.vision.snapshot=displaced_again;release.set()
                self.wait_for(lambda:self.engine.phase=='running',4)
                self.assertEqual(len(starts),2)
                self.assertAlmostEqual(starts[1][1],.25)
            finally:release.set()
    def test_fast_rotation_accepted_by_imu_service_does_not_stop(self):
        self.start_slow();self.controller.release.set()
        self.engine.imu.reason='VALID_DELAYED_PLANAR_MANUAL_REFERENCE_FAST_ROTATION_ACCEPTED'
        self.wait_for(lambda:self.port.target[0]!=0)
        self.assertEqual(self.engine.phase,'running');self.assertTrue(self.port.armed)
    def test_other_imu_failure_still_faults(self):
        self.start_slow();self.engine.imu.valid=False;self.engine.imu.reason='USB_DISCONNECTED'
        self.wait_for(lambda:self.engine.phase=='fault')
        self.assertIn('USB_DISCONNECTED',self.engine.reason)
    def test_controller_error_is_latched_after_ready(self):
        self.start_slow();self.port.rx.extend(b'ERR DAC TEST\r\n')
        self.wait_for(lambda:self.engine.phase=='fault')
        self.assertIn('ERR DAC TEST',self.engine.reason)
        self.wait_for(lambda:self.engine.driver.state.get('state')=='ready')
        self.assertIn('ERR DAC TEST',self.engine.reason)
    def test_stop_during_calculation_never_replays_result(self):
        self.start_slow();self.engine.stop('manual stop');self.controller.release.set();time.sleep(.3)
        self.assertEqual(self.engine.phase,'stopped')
        self.assertFalse(self.port.armed)
        self.assertFalse(any(x.startswith(b'SET 47 ') for x in self.port.history))
    def test_solver_hang_eventually_faults_without_motion(self):
        self.start_slow()
        self.wait_for(lambda:self.engine.phase=='fault',2.5)
        self.assertIn('控制计算超过',self.engine.reason)
        self.wait_for(lambda:not self.port.armed)
        self.assertFalse(any(x.startswith(b'SET 47 ') for x in self.port.history))
    def test_actual_planner_mpc_with_emulated_actuator_stays_enabled(self):
        self.engine.set_goal([.3,0,0]);self.wait_for(lambda:self.engine.phase!='planning',15)
        self.assertEqual(self.engine.phase,'planned',self.engine.reason);self.engine.start()
        self.wait_for(lambda:self.port.target[0]!=0,3)
        end=time.monotonic()+1.5
        while time.monotonic()<end:
            self.assertIn(self.engine.phase,('running','arming'),self.engine.reason)
            time.sleep(.02)
        self.assertTrue(self.port.armed,self.engine.reason)

if __name__=='__main__':unittest.main()
