"""Stone target geometry and four-channel workflow using synthetic sensors only."""
import time
import threading
import copy
import unittest
from unittest.mock import patch
import numpy as np
from stone_task import StoneJob, StoneVisionUnavailable, bucket_tip
from protocol import target_voltage
import test_control_scheduling as fixtures


def tip_points(x=.2):
    return [{'id':i,'valid':True,'ground_xy_m':[x,y]} for i,y in ((3,-.03),(4,.03),(1,-.02),(2,.02))]


class GeometryTests(unittest.TestCase):
    def job(self,points=None):
        return StoneJob({'stones':[{'index':1,'position':{'valid':True,'ground_xy_m':[.55,0]}}]},
                        {'keypoints':tip_points() if points is None else points,'state':'low_load'},np.zeros(4),{})

    def test_tip_34_and_exact_12_substitution(self):
        points=tip_points();points[2]['ground_xy_m'][0]=.12;points[3]['ground_xy_m'][0]=.12
        xy,source=bucket_tip({'keypoints':points});np.testing.assert_allclose(xy,[.2,0]);self.assertEqual(source,'3_4')
        points[0]['valid']=False
        xy,source=bucket_tip({'keypoints':points});np.testing.assert_allclose(xy,[.12,0]);self.assertEqual(source,'1_2_substitute')
        points[2]['valid']=False
        with self.assertRaises(StoneVisionUnavailable):bucket_tip({'keypoints':points})

    def test_five_cm_target_is_bucket_target_not_pivot(self):
        job=self.job()
        np.testing.assert_allclose(job.target,[.5,0])
        np.testing.assert_allclose(job.pivot_goal(np.zeros(4)),[.3,0,0])
        job.tip=np.array([.5,0]);self.assertTrue(job.arrived(np.array([.3,0,0,0])))
        job.tip=np.array([.3,0]);self.assertFalse(job.arrived(np.array([.3,0,0,0])))

    def test_no_stone_and_moved_stone_never_use_old_observation(self):
        job=self.job()
        with self.assertRaises(StoneVisionUnavailable):job.observe_navigation({'stones':[]},{'keypoints':tip_points()})
        with self.assertRaises(StoneVisionUnavailable):
            job.observe_navigation({'stones':[{'position':{'valid':True,'ground_xy_m':[1.,0]}}]},{'keypoints':tip_points()})

    def test_default_duration_is_seven_seconds(self):
        self.assertEqual(self.job().cfg['work_signal_seconds'],7.)


class StoneWorkflowTests(unittest.TestCase):
    setUp=fixtures.SchedulingTests.setUp
    tearDown=fixtures.SchedulingTests.tearDown
    wait_for=fixtures.SchedulingTests.wait_for
    start_slow=fixtures.SchedulingTests.start_slow

    def test_stopped_heading_uses_new_fixes_and_shortest_turn_before_lowering(self):
        from artic_nav.goal_region import StoneRegion
        e = self.engine
        with e.lock:
            for yaw, turn in [(170., 0), (165., 1), (-165., -1)]:
                with self.subTest(yaw=yaw):
                    job = self.scene()
                    job.region = StoneRegion([-.7, 0.], [[-1,-1],[1,-1],[1,1],[-1,1]], e.cfg['geometry'])
                    state = np.array([0., 0., np.deg2rad(yaw), 0.])
                    job.started = True
                    e.begin_stone_work(state)
                    self.assertEqual(job.work_step, 'check_stopped_heading')
                    start = job.wait_since
                    state[0] = -.08  # Stop at 62 cm after the 70 cm trigger.
                    def sample(dt, captured):
                        return e.service_stopped_heading(state, {'sample_monotonic_s': start+dt},
                            {'heading_rate_deg_s': 0.}, start+dt, 0., start+captured)
                    sample(.5, -.1)
                    sample(.6, .1)
                    sample(.7, .1)
                    self.assertEqual(job.work_step, 'check_stopped_heading')
                    sample(.8, .7)
                    if turn == 0:
                        self.assertEqual(job.work_step, 'low_unload')
                        continue
                    self.assertEqual(job.work_step, 'aim_at_stone')
                    with patch.object(e, 'stone_arm', return_value=True):
                        sample(.9, .8)
                    self.assertEqual(e.command[0], 0.)
                    self.assertEqual(np.sign(e.command[1]), turn)
                    self.assertEqual(e.axes[2:], (0,0))
                    state[2] = -np.pi
                    sample(1., .9)
                    self.assertEqual(job.work_step, 'check_stopped_heading')
                    self.assertEqual(e.axes, (0,0,0,0))
                    sample(1.3, 1.1)
                    sample(1.8, 1.6)
                    self.assertEqual(job.work_step, 'low_unload')

    def scene(self,label='low_load'):
        self.label=label;self.x=0.;self.points_valid=True;self.stone_visible=True
        previous=self.vision.snapshot
        def snapshot():
            v=previous();loader=v['loaders'][0]
            loader['state']=self.label;loader['position']['ground_xy_m']=[self.x+.015,0.]
            loader['keypoints']=tip_points(self.x+.2)
            if not self.points_valid:
                for p in loader['keypoints']:p['valid']=False
            v['stones']=[{'index':1,'position':{'valid':True,'ground_xy_m':[.55,0]}}] if self.stone_visible else []
            return v
        self.vision.snapshot=snapshot
        v=self.vision.snapshot()
        job=StoneJob(v,v['loaders'][0],np.zeros(4),{'stone_task':{'stop_stable_s':.05,'work_pulse_s':.15,'work_signal_seconds':.4}})
        self.engine.stone_job=job
        return job

    def work(self,label):
        job=self.scene(label)
        with self.engine.lock:
            job.started=True;self.engine.begin_stone_work(np.zeros(4));job.work_step='low_unload'
        return job

    def finish_sequence(self,job):
        self.wait_for(lambda:job.work_step=='high_load',5)
        self.label='high_load'
        self.wait_for(lambda:job.stage=='done',3)
        self.wait_for(lambda:not self.port.armed and self.port.target==(0,0,0,0))

    def test_recognized_target_still_sends_both_channels(self):
        job=self.work('low_unload')
        self.wait_for(lambda:all(self.engine.axes[2:]))
        self.assertEqual(job.work_step,'low_unload')
        self.assertEqual(self.engine.axes[:2],(0,0))
        self.wait_for(lambda:job.work_step=='forward')
        self.assertGreaterEqual(job.pulses,1)

    def test_unknown_posture_from_start_completes_sequence(self):
        job=self.work(None)
        self.wait_for(lambda:job.stage=='done',6)
        self.assertIsNone(job.last_posture)
        self.assertEqual(self.engine.phase,'arrived')
        self.assertEqual(self.engine.axes,(0,0,0,0))

    def test_automatic_lowering_commits_to_forward_even_if_aim_changes(self):
        with patch.object(self.engine, 'stone_aim_ok', return_value=False) as aim:
            job = self.work(None)
            self.wait_for(lambda: self.engine.axes[0] > 0, 4)
            self.finish_sequence(job)
            self.assertAlmostEqual(job.forward_elapsed, job.cfg['forward_seconds'])
            aim.assert_not_called()
            self.assertEqual(job.alignment_plans, 0)

    def test_manual_stone_load_still_rechecks_aim_after_lowering(self):
        with patch.object(self.engine, 'stone_aim_ok', return_value=False) as aim:
            with self.engine.lock:
                job = self.work(None)
                job.trigger = 'manual_load_after_neutral'
            self.wait_for(lambda: aim.called, 3)
            self.assertEqual(job.work_step, 'straighten')
            self.assertEqual(job.forward_elapsed, 0.)

    def test_work_pause_preserves_remaining_signal_time(self):
        job=self.work(None)
        self.wait_for(lambda:job.work_signal_elapsed>.1)
        self.vision.valid=False;self.wait_for(lambda:not self.port.armed)
        spent=job.work_signal_elapsed;time.sleep(.5)
        self.assertAlmostEqual(spent,job.work_signal_elapsed)
        self.assertEqual(self.port.target,(0,0,0,0))
        self.vision.valid=True;self.finish_sequence(job)

    def test_insert_continues_with_five_degree_articulation(self):
        job=self.work('low_unload')
        self.wait_for(lambda:job.work_step=='forward')
        original=self.engine.imu.snapshot
        def measured():
            imu=original()
            imu['articulation_deg']=5.
            imu['channels']['rear']['heading_deg']=-5.
            return imu
        self.engine.imu.snapshot=measured
        self.wait_for(lambda:self.port.target[0]==self.engine.settings['forward_axis'] and self.port.target[1]!=0,3.)
        self.wait_for(lambda:job.work_step=='high_load',3.)
        self.assertAlmostEqual(job.forward_elapsed,1.)
        
    def test_unknown_posture_during_forward_does_not_pause_drive(self):
        job=self.work('low_unload');self.wait_for(lambda:job.work_step=='forward')
        self.label=None
        self.wait_for(lambda:self.port.target[0]!=0,3)
        self.assertTrue(job.started);self.assertNotEqual(self.engine.phase,'fault')

    def test_low_unload_simultaneous_voltage_and_neutral_chassis(self):
        job=self.work('high_load')
        self.wait_for(lambda:all(self.engine.axes[2:]))
        self.assertEqual(self.engine.axes[:2],(0,0))
        self.assertAlmostEqual(target_voltage(2,self.engine.axes[2]),0.,delta=.001)
        self.assertAlmostEqual(target_voltage(3,self.engine.axes[3]),3.04,delta=.002)
        self.finish_sequence(job)
        self.wait_for(lambda:not self.port.armed)
        self.assertEqual(self.port.target,(0,0,0,0))

    def test_manual_stop_cancels_future_work(self):
        job=self.work('high_load');self.wait_for(lambda:self.port.target[3]>0)
        self.engine.stop('manual stop');self.label='low_load';time.sleep(.5)
        self.assertFalse(job.started);self.assertEqual(job.stage,'cancelled')
        self.assertEqual(self.port.target,(0,0,0,0));self.assertFalse(self.port.armed)

    def test_vision_loss_during_pulse_stops_and_valid_data_resumes(self):
        job=self.work('high_load');self.wait_for(lambda:self.port.target[3]>0)
        self.vision.valid=False
        self.wait_for(lambda:not self.port.armed)
        self.assertTrue(job.started);self.assertEqual(self.port.target,(0,0,0,0))
        self.vision.valid=True;self.label='low_unload'
        self.finish_sequence(job)

    def test_page_loss_cancels_work(self):
        job=self.work('high_load');self.pulse_stop.set()
        self.wait_for(lambda:self.engine.phase=='fault',2)
        self.assertFalse(job.started);self.wait_for(lambda:not self.port.armed)

    def test_imu_alignment_failure_pauses_work_then_recovers(self):
        job=self.work('high_load');self.wait_for(lambda:self.port.target[3]>0)
        self.engine.imu.valid=False;self.engine.imu.reason='WAITING_FOR_ALIGNMENT_BRACKETS'
        self.wait_for(lambda:not self.port.armed)
        self.assertTrue(job.started);self.assertEqual(self.engine.phase,'work_wait')
        self.engine.imu.valid=True;self.label='low_unload'
        self.finish_sequence(job)

    def test_controller_disconnect_cancels_work(self):
        job=self.work('high_load');self.wait_for(lambda:self.port.target[3]>0)
        self.engine.driver.close();self.wait_for(lambda:self.engine.phase=='fault')
        self.assertFalse(job.started);self.assertEqual(self.engine.axes,(0,0,0,0))

    def test_navigation_arrival_enters_timed_work(self):
        job=self.scene('low_unload');self.start_slow();self.controller.release.set()
        self.x=.3
        self.finish_sequence(job)
        self.assertGreaterEqual(job.pulses,2);self.assertEqual(self.engine.phase,'arrived')
        self.assertEqual(self.port.target,(0,0,0,0))

    def test_missing_all_bucket_points_pauses_navigation(self):
        job=self.scene();self.start_slow();self.points_valid=False
        self.wait_for(lambda:self.engine.phase=='waiting_vision')
        self.controller.release.set();self.wait_for(lambda:not self.port.armed)
        self.assertTrue(job.started);self.assertEqual(self.port.target,(0,0,0,0))

    def test_task_preparation_uses_pivot_goal_without_arming(self):
        self.scene()
        def plan(start,goal,*args,**kwargs):return np.array([[*start,0.,0.],[*goal,0.,.1,0.]])
        with patch('core.HybridAStar.plan',side_effect=plan):
            self.engine.prepare_stone_task()
            self.wait_for(lambda:self.engine.phase=='planned')
        np.testing.assert_allclose(self.engine.goal,[.25,0,0],atol=1e-8)
        self.assertFalse(self.engine.stone_job.started);self.assertFalse(self.port.armed)

    def test_near_missing_stone_starts_straighten_not_far_missing(self):
        job=self.scene();self.start_slow();self.x=.22;self.stone_visible=False
        self.wait_for(lambda:job.stage=='work')
        self.assertEqual(job.trigger,'stone_occluded_or_shifted')
        self.assertEqual(job.work_step,'straighten')
        self.controller.release.set()
        self.assertEqual(self.engine.axes[0],0)

    def test_far_missing_stone_waits_without_work(self):
        job=self.scene();self.start_slow();self.stone_visible=False
        self.wait_for(lambda:self.engine.phase=='waiting_vision')
        self.assertEqual(job.stage,'navigation');self.assertIsNone(job.work_step)

    def test_expired_vehicle_frame_is_not_occlusion_trigger(self):
        job=self.scene();self.start_slow();self.vision.valid=False;self.x=.22;self.stone_visible=False
        self.wait_for(lambda:self.engine.phase=='waiting_vision')
        self.assertEqual(job.stage,'navigation')

    def test_forward_pause_preserves_remaining_time(self):
        job=self.work('low_unload')
        self.wait_for(lambda:job.forward_elapsed>.15,3)
        self.vision.valid=False;self.wait_for(lambda:not self.port.armed)
        spent=job.forward_elapsed;time.sleep(.3)
        self.assertAlmostEqual(spent,job.forward_elapsed,places=5)
        self.assertEqual(self.port.target,(0,0,0,0))
        self.vision.valid=True;self.finish_sequence(job)
        self.assertAlmostEqual(job.forward_elapsed,1.)
        self.assertEqual(self.engine.axes,(0,0,0,0))

    def test_high_load_uses_both_voltages_simultaneously(self):
        job=self.work('low_unload')
        self.wait_for(lambda:job.work_step=='high_load',4)
        self.wait_for(lambda:self.port.target[2]<0,3)
        self.assertAlmostEqual(target_voltage(3,self.engine.axes[3]),0.,delta=.001)
        self.assertEqual(self.engine.axes[:2],(0,0))
        self.assertLess(self.port.target[3],0)
        self.assertAlmostEqual(target_voltage(2,self.engine.axes[2]),3.04,delta=.002)
        self.assertEqual(self.engine.axes[:2],(0,0))
        self.label='high_load';self.wait_for(lambda:job.stage=='done',3)
        self.wait_for(lambda:not self.port.armed)
        self.assertFalse(self.port.armed)

    def test_high_unload_simultaneous_and_completes_without_posture(self):
        job=self.work(None)
        with self.engine.lock:
            self.engine.stone_step('high_unload',np.zeros(4),time.monotonic(),0.)
        self.wait_for(lambda:all(self.engine.axes[2:]))
        self.assertEqual(self.engine.axes[:2],(0,0))
        for axis in (2,3):self.assertAlmostEqual(target_voltage(axis,self.engine.axes[axis]),3.04,delta=.002)
        self.wait_for(lambda:job.stage=='done')
        self.wait_for(lambda:not self.port.armed)
        self.assertEqual(self.port.target,(0,0,0,0))

    def test_straightening_uses_imu_zero_and_holds_drive(self):
        job=self.scene('low_unload');self.alpha=12.
        previous=self.engine.imu.snapshot
        def imu():
            v=previous();v['articulation_deg']=self.alpha;v['channels']['rear']['heading_deg']=-self.alpha
            return v
        self.engine.imu.snapshot=imu
        with self.engine.lock:
            job.started=True;self.engine.begin_stone_work(np.array([0.,0.,0.,np.deg2rad(12)]))
        self.wait_for(lambda:self.engine.axes[1]>0,3)
        self.assertEqual(self.engine.axes[0],0);self.assertEqual(self.engine.axes[2:],(0,0))
        self.alpha=0.
        self.wait_for(lambda:job.work_step=='low_unload',3)
        self.assertEqual(self.engine.axes[1],0)

    def test_bad_heading_plans_instead_of_driving_straight(self):
        job=self.scene('low_unload')
        with self.engine.lock:
            job.started=True;self.engine.begin_stone_work(np.zeros(4))
        previous=self.engine.imu.snapshot
        def imu():
            v=previous()
            for c in v['channels'].values():c['heading_deg']=90.
            return v
        self.engine.imu.snapshot=imu
        with patch.object(self.engine,'plan_stone_alignment') as plan:
            self.wait_for(lambda:plan.called,3)
            self.assertEqual(job.work_step,'straighten')
            self.assertEqual(self.engine.axes,(0,0,0,0))

    def test_manual_stop_during_forward_never_enters_high_load(self):
        job=self.work('low_unload');self.wait_for(lambda:self.engine.axes[0]>0,3)
        self.engine.stop('manual');time.sleep(1.2)
        self.assertEqual(job.stage,'cancelled');self.assertFalse(job.started)
        self.assertEqual(self.engine.axes,(0,0,0,0));self.assertFalse(self.port.armed)

    def test_alignment_plan_keeps_zero_joint_goal_and_can_resume(self):
        job=self.work('low_unload')
        def plan(start,goal,*args,**kwargs):
            return np.array([[*start,0.,0.],[*goal,0.,.1,0.]])
        with patch('artic_nav.planner.HybridAStar.plan',side_effect=plan):
            with self.engine.lock:self.engine.plan_stone_alignment(np.zeros(4),time.monotonic())
            self.wait_for(lambda:job.stage=='alignment_navigation',3)
            self.assertEqual(self.engine.cfg['navigation']['goal_articulation_deg'],0.)
            self.assertEqual(self.engine.path[-1,3],0.)
            self.engine.stop('manual')
        self.assertNotIn('goal_articulation_deg',self.engine.cfg['navigation'])

    def test_manual_stop_cancels_pending_alignment_plan(self):
        job=self.work('low_unload');entered=threading.Event();release=threading.Event()
        def plan(start,goal,*args,**kwargs):
            entered.set();release.wait(3)
            return np.array([[*start,0.,0.],[*goal,0.,.1,0.]])
        with patch('artic_nav.planner.HybridAStar.plan',side_effect=plan):
            with self.engine.lock:self.engine.plan_stone_alignment(np.zeros(4),time.monotonic())
            self.assertTrue(entered.wait(1));self.engine.stop('manual');release.set();time.sleep(.3)
            self.assertEqual(self.engine.phase,'stopped');self.assertFalse(job.started)
            self.assertEqual(self.engine.axes,(0,0,0,0))

    def test_planner_does_not_accept_goal_with_nonzero_joint_when_required(self):
        from artic_nav.planner import HybridAStar,PlanningError
        cfg=copy.deepcopy(self.engine.cfg);cfg['navigation']['planner_max_nodes']=1
        cfg['navigation']['goal_articulation_deg']=0.
        cfg['navigation']['goal_articulation_tolerance_deg']=1.
        with self.assertRaises(PlanningError):HybridAStar(cfg).plan(np.array([0.,0.,0.,.2]),np.zeros(3))
        cfg['navigation'].pop('goal_articulation_deg')
        self.assertEqual(len(HybridAStar(cfg).plan(np.array([0.,0.,0.,.2]),np.zeros(3))),1)


