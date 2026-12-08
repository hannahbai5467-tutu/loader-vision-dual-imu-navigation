import json
from functools import partial
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from localization.contracts import ImuSample
from localization.heading_reference import HeadingReferenceView
from localization.spi_navigation import SpiNavigation
from test_eskf_math import calibration


class SpiNavigationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'config.json'
        self.cfg = dict(calibration(), enabled=True, position_mode='spi_after_reference',
                        reference_window_s=.16, raw_source={'url': 'unused'})
        self.cfg.pop('visual_position_std_m')
        self.settings = dict(marker_offset_m=.015, imu_max_age_s=2.5)
        self.r = self.runtime()

    def runtime(self):
        self.path.write_text(json.dumps(self.cfg))
        runtime = SpiNavigation(self.path, None, self.settings)
        runtime.heading_view_factory = partial(HeadingReferenceView, directory=self.path.parent)
        self.save_heading(1)
        return runtime

    def save_heading(self, boot, front=90., rear=90.):
        path = self.path.parent / 'imu_reference_spi_20261123T120000Z.json'
        path.write_text(json.dumps(dict(boot_id=boot, front_world_heading_deg=90., rear_world_heading_deg=90.,
                                        articulation_reference_deg=0., sensor_reference={
                                            'front': {'raw_yaw_deg':front}, 'rear': {'raw_yaw_deg':rear}})))

    def pair(self, k, acceleration=0., boot=1):
        for side in ('front','rear'):
            self.r.receive(ImuSample(side,k,boot,k*40000,100+k*.04,(acceleration,0.,9.80665),
                                     (0.,0.,0.),(0.,0.,0.)))

    def scene(self,t,x):
        return dict(status='running',world_units='m',capture_epoch=t,loaders=[dict(
            position=dict(valid=True,ground_xy_m=[x+.015,2.]),
            frame_heading=dict(valid=True,front_heading_rad=0.,rear_heading_rad=0.))])

    def test_single_origin_followed_by_imu_only(self):
        with patch('time.monotonic',return_value=100.):
            self.r.request_reference(True)
        for k in range(1,51):
            self.pair(k)
        self.r.tick(self.scene(99.,700.),102.,102.)
        self.assertIsNone(self.r.reference)
        # New frame captured after confirmation, now already 1.5 s old.
        self.r.tick(self.scene(100.5,1.),102.,102.)
        self.assertIsNotNone(self.r.reference)
        for k in range(51,77):
            self.pair(k,1.)
        for scene in (self.scene(103.,900.),{},self.scene(1.,-700.)):
            self.r.tick(scene,103.04,103.04)
            with patch('time.monotonic',return_value=103.045):
                result=self.r.snapshot()
            np.testing.assert_allclose(result['vehicle_state'],[1.5,2.,0.,0.],atol=.005)
            self.assertEqual(self.r.visual_count,0)
        with patch('time.monotonic',return_value=107.):
            self.assertFalse(self.r.snapshot()['state_valid'])
        self.pair(1,boot=2)
        self.assertIsNone(self.r.reference)
        self.assertFalse(self.r.snapshot()['state_valid'])

    def test_unmeasured_mount_never_creates_a_pose(self):
        self.cfg['front']['rotation_body_from_sensor']=None
        runtime=self.runtime()
        with self.assertRaisesRegex(ValueError,'front.rotation_body_from_sensor'):
            runtime.request_reference(True)
        self.assertFalse(runtime.snapshot()['state_valid'])
        self.assertEqual(runtime.status()['lifecycle'],'WAITING_CONFIG')

    def test_unmeasured_biases_only_are_optional_in_spi_mode(self):
        for side in ('front','rear'):
            self.cfg[side]['accel_bias_sensor_m_s2'] = None
            for key in ('accel_bias_walk','gyro_bias_walk'):
                self.cfg[side]['noise_parameters'][key] = None
        self.cfg['initial_std']['accel_bias_m_s2'] = None
        self.r = self.runtime()
        self.assertEqual(len(self.r.status()['omitted_bias_terms']), 7)
        with patch('time.monotonic',return_value=100.):
            self.r.request_reference(True)
        for k in range(1,26):
            self.pair(k)
        self.r.tick(self.scene(100.5,1.),101.,101.)
        for k in range(26,36):
            self.pair(k,1.)
        with patch('time.monotonic',return_value=101.45):
            pose=self.r.snapshot()
        self.assertTrue(pose['state_valid'])
        self.assertGreater(pose['vehicle_state'][0],1.)
        self.assertIsNone(self.r.config['front']['accel_bias_sensor_m_s2'])
        self.cfg['rear']['sensor_from_pivot_body_m'] = None
        self.assertEqual(self.runtime().missing, ['rear.sensor_from_pivot_body_m'])

    def test_planner_reads_pose_without_camera_or_bucket(self):
        from core import Engine
        engine = object.__new__(Engine)
        engine.mode = 'real'
        engine.localization = self.r
        engine.imu = Mock()
        engine.imu.snapshot.return_value = dict(state_valid=True, vehicle_state=(1.,2.,.3,.1),
                                                channels={'front': {}, 'rear': {}})
        engine.vision = Mock()
        engine.vision.snapshot.side_effect = AssertionError('camera read while fetching pose')
        np.testing.assert_allclose(engine.current(), [1.,2.,.3,.1])
        engine.vision.snapshot.assert_not_called()

    def test_stone_arrival_needs_position_and_both_angles(self):
        from stone_task import StoneJob
        vision={'stones':[{'position':{'valid':True,'ground_xy_m':[.65,0.]}}]}
        job=StoneJob(vision,{},np.zeros(4),{},tip_offset=[.2,0.])
        arrived=np.array([.4,0.,0.,0.])
        self.assertTrue(job.arrived(arrived))
        self.assertFalse(job.arrived(np.zeros(4)))
        for index in (2,3):
            out_of_angle=arrived.copy()
            out_of_angle[index]=np.deg2rad(3.1)
            self.assertFalse(job.arrived(out_of_angle))

    def test_rear_translation_with_visual_origin_and_front_heading(self):
        self.cfg.update(position_mode='rear_imu_displacement',straight_rear_to_bucket_m=.34,rear_static_deadband_m_s2=.032)
        self.cfg.pop('hinge_std_m')
        self.cfg.pop('initial_std')
        for side in ('front','rear'):
            self.cfg[side].pop('sensor_from_pivot_body_m')
        self.r=self.runtime()
        for k in range(1,26):
            self.pair(k)
        scene=self.scene(100.5,1.)
        scene['loaders'][0]['keypoints']=[
            dict(id=i,valid=True,ground_xy_m=[1.2,y]) for i,y in ((3,1.95),(4,2.05))]
        self.r.tick(scene,101.,101.)
        self.assertIsNotNone(self.r.reference)
        fixed=self.r.reference
        self.r.request_reference(True)  # Old clients cannot reset the auto-fix.
        self.assertIs(self.r.reference, fixed)
        with patch('time.monotonic',return_value=101.):
            self.r.observe_drive('tx',b'SET 100 0 0 0\n')
        for k in range(26,52):
            for side,a in [('front',12.),('rear',1.)]:
                self.r.receive(ImuSample(side,k,1,k*40000,100+k*.04,(a,0.,9.80665),
                                         (0.,0.,0.),(0.,0.,0.)))
        with patch('time.monotonic',return_value=102.05):
            pose=self.r.snapshot()
        self.assertEqual(pose['data_origin'],'live_spi_rear_odometry')
        np.testing.assert_allclose(pose['rear_xy_m'],[.86+.5204,2.],atol=.001)
        np.testing.assert_allclose(pose['vehicle_state'],[1.+.5204,2.,0.,0.],atol=.001)
        self.assertEqual(self.r.visual_count,0)
        self.pair(1,boot=2)
        self.assertFalse(self.r.snapshot()['state_valid'])

    def test_locked_start_and_capture_timed_stopped_fix(self):
        self.cfg.update(position_mode='rear_imu_displacement',straight_rear_to_bucket_m=.34,
                        rear_static_deadband_m_s2=.032)
        self.r=self.runtime()
        for k in range(1,26):
            self.pair(k)
        start=self.scene(100.5,1.)
        start['loaders'][0]['keypoints']=[
            dict(id=i,valid=True,ground_xy_m=[1.2,y]) for i,y in ((3,1.95),(4,2.05))]
        self.r.tick(start,101.,101.)
        ref=self.r.reference
        for k in range(26,76):
            self.pair(k,1.)
        np.testing.assert_allclose(self.r.backend.estimate().pivot_world_m,[1,2,0])
        with patch('time.monotonic',return_value=103.):
            self.r.observe_drive('tx',b'SET -100 0 0 0\n')
        for k in range(76,101):
            self.pair(k,1.)
        self.assertGreater(self.r.backend.estimate().pivot_world_m[0],1.4)
        def neutral(t):
            self.r.observe_drive('tx',b'STOP\n')
            with patch('time.monotonic',return_value=t):
                self.r.observe_drive('state',dict(state='ready',output_known=True,ack_axes=[0]*4,target=[0]*4))
        neutral(104.)
        def tick(now,capture,x):
            scene=self.scene(capture,x)
            scene['capture_monotonic_s']=capture
            self.r.tick(scene,now,now)
        for k in range(101,141):
            self.pair(k)
            tick(100+k*.04,103.99,8.)
        self.assertEqual(self.r.travel_state,'settling')
        self.assertEqual(self.r.visual_count,0)
        # Neutral outputs alone cannot distinguish coasting from a stopped car.
        self.assertGreater(self.r.backend.estimate().velocity_world_m_s[0], .9)
        for stamp in (105.2,105.2,105.3):
            tick(105.6,stamp,.6)
        self.assertEqual(self.r.visual_count,0)
        with patch('time.monotonic',return_value=105.6):
            self.r.observe_drive('tx',b'SET 100 0 0 0\n')
        tick(105.6,105.4,.6)
        self.assertEqual(self.r.visual_count,0)
        neutral(105.61)
        for k in range(141,181):
            self.pair(k)
            tick(100+k*.04,105.4,.6)
        for stamp in (106.4,106.7,107.05):
            tick(107.2,stamp,.6)
        np.testing.assert_allclose(self.r.backend.estimate().pivot_world_m,[.6,2,0])
        self.assertEqual(self.r.visual_count,1)
        self.assertIs(self.r.reference,ref)
        self.assertEqual(self.r.travel_state,'corrected')

    def start_travel(self):
        self.cfg.update(position_mode='rear_imu_displacement', straight_rear_to_bucket_m=.34,
                        rear_static_deadband_m_s2=.032)
        self.r = self.runtime()
        for k in range(1,26):
            self.pair(k)
        scene = self.scene(100.5,1.)
        scene['loaders'][0]['keypoints'] = [
            dict(id=i, valid=True, ground_xy_m=[1.2,y]) for i,y in ((3,1.95),(4,2.05))]
        self.r.tick(scene,101.,101.)
        with patch('time.monotonic',return_value=101.):
            self.r.observe_drive('tx', b'SET 156 0 0 0\n')

    def publish(self, now, capture, x):
        scene = self.scene(capture, x)
        scene['capture_monotonic_s'] = capture
        scene['loaders'][0]['frame_heading'] = dict(valid=True,front_heading_rad=2.,rear_heading_rad=-1.)
        self.r.tick(scene, now, now)

    def test_delayed_position_corrects_velocity_without_rewinding_vehicle(self):
        self.start_travel()
        for k in range(26,251):
            now = 100+k*.04
            self.pair(k, .25 if k<=50 else .04)
            if k%10 == 0:
                capture = now-.71
                elapsed = capture-101.
                x = 1. + (.125*elapsed**2 if elapsed<1 else .125+.25*(elapsed-1))
                self.publish(now,capture,x)
        estimate = self.r.backend.estimate()
        self.assertAlmostEqual(estimate.pivot_world_m[0], 3.125, delta=.045)
        self.assertAlmostEqual(estimate.velocity_world_m_s[0], .25, delta=.065)
        self.assertEqual(estimate.front_yaw_rad, 0.)
        self.assertEqual(estimate.rear_yaw_rad, 0.)
        self.assertFalse(self.r.fusion_detail['stationary'])
        before = self.r.visual_count
        self.publish(now,now-.71,-50.)  # duplicate
        self.publish(now,now-.72,8.)    # out of order
        self.publish(now,now-.5,50.)    # implausible outlier
        self.assertEqual(self.r.visual_count,before)
        np.testing.assert_array_equal(estimate.pivot_world_m,self.r.backend.estimate().pivot_world_m)

    def test_stalled_drive_and_vision_loss_recovery(self):
        self.start_travel()
        for k in range(26,301):
            now = 100+k*.04
            self.pair(k,.05)
            if k%10 == 0:
                self.publish(now,now-.71,1.)
        self.assertTrue(self.r.fusion_detail['stationary'])
        estimate = self.r.backend.estimate()
        self.assertLess(abs(estimate.pivot_world_m[0]-1), .035)
        self.assertLess(abs(estimate.velocity_world_m_s[0]), .05)
        seen = self.r.visual_count
        for k in range(301,414):
            self.pair(k,.05)
        now = 100+413*.04
        with patch('time.monotonic',return_value=now):
            status = self.r.snapshot()
            self.assertTrue(status['data_valid'])
            self.assertTrue(status['vision_position_stale'])
            self.publish(now,now-.71,1.)
            self.assertTrue(self.r.snapshot()['state_valid'])
        self.assertEqual(self.r.visual_count,seen+1)

    def test_on_plan_ignores_preclick_frames_and_restarts_each_round(self):
        self.cfg.update(position_mode='rear_imu_displacement',straight_rear_to_bucket_m=.34,rear_static_deadband_m_s2=.032)
        self.r=self.runtime()
        self.r.plan_requested=False
        for k in range(1,51):
            self.pair(k)
        frame=self.scene(100.5,1.)
        frame['loaders'][0]['keypoints']=[dict(id=i,valid=True,ground_xy_m=[1.2,y]) for i,y in ((3,1.95),(4,2.05))]
        self.r.tick(frame,102.,102.)
        self.assertIsNone(self.r.reference)
        self.assertEqual(self.r.lifecycle,'WAITING_PLAN')
        self.r.begin_plan(101.)
        self.r.tick(frame,102.,102.)
        self.assertIsNone(self.r.reference)
        frame['capture_epoch']=101.8
        self.r.tick(frame,102.,102.)
        self.assertIsNotNone(self.r.reference)
        self.r.begin_plan(102.)
        self.r.tick(frame,102.,102.)
        self.assertIsNone(self.r.reference)

    def test_auto_origin_retries_missing_tip_and_checks_stationarity_only_on_recovery(self):
        self.cfg.update(position_mode='rear_imu_displacement',straight_rear_to_bucket_m=.34,
                        rear_static_deadband_m_s2=.032)
        self.r=self.runtime()
        for k in range(1,26):
            self.pair(k, float(k % 2))
        for k in range(26,51):
            self.pair(k)
        scene=self.scene(101.8,1.)
        with self.assertRaisesRegex(ValueError,'铲斗'):
            self.r.tick(scene,102.,102.)
        self.assertIsNone(self.r.reference)
        scene=self.scene(101.9,1.)
        scene['loaders'][0]['keypoints']=[
            dict(id=i,valid=True,ground_xy_m=[1.2,y]) for i,y in ((3,1.95),(4,2.05))]
        self.r.tick(scene,102.,102.)
        origin=self.r.reference
        self.assertIsNotNone(origin)
        self.r.tick(self.scene(102.,9.),102.,102.)
        self.assertIs(self.r.reference,origin)
        self.save_heading(2)
        for k in range(51,76):
            self.pair(k,float(k % 2),boot=2)
        self.r.tick(self.scene(102.1,1.),103.,103.)
        self.r.tick(self.scene(102.5,1.),103.,103.)
        self.assertIsNone(self.r.reference)
        self.assertIn('静止的双 IMU',self.r.reason)

    def test_bent_start_uses_only_imu_for_angles_and_vision_for_points(self):
        self.cfg.update(position_mode='rear_imu_displacement',straight_rear_to_bucket_m=.34,
                        rear_static_deadband_m_s2=.032)
        self.r=self.runtime()
        for k in range(1,26):
            self.pair(k)
        scene=self.scene(100.5,1.)
        scene['loaders'][0]['frame_heading']={'valid':False}
        turn=np.deg2rad(30.)
        tip=np.array([1.,2.])+.2*np.array([np.cos(turn),np.sin(turn)])
        scene['loaders'][0]['keypoints']=[dict(id=i,valid=True,ground_xy_m=tip+dy)
                                         for i,dy in ((3,[0.,-.05]),(4,[0.,.05]))]
        self.save_heading(2)
        with self.assertRaisesRegex(ValueError,'启动编号'):
            self.r.tick(scene,101.,101.)
        with patch('time.monotonic',return_value=101.):
            self.assertTrue(self.r.snapshot()['data_valid'])
            self.assertFalse(self.r.snapshot()['state_valid'])
        self.save_heading(1,front=60.)
        self.r.tick(scene,101.,101.)
        with patch('time.monotonic',return_value=101.):
            pose=self.r.snapshot()
        self.assertAlmostEqual(pose['articulation_deg'],30.)
        np.testing.assert_allclose(pose['vehicle_state'],[1.,2.,turn,turn],atol=1e-9)
        np.testing.assert_allclose(pose['rear_xy_m'],[.86,2.],atol=1e-9)

    def test_common_imu_heading_error_at_visual_origin_and_stone_goal(self):
        from stone_task import StoneJob
        self.cfg.update(position_mode='rear_imu_displacement', straight_rear_to_bucket_m=.34,
                        rear_static_deadband_m_s2=.032)
        self.r = self.runtime()
        self.save_heading(1, front=50., rear=65.)  # Report 40/25 instead of 135/120 degrees.
        for k in range(1, 26):
            self.pair(k)
        pivot = np.array([.422, -.335])
        def forward(deg):
            return np.array([np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))])
        tip = pivot + .20 * forward(135)
        scene = self.scene(100.5, 0.)
        loader = scene['loaders'][0]
        loader['position']['ground_xy_m'] = pivot + .015 * forward(120)
        loader['keypoints'] = [dict(id=i, valid=True, ground_xy_m=tip+d*forward(225))
                               for i,d in ((3,-.04),(4,.04))]
        self.r.tick(scene, 101., 101.)
        with patch('time.monotonic', return_value=101.):
            pose = self.r.snapshot()
        state = np.array(pose['vehicle_state'])
        np.testing.assert_allclose(state, [*pivot, np.deg2rad(135), np.deg2rad(15)], atol=1e-9)
        stone = np.array([-.672,-.073])
        scene['stones'] = [dict(position=dict(valid=True,ground_xy_m=stone))]
        job = StoneJob(scene, loader, state, {}, pose['pivot_to_tip_m'])
        goal = job.pivot_goal(state)
        np.testing.assert_allclose(goal[:2]+.25*forward(np.rad2deg(goal[2])), stone)
        self.assertTrue(job.arrived(np.r_[goal,0.]))
