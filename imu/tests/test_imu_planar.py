"""Synthetic level-turn experiments; never a physical calibration or hardware test."""
from __future__ import annotations
from copy import deepcopy
import json,math
import tempfile
from unittest.mock import patch
from pathlib import Path
import unittest
from sweeper_hw.imu_geometry import euler_matrix,transpose,mv,wrap
from sweeper_hw.imu_planar import build_sequence_calibration,reanchor
from sweeper_hw.imu_state_estimator import ImuStateEstimator
from sweeper_hw.imu_session import ImuSession

ROOT=Path(__file__).resolve().parents[1]
BIAS=[.001,-.002,.003]
def configuration():return json.loads((ROOT/'configs/imu_phase1.json').read_text(encoding='utf-8'))
def sample(name,t,heading=90.,rate=0.,boot=77,raw_yaw=None,roll_extra=0.):
    roll,pitch,offset=(4.,60.,17.) if name=='front' else (180.,2.5,-13.)
    tilt=euler_matrix([math.radians(roll),math.radians(pitch),0.],'ZYX')
    up=mv(transpose(tilt),[0.,0.,-1.])
    return {'sensor':name,'sensor_id':'A10' if name=='front' else 'A3','boot_id':boot,
      'euler_deg':[roll+roll_extra,pitch,offset-heading if raw_yaw is None else raw_yaw],
      'quaternion':None,'accel_m_s2':[x*9.80665 for x in up],
      'gyro_rad_s':[b+x*rate for b,x in zip(BIAS,up)],
      'mcu_uart_rx_time_us':int((1000.+t)*1e6)%2**32,'host_received_monotonic_s':2000.+t+.25,
      'timestamp_utc':'2026-11-16T00:00:00+00:00','packet_valid':True,'crc_valid':True,'accepted':True,'simulated':True}
def experiment():
    rows=[]
    for i in range(136):
        for name,offset in [('front',0.),('rear',.6)]:
            t=i*1.2+offset;rate=0.
            if t<36:heading=90.
            elif t<42:heading=90.-(t-36)*15.;rate=-math.radians(15)
            elif t<78:heading=0.
            elif t<84:heading=-(t-78)*15.;rate=-math.radians(15)
            elif t<120:heading=-90.
            elif t<126:heading=-90.-(t-120)*15.;rate=-math.radians(15)
            else:heading=-180.
            rows.append(sample(name,t,heading,rate))
    return sorted(rows,key=lambda r:r['host_received_monotonic_s'])
def calibrated():
    config=configuration();return config,build_sequence_calibration(experiment(),config)

class PlanarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.config,cls.calibration=calibrated()
    def estimator(self):return ImuStateEstimator(deepcopy(self.config),deepcopy(self.calibration),allow_synthetic=True)
    def test_observable_projection_does_not_invent_full_mounting(self):
        c=self.calibration
        self.assertIsNone(c['front_imu']['mounting_transform']);self.assertIsNone(c['rear_imu']['mounting_transform'])
        self.assertAlmostEqual(c['front_imu']['gyro_bias'][1],BIAS[1])
        self.assertEqual(c['orientation_convention']['euler_order'],'ZYX')
        self.assertFalse(c['long_term_absolute_heading_valid'])
        self.assertGreater(abs(c['front_imu']['gyro_heading_axis_sensor'][0]),.8)
        self.assertGreater(c['rear_imu']['gyro_heading_axis_sensor'][2],.99)
    def test_delayed_common_time_alignment_and_nonzero_articulation(self):
        e=self.estimator()
        for n,t,h in [('front',200.,110.),('rear',200.6,90.),('front',201.2,110.)]:e.update(sample(n,t,h))
        s=e.snapshot(2201.5)
        self.assertTrue(s['state_valid'],s);self.assertAlmostEqual(math.degrees(s['articulation_angle']),20.,places=5)
        self.assertAlmostEqual(s['aligned_source_time_s'],1200.6)
        self.assertAlmostEqual(s['alignment_source_delay_s'],.6)
        self.assertGreater(s['time_sync_error_ms'],590)
    def test_fast_rotation_is_not_reported_as_a_valid_zero_joint_angle(self):
        e=self.estimator()
        e.update(sample('front',200.,90.));e.update(sample('rear',200.6,90.));e.update(sample('front',201.2,120.))
        s=e.snapshot(2201.5)
        self.assertFalse(s['state_valid']);self.assertIsNone(s['articulation_angle'])
        self.assertIsNotNone(s['articulation_angle_estimate'])
        self.assertEqual(s['reason'],'FAST_ROTATION_ALIGNMENT_UNCERTAIN')
    def test_warn_policy_accepts_fast_rotation_and_large_excursion_with_real_angle(self):
        e=self.estimator();e.calibration['runtime_policy']['fast_rotation_handling']='warn'
        e.update(sample('front',200.,90.,math.radians(40)))
        e.update(sample('rear',200.6,90.))
        e.update(sample('front',201.2,120.,math.radians(40)))
        s=e.snapshot(2201.5)
        self.assertTrue(s['state_valid'],s)
        self.assertAlmostEqual(math.degrees(s['articulation_angle']),15.,places=5)
        self.assertIn('FAST_ROTATION_ALIGNMENT_UNCERTAIN',s['warnings'])
        self.assertFalse(s['long_term_absolute_heading_valid'])
        self.assertFalse(e.snapshot(2210.)['state_valid'])
    def test_warn_policy_does_not_accept_missing_pair_or_large_alignment_gap(self):
        e=self.estimator();e.calibration['runtime_policy']['fast_rotation_handling']='warn'
        e.update(sample('front',200.,90.,math.radians(40)))
        self.assertFalse(e.snapshot(2200.3)['state_valid'])
        e.update(sample('rear',201.,90.))
        e.update(sample('front',202.,120.,math.radians(40)))
        s=e.snapshot(2202.3)
        self.assertFalse(s['state_valid']);self.assertEqual(s['reason'],'ALIGNMENT_GAP_TOO_LARGE')
    def test_boot_reanchor_and_stationary_validation(self):
        rows=[sample(n,300.+i*1.2+(.6 if n=='rear' else 0.),boot=78,raw_yaw=0.) for i in range(10) for n in ['front','rear']]
        c=reanchor(self.calibration,rows,0.,2312.)
        e=ImuStateEstimator(self.config,c,allow_synthetic=True)
        for n,t in [('front',312.),('rear',312.6),('front',313.2)]:e.update(sample(n,t,boot=78,raw_yaw=0.))
        s=e.snapshot(2313.5);self.assertTrue(s['state_valid'],s)
        self.assertAlmostEqual(s['front_yaw_world'],0.,places=5);self.assertAlmostEqual(s['articulation_angle'],0.,places=5)
        rows[-1]['gyro_rad_s']=[1.,0.,0.]
        with self.assertRaises(ValueError):reanchor(self.calibration,rows,90.,2312.)
    def test_changed_boot_and_large_tilt_stay_invalid(self):
        for mode in ['boot','tilt']:
            e=self.estimator();boot=78 if mode=='boot' else 77
            for n,t in [('front',200.),('rear',200.6),('front',201.2)]:e.update(sample(n,t,boot=boot,roll_extra=10 if mode=='tilt' and n=='rear' else 0))
            self.assertFalse(e.snapshot(2201.5)['state_valid'])
    def test_replay_cardinal_stops_and_synthetic_live_rejection(self):
        e=self.estimator();valid=[]
        for r in experiment():
            e.update(r);s=e.snapshot(r['host_received_monotonic_s'])
            if s['state_valid']:valid.append(s)
        self.assertGreater(len(valid),200)
        self.assertLess(max(abs(s['articulation_angle']) for s in valid),1e-5)
        live=ImuStateEstimator(self.config,self.calibration)
        self.assertIn('Synthetic',live.calibration_error)
    def test_mcu_wrap_alignment_keeps_common_clock(self):
        e=self.estimator()
        for n,t,raw in [('front',200.,2**32-800000),('rear',200.6,2**32-200000),('front',201.2,400000)]:
            r=sample(n,t);r['mcu_uart_rx_time_us']=raw;e.update(r)
        s=e.snapshot(2201.5);self.assertTrue(s['state_valid'],s)
        self.assertAlmostEqual(s['alignment_source_delay_s'],.6)
    def test_session_manual_reference_requires_confirmation_and_persists_with_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'config').mkdir();cp=root/'configuration.json';ap=root/'config/imu_calibration.json'
            cp.write_text(json.dumps(self.config));ap.write_text(json.dumps(self.calibration))
            s=ImuSession(root,config_path=cp,calibration_path=ap,log_root=root/'logs',simulation=True)
            try:
                for i in range(10):
                    for n,offset in [('front',0.),('rear',.6)]:
                        row=sample(n,300.+i*1.2+offset,boot=78,raw_yaw=0.);s.estimator.update(row);s.latest[n]=row
                s.current_boot=78
                with patch('sweeper_hw.imu_session.time.monotonic',return_value=2312.):
                    with self.assertRaises(ValueError):s.capture_manual_reference(0.,False)
                    s.capture_manual_reference(0.,True)
                saved=json.loads(ap.read_text());self.assertEqual(saved['front_imu']['boot_id'],78)
                self.assertEqual(saved['manual_reference']['front_world_heading_deg'],0.)
                self.assertEqual(len(list((root/'data/calibration').rglob('previous_imu_calibration.json'))),1)
                self.assertFalse(s.estimator.calibration_error)
            finally:s.close()

if __name__=='__main__':unittest.main()
