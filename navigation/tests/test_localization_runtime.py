import copy
import json
import tempfile
import unittest
from pathlib import Path
from localization.raw_stream import PacketBroker,RawBatchClient
from localization.imu_adapter import WIRE,crc16
from localization.runtime import LocalizationRuntime,visual_observation,FusedImuView
from localization.contracts import ImuSample
from test_eskf_math import calibration

def wire(seq,sensor=1):
    raw=WIRE.pack(0xa6,0x10|sensor,seq,seq*40000,1,*([0]*3+[0,0,1000]+[0]*3),0)
    return raw[:30]+crc16(raw[:30]).to_bytes(2,'little')

class RawTests(unittest.TestCase):
    def test_all_50_packets_delivered_once_even_when_polled_slowly(self):
        b=PacketBroker();rows=[];c=RawBatchClient('unused',rows.append,self.fail,0.)
        for k in range(1,26):
            for sensor in (1,2):b.publish(wire(k,sensor),10+k*.04)
        batch=b.batch();c.consume(batch);c.consume(batch)
        self.assertEqual(len(rows),50)
        self.assertEqual(sum(s.sensor=='front' for s in rows),25)
        self.assertEqual(c.cursor,50)

    def test_overflow_and_session_change_are_reported(self):
        b=PacketBroker(3);errors=[];rows=[];c=RawBatchClient('',rows.append,errors.append,0.)
        for k in range(1,6):b.publish(wire(k),10+k)
        c.consume(b.batch());self.assertEqual(len(rows),3);self.assertIn('overflow',errors[0])
        c.consume(PacketBroker().batch());self.assertIn('session',errors[-1])

    def test_crc_rejected_and_clock_offset_explicit(self):
        b=PacketBroker();self.assertFalse(b.publish(bytes(32),10.));self.assertEqual(b.bad_packets,1)
        with self.assertRaises(ValueError):RawBatchClient('',lambda _:None,lambda _:None,None)

class RuntimeTests(unittest.TestCase):
    def scene(self,t=10.1):
        return dict(status='running',world_units='m',capture_epoch=t,loaders=[dict(position=dict(valid=True,ground_xy_m=[1.015,2.]),
            frame_heading=dict(valid=True,front_heading_rad=0.,rear_heading_rad=0.))])

    def build(self,folder,enabled=True):
        c=calibration();c.update(enabled=enabled,reference_window_s=.2,
            mcu_to_host_clock_mapping={'offset_s':10.},raw_source={'url':'http://127.0.0.1:1/api/raw','receiver_to_local_offset_s':0.})
        p=Path(folder)/'config.json';p.write_text(json.dumps(c));return LocalizationRuntime(p,None,
            dict(marker_offset_m=.015,imu_max_age_s=2.5,vision_max_age_s=1.2))

    def test_init_fused_fallback_recovery_without_motion_api(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.build(d);r.request_reference(True)
            for k in range(1,6):
                for name in ('front','rear'):
                    r.receive(ImuSample(name,k,1,k*40000,10.01+k*.04,(0.,0.,9.80665),(0.,0.,0.),(0.,0.,0.)))
            r.tick(self.scene(),10.21,10.21)
            self.assertEqual(r.lifecycle,'FUSED');self.assertIsNotNone(r.reference)
            self.assertAlmostEqual(r.backend.estimate().pivot_world_m[0],1.)
            attitude=r.attitude_snapshot(10.21)
            self.assertTrue(attitude['state_valid']);self.assertEqual(attitude['data_origin'],'live_spi_eskf')
            self.assertAlmostEqual(attitude['sample_monotonic_s'],10.2)
            self.assertAlmostEqual(attitude['channels']['front']['heading_rate_deg_s'],0.)
            self.assertIsNone(r.attitude_snapshot(20.))
            r.tick({'status':'stopped'},10.3,10.3);self.assertEqual(r.lifecycle,'INERTIAL_PREDICTION')
            r.tick(self.scene(10.2),10.3,10.3);self.assertEqual(r.lifecycle,'FUSED')
            r.discontinuity('reboot');self.assertIsNone(r.reference);self.assertIsNone(r.clock)
            self.assertEqual(r.lifecycle,'WAITING_REFERENCE');r.close()

    def test_disabled_is_explicit_and_existing_pose_passes_through(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.build(d,False);old=object();self.assertIs(r.resolve(old,10.,{}),old)
            self.assertEqual(r.status()['lifecycle'],'WAITING_CONFIG');r.close()

    def test_no_fake_imu_heading_in_visual_reference(self):
        v=self.scene();v['loaders'][0]['frame_heading']['valid']=False
        with self.assertRaises(ValueError):visual_observation(v,.015,10.2,10.2)

    def test_fused_view_keeps_legacy_when_not_ready_and_supplies_raw_when_ready(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            r=self.build(d);legacy=SimpleNamespace(snapshot=lambda:{'legacy':True})
            view=FusedImuView(legacy,r)
            self.assertEqual(view.snapshot(),{'legacy':True})
            r.request_reference(True)
            for k in range(1,6):
                for name in ('front','rear'):
                    r.receive(ImuSample(name,k,1,k*40000,10.01+k*.04,(0.,0.,9.80665),(0.,0.,0.),(0.,0.,0.)))
            r.tick(self.scene(),10.21,10.21)
            with patch('localization.runtime.time.monotonic',return_value=10.21):
                self.assertEqual(view.snapshot()['data_origin'],'live_spi_eskf')
            with patch('localization.runtime.time.monotonic',return_value=20.):
                self.assertEqual(view.snapshot(),{'legacy':True})
            r.close()

if __name__=='__main__':unittest.main()
