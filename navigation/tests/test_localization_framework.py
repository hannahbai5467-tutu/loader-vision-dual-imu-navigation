"""Offline framework tests; no real serial, GPIO, camera, motor or HTTP use."""
import json,math,struct,tempfile,unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from localization.contracts import ImuSample,AlignedImu,VisualObservation,WorldEstimate
from localization.imu_adapter import decode_radio,crc16,WIRE
from localization.time_alignment import SourceClock
from localization.mounts import SensorMount
from localization.initialization import build_reference
from localization.eskf import DualImuESKF
from localization.provider import WorldPositionProvider
from localization.history import ObservationHistory
from localization.cli import main


def sample(sensor='front',sequence=1,source_us=1000000,host=11.1,boot=1):
    return ImuSample(sensor,sequence,boot,source_us,host,(0.,0.,-9.80665),(0.,0.,.01),(0.,0.,.3))


def reference_inputs():
    samples=[AlignedImu(sample(n,k,int(t*1e6),10+t+.1),10+t,int(t*1e6),0)
             for n in ('front','rear') for k,t in [(1,1.),(2,2.)]]
    vision=VisualObservation(11.5,11.6,(2.,3.,0.),math.pi/2,math.pi/2,'1')
    return vision,samples


class FakeBackend:
    """Test-only stand-in; never imported by the deployed application."""
    def __init__(self):self.output=None;self.reference=None;self.events=[]
    def initialize(self,reference,calibration):self.reference=reference
    def predict(self,value):self.events.append(('imu',value))
    def correct_visual(self,value):self.events.append(('vision',value))
    def update_zero_velocity(self,t,evidence):self.events.append(('zupt',t,evidence))
    def estimate(self):return self.output


class TelemetryTests(unittest.TestCase):
    def packet(self):
        data=WIRE.pack(0xa6,0x11,9,1000000,3,9000,0,-18000,0,0,-1000,0,0,100,0)
        return data[:30]+struct.pack('<H',crc16(data[:30]))

    def test_wire_units_and_sensor_identity(self):
        p=decode_radio(self.packet(),11.1)
        self.assertEqual((p.sensor,p.sequence,p.boot_id),('front',9,3))
        self.assertAlmostEqual(p.accel_sensor_m_s2[2],-9.80665)
        self.assertAlmostEqual(p.gyro_sensor_rad_s[2],math.pi/180)
        self.assertAlmostEqual(p.euler_sensor_rad[0],math.pi/2)
        self.assertEqual(p.mcu_uart_rx_time_us,1000000)

    def test_crc_corruption_rejected(self):
        data=bytearray(self.packet());data[20]^=1
        with self.assertRaisesRegex(ValueError,'CRC'):decode_radio(bytes(data),11.1)

    def test_unknown_identity_and_invalid_timestamp_rejected(self):
        data=bytearray(self.packet());data[1]=0x13
        with self.assertRaises(ValueError):decode_radio(bytes(data),11.1)
        with self.assertRaises(ValueError):decode_radio(self.packet(),float('nan'))

    def test_offline_decoder_never_labels_data_position(self):
        with tempfile.TemporaryDirectory() as folder:
            src=Path(folder)/'input.jsonl';out=Path(folder)/'output.jsonl'
            src.write_text(json.dumps({'wire_hex':self.packet().hex(),'host_received_monotonic_s':11.1})+'\n')
            self.assertEqual(main(['--decode-jsonl',str(src),'--output',str(out)]),0)
            self.assertFalse(json.loads(out.read_text())['is_position_estimate'])
            with self.assertRaises(FileExistsError):main(['--decode-jsonl',str(src),'--output',str(out)])


class ClockTests(unittest.TestCase):
    def test_measured_mapping_and_independent_sensor_sequences(self):
        clock=SourceClock(10.)
        self.assertEqual(clock.align(sample()).time_host_s,11.)
        self.assertEqual(clock.align(sample('rear')).time_host_s,11.)
        self.assertEqual(clock.align(sample(sequence=3,source_us=1080000,host=11.2)).sequence_gap,1)

    def test_duplicate_and_reboot_not_integrated(self):
        clock=SourceClock(10.);clock.align(sample())
        with self.assertRaisesRegex(ValueError,'Duplicate'):clock.align(sample())
        with self.assertRaisesRegex(ValueError,'reboot'):clock.align(sample(boot=2))
        with self.assertRaisesRegex(ValueError,'realignment'):clock.align(sample(sequence=2))

    def test_source_time_wrap_with_two_streams(self):
        clock=SourceClock(10.)
        a=clock.align(sample(source_us=(1<<32)-10000,host=4305.1))
        b=clock.align(sample('rear',source_us=20000,host=4305.2))
        self.assertAlmostEqual(b.time_host_s-a.time_host_s,.03)
        c=clock.align(sample(sequence=2,source_us=30000,host=4305.3))
        self.assertAlmostEqual(c.time_host_s-b.time_host_s,.01)

    def test_unknown_offset_and_future_mapping_rejected(self):
        with self.assertRaises(ValueError):SourceClock(None)
        with self.assertRaises(ValueError):SourceClock(100).align(sample())


class ReferenceTests(unittest.TestCase):
    def test_visual_position_and_yaw_define_world_reference(self):
        v,s=reference_inputs();r=build_reference(v,s,True)
        self.assertEqual(r.pivot_world_m,(2.,3.,0.))
        self.assertAlmostEqual(r.heading_offsets_rad['front'],math.pi/2-.3)
        self.assertEqual(r.accel_static_reference_sensor_m_s2['rear'],(0.,0.,-9.80665))
        self.assertEqual(r.gyro_static_mean_sensor_rad_s['front'],(0.,0.,.01))

    def test_no_stationary_or_missing_heading_does_not_create_reference(self):
        v,s=reference_inputs()
        with self.assertRaises(ValueError):build_reference(v,s,False)
        with self.assertRaises(ValueError):build_reference(replace(v,rear_yaw_rad=None),s,True)
        with self.assertRaises(ValueError):build_reference(v,s[:2],True)

    def test_unsynchronized_reference_rejected(self):
        v,s=reference_inputs()
        with self.assertRaises(ValueError):build_reference(replace(v,capture_time_host_s=20),s,True)

    def test_mount_axes_require_measured_rotation(self):
        with self.assertRaises(ValueError):SensorMount(None,None)
        with self.assertRaises(ValueError):SensorMount([[1,0,0],[0,1,0],[0,0,-1]],[0,0,0])
        m=SensorMount([[0,-1,0],[1,0,0],[0,0,1]],[.1,0,0])
        np.testing.assert_allclose(m.rotate([1,0,0]),[0,1,0])

    def test_history_split_does_not_relabel_old_sample_as_current(self):
        _,s=reference_inputs();h=ObservationHistory();h.append(s[0]);h.append(s[1])
        before,after=h.split_at(11.5)
        self.assertEqual(before[0].time_host_s,11.)
        self.assertEqual(after[0].time_host_s,12.)
        with self.assertRaises(ValueError):h.split_at(13.)


class NavigationBridgeTests(unittest.TestCase):
    def existing(self):return np.array([0.,0.,.1,.2]),{'id':'same_loader'},{'heading_deg':1.,'heading_rate_deg_s':2.},{'heading_deg':2.,'heading_rate_deg_s':3.}

    def test_framework_keeps_original_result_and_does_not_stop(self):
        p=WorldPositionProvider();result=self.existing()
        self.assertIs(p.resolve(result,20.,{}),result)
        self.assertFalse(p.status()['backend_attached'])

    def test_future_backend_world_position_reaches_navigation(self):
        p=WorldPositionProvider();b=FakeBackend();p.attach_backend(b)
        v,s=reference_inputs();p.initialize(v,s,True,{})
        p.ingest_imu(s[-1]);p.ingest_visual(v);p.observe_stationary(12.,{'physical_stationary':True})
        b.output=WorldEstimate(12.,(4.,5.,0.),(0.,0.,0.),.6,.2,True)
        original=self.existing();result=p.resolve(original,12.1,{'sample_monotonic_s':12.})
        np.testing.assert_allclose(result[0],[4.,5.,.6,.4])
        self.assertIs(result[1],original[1]);self.assertEqual(original[2]['heading_deg'],1.)
        self.assertEqual(p.status()['navigation_position_source'],'visual_initialized_dual_imu_eskf')
        self.assertEqual([e[0] for e in b.events],['imu','vision','zupt'])

    def test_stale_or_invalid_estimate_is_not_silently_used(self):
        p=WorldPositionProvider();b=FakeBackend();p.attach_backend(b)
        v,s=reference_inputs();p.initialize(v,s,True,{})
        original=self.existing()
        for t,valid in [(11.,True),(13.,True),(12.,False)]:
            b.output=WorldEstimate(t,(4.,5.,0.),(0.,0.,0.),.6,.2,valid)
            self.assertIs(p.resolve(original,12.1,{'sample_monotonic_s':12.}),original)
            self.assertIsNotNone(p.status()['error'])

    def test_missing_calibration_cannot_claim_to_have_initialized(self):
        p=WorldPositionProvider();p.attach_backend(DualImuESKF());v,s=reference_inputs()
        with self.assertRaises(ValueError):p.initialize(v,s,True,{})
        self.assertFalse(p.status()['world_reference_initialized'])
        self.assertIsNone(DualImuESKF().estimate())


if __name__=='__main__':unittest.main()
