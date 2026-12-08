import sys
from pathlib import Path
import time
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from protocol import Session, ZERO, set_frame, target_code, target_voltage
from transport import DemoPort, SerialWorker

READY='DISARMED OUTPUT=WRITTEN CODE=1986,1986,1986,1986 I2C_ERR=0\r\n'

def ready():
    s=Session(0)
    assert s.drain()==[b'STOP\n']
    s.feed(b'OK STOP\r\n',.01)
    assert s.drain()==[b'STATUS\n']
    s.feed(READY.encode(),.02)
    assert s.state=='ready'
    return s

def armed():
    s=ready()
    assert s.arm(.1)
    assert s.drain()==[b'ARM\n']
    s.feed(b'OK ARM\r\n',.11)
    assert s.drain()==[b'SET 0 0 0 0\n']
    s.feed(b'OK SET\r\n',.12)
    return s

class ProtocolTests(unittest.TestCase):
    def test_voltage_endpoints_and_directions(self):
        self.assertEqual([target_code(i,0) for i in range(4)],[1986]*4)
        self.assertEqual([target_code(i,1000) for i in range(4)],[0,4095,4095,0])
        self.assertEqual([target_code(i,-1000) for i in range(4)],[4095,0,0,4095])
        self.assertAlmostEqual(target_voltage(0,0),1.600048828125)
        self.assertLess(target_voltage(1,1000),3.3)

    def test_mapping_entire_range(self):
        for axis in range(4):
            values=[target_code(axis,v) for v in range(-1000,1001)]
            self.assertTrue(all(0<=v<=4095 for v in values))
            self.assertEqual(values,sorted(values,reverse=axis in (0,3)))

    def test_reject_invalid_before_any_serial_write(self):
        for bad in [(1001,0,0,0),(0,0,0),('0',0,0,0),(1.5,0,0,0),(True,0,0,0)]:
            with self.assertRaises(ValueError): set_frame(bad)
        self.assertEqual(set_frame((10,-20,30,-40)),b'SET 10 -20 30 -40\n')

    def test_connect_never_auto_arms(self):
        s=ready()
        s.update_target((1000,1000,1000,1000))
        s.tick(.5)
        self.assertEqual(s.drain(),[])
        self.assertEqual(s.state,'ready')

    def test_handshake_requires_actual_neutral(self):
        s=Session(0); s.drain()
        s.feed(b'OK STOP\r\n',.01); s.drain()
        s.feed(READY.replace('1986,1986','0,1986',1).encode(),.02)
        self.assertEqual(s.state,'stopping')
        self.assertEqual(s.drain(),[b'STOP\n'])

    def test_arm_waits_ack_and_discards_old_target(self):
        s=ready(); s.update_target((900,800,700,600))
        self.assertTrue(s.arm(.1))
        self.assertEqual(s.target,ZERO)
        self.assertEqual(s.drain(),[b'ARM\n'])
        s.tick(.2); self.assertEqual(s.drain(),[])
        s.feed(b'OK ARM\r\n',.21)
        self.assertEqual(s.drain(),[b'SET 0 0 0 0\n'])

    def test_four_axes_ack_matches_snapshot(self):
        s=armed(); s.update_target((123,-234,345,-456)); s.tick(.2)
        self.assertEqual(s.drain(),[b'SET 123 -234 345 -456\n'])
        s.update_target(ZERO)
        s.feed(b'OK SET\r\n',.21)
        self.assertEqual(s.ack_axes,(123,-234,345,-456))
        self.assertEqual(s.ack_codes,tuple(target_code(i,v) for i,v in enumerate(s.ack_axes)))

    def test_stop_clears_unsent_movement(self):
        s=armed(); s.update_target((1000,0,0,0)); s.tick(.2)
        s.stop(.21)
        self.assertEqual(s.drain(),[b'STOP\n'])
        self.assertEqual(len(s.pending),0)
        s.feed(b'OK SET\r\n',.22)
        self.assertEqual(s.state,'stopping')

    def test_ack_timeout_disarms_and_does_not_replay(self):
        s=armed(); s.update_target((1000,0,0,0)); s.tick(.2); s.drain()
        s.tick(.51)
        self.assertEqual(s.state,'stopping')
        self.assertEqual(s.drain(),[b'STOP\n'])
        s.feed(b'OK STOP\r\n',.52); self.assertEqual(s.drain(),[b'STATUS\n'])
        s.feed(READY.encode(),.53)
        self.assertEqual(s.state,'ready')
        s.tick(.7); self.assertEqual(s.drain(),[])

    def test_ui_freeze_stops_independent_of_tk(self):
        s=armed(); s.tick(.2,ui_fresh=False)
        self.assertEqual(s.drain(),[b'STOP\n'])
        self.assertEqual(s.target,ZERO)

    def test_mcu_timeout_and_dac_error(self):
        for line in (b'STOP TIMEOUT\r\n',b'ERR DAC\r\n',b'ERR NOT_ARMED\r\n'):
            s=armed(); s.feed(line,.2)
            self.assertEqual(s.state,'stopping')
            self.assertEqual(s.target,ZERO)
            self.assertEqual(s.drain(),[b'STOP\n'])
        self.assertFalse(s.arm(.3))

    def test_partial_reads_and_fault_status(self):
        s=Session(0); s.drain()
        for b in b'OK STOP\r\n': s.feed(bytes([b]),.01)
        self.assertEqual(s.drain(),[b'STATUS\n'])
        s.feed(b'FAULT OUTPUT=UNKNOWN TARGET_CODE=1986,1986,1986,1986 I2C_ERR=3\r\n',.02)
        self.assertEqual(s.state,'fault'); self.assertFalse(s.output_known)
        s.tick(1.1); self.assertEqual(s.drain(),[b'STATUS\n'])
        s.feed(READY.encode(),1.12)
        self.assertEqual(s.state,'ready'); self.assertEqual(s.target,ZERO)

    def test_invalid_periods(self):
        s=ready()
        for bad in [0,19,201,500,True,50.5]:
            with self.assertRaises(ValueError): s.configure(True,bad)

    def test_single_frame_mode_never_sends_heartbeat(self):
        s=armed(); s.configure(False,50); s.update_target((100,0,0,0))
        s.tick(.2); self.assertEqual(s.drain(),[])
        self.assertTrue(s.once(.21)); self.assertEqual(s.drain(),[b'SET 100 0 0 0\n'])
        s.feed(b'OK SET\r\n',.22); s.tick(.3); self.assertEqual(s.drain(),[])

class WorkerTests(unittest.TestCase):
    def drain(self,worker):
        out=[]
        while not worker.messages.empty(): out.append(worker.messages.get_nowait())
        return out

    def until(self,worker,predicate,limit=2):
        end=time.monotonic()+limit
        while time.monotonic()<end:
            worker.update()
            for event in self.drain(worker):
                if predicate(event): return event
            time.sleep(.01)
        self.fail('worker event timed out')

    def test_worker_demo_end_to_end_and_close_stop(self):
        demo=DemoPort()
        worker=SerialWorker('TEST-FAKE',factory=lambda:demo)
        worker.start()
        try:
            self.until(worker,lambda e:e[0]=='state' and e[1]['state']=='ready')
            self.assertFalse(any(x.startswith(b'ARM') for x in demo.history))
            worker.request('arm')
            self.until(worker,lambda e:e[0]=='state' and e[1]['state']=='armed')
            worker.update(target=(123,-234,345,-456))
            self.until(worker,lambda e:e[0]=='state' and e[1]['ack_axes']==(123,-234,345,-456))
            worker.request('stop')
            self.until(worker,lambda e:e[0]=='state' and e[1]['state']=='ready')
            self.assertFalse(demo.armed)
        finally:
            worker.shutdown(); worker.join(1)
        self.assertFalse(worker.is_alive()); self.assertFalse(demo.is_open)
        self.assertEqual(demo.history[-1],b'STOP\n')

    def test_worker_detects_short_serial_write(self):
        class ShortPort(DemoPort):
            def write(self,data): return len(data)-1
        worker=SerialWorker('NO-HARDWARE',factory=ShortPort)
        worker.start(); worker.join(1)
        events=self.drain(worker)
        self.assertTrue(any(k=='error' for k,v in events))
        self.assertFalse(worker.is_alive())

    def test_demo_watchdog(self):
        now=[0.0]; demo=DemoPort(lambda:now[0])
        demo.write(b'ARM\nSET 1000 0 0 0\n')
        demo.read(demo.in_waiting)
        now[0]=.5
        self.assertIn(b'STOP TIMEOUT',demo.read(demo.in_waiting))
        self.assertFalse(demo.armed); self.assertEqual(demo.target,ZERO)

if __name__=='__main__': unittest.main(verbosity=2)
