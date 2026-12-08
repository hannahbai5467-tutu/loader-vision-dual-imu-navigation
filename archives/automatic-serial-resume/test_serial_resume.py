import json
import time
import unittest

from serial import SerialTimeoutException
import test_control_scheduling as scheduling
import test_stone_task as stone
from transport import DemoPort
from artic_nav.goal_region import StoneRegion


class SerialResumeTests(unittest.TestCase):
    setUp = scheduling.SchedulingTests.setUp
    tearDown = scheduling.SchedulingTests.tearDown
    wait_for = scheduling.SchedulingTests.wait_for
    scene = stone.StoneWorkflowTests.scene

    def start_insert(self):
        e = self.engine
        job = self.scene('low_unload')
        job.region = StoneRegion(job.center, e.polygon, e.cfg['geometry'])
        job.check_scoop_on_arrival = job.started = True
        with e.lock:
            e.begin_stone_work(e.current())
            job.work_step = 'forward'
            self.assertEqual(job.insert_duration, 2.)
        original = e.imu.snapshot
        def bent():
            value = original()
            value['articulation_deg'] = 6.
            value['channels']['rear']['heading_deg'] = -6.
            return value
        e.imu.snapshot = bent
        return job

    def fail_write(self, exc):
        old = self.port
        new = DemoPort()
        original = old.write
        def inject(data):
            if data.startswith(b'SET ') and data.split()[1] != b'0':
                raise exc
            return original(data)
        self.engine.driver.worker.factory = lambda: new
        old.write = inject
        return new

    def test_resumes_second_leg_after_new_stop_handshake(self):
        job = self.start_insert()
        self.wait_for(lambda: job.forward_elapsed > 1.1 and self.port.target[1] != 0, 4.)
        new = self.fail_write(SerialTimeoutException('Write timeout'))
        self.wait_for(lambda: job.work_step == 'high_load', 5.)
        self.assertAlmostEqual(job.forward_elapsed, 2., places=6)
        self.assertEqual(new.history[0], b'STOP\n')
        self.assertLess(new.history.index(b'STATUS\n'), new.history.index(b'ARM\n'))
        self.assertTrue(any(f.startswith(b'SET ') and int(f.split()[1]) and int(f.split()[2])
                            for f in new.history))
        records = [json.loads(l) for l in (self.engine.output/'navigation.jsonl').read_text().splitlines()]
        self.assertEqual([r['leg'] for r in records if r.get('event')=='insert_leg_started'],
                         ['hold_angle','recenter'])
        self.assertTrue(any(r.get('event')=='serial_write_recovered' for r in records))

    def test_user_stop_while_reconnecting(self):
        job = self.start_insert()
        self.wait_for(lambda:job.forward_elapsed>.1, 3.)
        new = self.fail_write(SerialTimeoutException('Write timeout'))
        self.wait_for(lambda:self.engine.phase=='waiting_controller')
        self.engine.stop('user stop')
        time.sleep(.45)
        self.assertEqual(self.engine.phase, 'stopped')
        self.assertNotIn(b'ARM\n', new.history)

    def test_other_serial_error_stays_faulted(self):
        job = self.start_insert()
        self.wait_for(lambda:job.forward_elapsed>.1, 3.)
        new = self.fail_write(OSError('USB removed'))
        self.wait_for(lambda:self.engine.phase=='fault')
        self.assertFalse(new.history)

    def test_navigation_resumes_at_original_goal(self):
        scheduling.SchedulingTests.start_slow(self)
        self.controller.release.set()
        self.wait_for(lambda: self.port.target[0] != 0)
        goal = tuple(self.engine.goal)
        new = self.fail_write(SerialTimeoutException('Write timeout'))
        self.wait_for(lambda:self.engine.driver.worker.port is new and self.engine.phase=='running', 5.)
        self.assertEqual(tuple(self.engine.goal), goal)
        self.assertEqual(new.history[0], b'STOP\n')
        self.assertLess(new.history.index(b'STATUS\n'), new.history.index(b'ARM\n'))
