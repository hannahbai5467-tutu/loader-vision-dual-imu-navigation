"""Short alignment gaps stop motion and recover only through the existing guard."""
import time
import unittest
import numpy as np
import test_control_scheduling as fixtures


class AlignmentRecoveryTests(unittest.TestCase):
    setUp=fixtures.SchedulingTests.setUp
    tearDown=fixtures.SchedulingTests.tearDown
    wait_for=fixtures.SchedulingTests.wait_for
    start_slow=fixtures.SchedulingTests.start_slow

    def fail_alignment(self,reason):
        self.engine.imu.reason=reason;self.engine.imu.valid=False
        self.wait_for(lambda:self.engine.phase=='waiting_imu')
        self.wait_for(lambda:not self.port.armed)
        self.assertEqual(self.port.target,(0,0,0,0))

    def exercise_recovery(self,reason):
        self.start_slow();saved=self.engine.path;goal=self.engine.goal.copy()
        self.fail_alignment(reason);self.controller.release.set()
        time.sleep(.4)
        self.assertEqual(self.engine.phase,'waiting_imu')
        self.assertTrue(self.engine.resume_after_sensor)
        self.engine.imu.valid=True
        self.wait_for(lambda:self.engine.phase=='running',4)
        self.assertIs(self.engine.path,saved)
        np.testing.assert_array_equal(self.engine.goal,goal)
        self.wait_for(lambda:self.port.target[0]!=0,3)

    def test_waiting_for_brackets_recovers_same_task(self):
        self.exercise_recovery('WAITING_FOR_ALIGNMENT_BRACKETS')

    def test_alignment_gap_recovers_same_task(self):
        self.exercise_recovery('ALIGNMENT_GAP_TOO_LARGE')

    def test_alternating_alignment_errors_and_flicker_wait_for_stability(self):
        self.start_slow();self.fail_alignment('WAITING_FOR_ALIGNMENT_BRACKETS')
        self.controller.release.set()
        self.engine.imu.reason='ALIGNMENT_GAP_TOO_LARGE'
        time.sleep(.15);self.assertEqual(self.engine.phase,'waiting_imu')
        self.engine.imu.valid=True
        self.wait_for(lambda:self.engine.sensor_recovery_since is not None)
        self.engine.imu.valid=False
        self.wait_for(lambda:self.engine.sensor_recovery_since is None)
        self.assertFalse(self.port.armed)
        self.engine.imu.valid=True
        self.wait_for(lambda:self.engine.phase=='running',4)

    def test_manual_stop_cancels_alignment_recovery(self):
        self.start_slow();self.fail_alignment('WAITING_FOR_ALIGNMENT_BRACKETS')
        self.engine.stop('manual stop');self.controller.release.set();self.engine.imu.valid=True
        time.sleep(.6)
        self.assertEqual(self.engine.phase,'stopped')
        self.assertFalse(self.engine.resume_after_sensor);self.assertFalse(self.port.armed)

    def test_reference_fault_during_alignment_wait_does_not_resume(self):
        self.start_slow();self.fail_alignment('ALIGNMENT_GAP_TOO_LARGE')
        self.controller.release.set();self.engine.imu.reason='MCU boot differs from manual calibration; re-anchor physically'
        self.wait_for(lambda:self.engine.phase=='fault')
        self.engine.imu.valid=True;time.sleep(.4)
        self.assertEqual(self.engine.phase,'fault');self.assertFalse(self.port.armed)
        self.assertFalse(self.engine.resume_after_sensor)
