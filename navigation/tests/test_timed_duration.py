"""Exercise the production seven-second interval with in-memory hardware only."""
import time
import unittest
import numpy as np
import test_stone_task as workflow


class SevenSecondWorkTest(unittest.TestCase):
    setUp=workflow.StoneWorkflowTests.setUp
    tearDown=workflow.StoneWorkflowTests.tearDown
    wait_for=workflow.StoneWorkflowTests.wait_for
    scene=workflow.StoneWorkflowTests.scene

    def test_both_axes_remain_active_until_seven_seconds_then_neutral(self):
        job=self.scene(None)
        job.cfg['work_signal_seconds']=7.
        with self.engine.lock:
            job.started=True
            self.engine.begin_stone_work(np.zeros(4))
            self.engine.stone_step('high_unload',np.zeros(4),time.monotonic(),0.)
        self.wait_for(lambda:all(self.engine.axes[2:]))
        self.wait_for(lambda:job.work_signal_elapsed>=6.5,8)
        self.assertLess(job.work_signal_elapsed,7.)
        self.assertTrue(all(self.engine.axes[2:]))
        self.assertEqual(job.stage,'work')
        self.wait_for(lambda:job.stage=='done',2)
        self.assertEqual(job.work_signal_elapsed,7.)
        self.wait_for(lambda:not self.port.armed)
        self.assertEqual(self.port.target,(0,0,0,0))
        self.assertIsNone(job.last_posture)
