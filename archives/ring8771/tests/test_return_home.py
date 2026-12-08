import threading,time,unittest
from types import SimpleNamespace
import numpy as np
from mission import MissionRuntime,WorkStateMachine

class ReturnTests(unittest.TestCase):
    def runtime(self):
        r=MissionRuntime.__new__(MissionRuntime);r.fsm=WorkStateMachine();r.fsm.transition('NAVIGATE_STONE')
        r.active=True;r.authorized=False;r.waiting_plan=False;r.reason=None;r.home=None;r.initial_pose=None
        r.job=SimpleNamespace(work_step='high_load',stage='done',started=False,pulses=0)
        e=SimpleNamespace(lock=threading.RLock(),phase='planned',reason='',lease=time.monotonic(),
            pose=np.array([.3,-.2,.7,.1]),calls=[],vision=SimpleNamespace(snapshot=lambda:{'capture_epoch':10.}))
        e.current=lambda:e.pose
        def start():e.calls.append('start');e.phase='running';e.pose=np.array([.9,.8,1.2,0.])
        def goal(g,region=None):self.assertAlmostEqual(region.radius,.4);e.calls.append(np.array(g));e.phase='planned';e.stone_job=None
        e.start=start;e.set_goal=goal;e.stone_event=lambda *a,**kw:None
        e.stone_step=lambda *args:(setattr(r.job,'work_step',args[0]),setattr(e,'phase','work_wait'))
        e.prepare_stone_task=lambda:setattr(e,'stone_job',r.job)
        r.engine=e;return r
    def test_capture_before_first_motion_no_marker_offset(self):
        r=self.runtime();r.start()
        np.testing.assert_allclose(r.home,[.3,-.2,.7]);np.testing.assert_allclose(r.initial_pose,[.3,-.2,.7,.1])
        self.assertTrue(r.authorized)
    def test_failed_start_does_not_commit_reference(self):
        r=self.runtime()
        def fail():raise ValueError('not ready')
        r.engine.start=fail
        with self.assertRaises(ValueError):r.start()
        self.assertIsNone(r.home);self.assertFalse(r.authorized)
    def test_direct_return_uses_planner_and_keeps_initial_goal_on_resume(self):
        r=self.runtime();r.start();home=r.home.copy();r.engine.phase='arrived';r.tick()
        self.assertEqual(r.fsm.state,'RETURN_HOME');np.testing.assert_array_equal(r.engine.calls[-1],home)
        r.tick();np.testing.assert_array_equal(r.home,home)
        r.engine.phase='arrived';r.tick();self.assertEqual(r.fsm.state,'HIGH_UNLOAD')
        self.assertEqual(r.job.work_step,'high_unload')
        r.job.stage='done';r.engine.phase='arrived';r.tick();self.assertEqual(r.fsm.state,'DONE')
        self.assertNotIn('REVERSE_EXIT',WorkStateMachine.STAGES)
    def test_new_task_clears_reference_and_samples_new_start(self):
        r=self.runtime();r.start();r.prepare();self.assertIsNone(r.home)
        r.engine.pose=np.array([.1,.2,-.5,0]);r.start();np.testing.assert_allclose(r.home,[.1,.2,-.5])
    def test_cancel_never_auto_resumes(self):
        r=self.runtime();r.start();r.cancel('manual');r.engine.phase='arrived';r.tick()
        self.assertEqual(r.fsm.state,'CANCELLED')

if __name__=='__main__':unittest.main()
