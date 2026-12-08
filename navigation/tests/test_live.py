"""Software-only tests. No USB camera, IMU or real actuator is opened."""
import json,math,tempfile,time,unittest
from pathlib import Path
import numpy as np
from core import pose_from_measurements,axes_from_command,inside_polygon,Driver,Engine,ROOT
from transport import DemoPort

SETTINGS=json.loads((ROOT/'config/live.json').read_text(encoding='utf-8'))
class Feed:
    def snapshot(self):return {'state_valid':False,'reason':'software_test'}

class AdapterTests(unittest.TestCase):
    def inputs(self):
        return {'status':'running','source':'0','world_units':'m','capture_epoch':100.,
                'loaders':[{'position':{'valid':True,'ground_xy_m':[.015,0.]}}]}, {
                'state_valid':True,'sample_monotonic_s':50.,'articulation_deg':0.,
                'channels':{n:{'heading_deg':0.,'heading_rate_deg_s':0.} for n in ('front','rear')}}
    def test_reference_point_conversion(self):
        v,i=self.inputs();state,*_=pose_from_measurements(v,i,100.1,50.1,SETTINGS)
        np.testing.assert_allclose(state,[0,0,0,0],atol=1e-10)
    def test_stale_invalid_rejected_multiple_selected(self):
        v,i=self.inputs()
        with self.assertRaises(ValueError):pose_from_measurements(v,i,103.,50.,SETTINGS)
        with self.assertRaises(ValueError):pose_from_measurements(v,i,100.,53.,SETTINGS)
        i['channels']['front']['heading_rate_deg_s']=None
        with self.assertRaises(ValueError):pose_from_measurements(v,i,100.,50.,SETTINGS)
        v,i=self.inputs();v['loaders']*=2
        self.assertIsNotNone(pose_from_measurements(v,i,100.,50.,SETTINGS))
    def test_command_mapping_signs_limits_and_neutral_work_devices(self):
        self.assertEqual(axes_from_command([1,1],SETTINGS),(375,-374,0,0))
        self.assertEqual(axes_from_command([-1,-1],SETTINGS),(-235,235,0,0))
        self.assertEqual(axes_from_command([0,0],SETTINGS),(0,0,0,0))
        with self.assertRaises(ValueError):axes_from_command([float('nan'),0],SETTINGS)
    def test_field_polygon_checks_complete_footprint(self):
        self.assertTrue(inside_polygon([[0,0],[.2,.2]],SETTINGS['field_polygon_m']))
        self.assertFalse(inside_polygon([[.99,0]],SETTINGS['field_polygon_m']))

class IntegrationTests(unittest.TestCase):
    def test_stop_cancels_pending_automatic_replan(self):
        from unittest.mock import patch
        import threading
        with tempfile.TemporaryDirectory() as folder:
            engine=Engine(Feed(),Feed(),SETTINGS,Path(folder)/'run')
            entered=threading.Event();release=threading.Event()
            try:
                engine.set_goal([0.,.3,math.pi/2]);deadline=time.monotonic()+15
                while engine.phase=='planning' and time.monotonic()<deadline:time.sleep(.05)
                self.assertEqual(engine.phase,'planned',engine.reason);saved=engine.path.copy();engine.start()
                def blocked_plan(*args,**kwargs):
                    entered.set();release.wait(2);return saved
                with patch('core.HybridAStar.plan',side_effect=blocked_plan):
                    engine.request_replan(engine.sim.copy(),engine.epoch)
                    self.assertTrue(entered.wait(1));self.assertEqual(engine.phase,'replanning')
                    engine.stop('测试取消');release.set();time.sleep(.15)
                self.assertEqual(engine.phase,'stopped');self.assertEqual(engine.reason,'测试取消')
                self.assertEqual(engine.command,[0.,0.]);self.assertIsNone(engine.driver.worker)
            finally:release.set();engine.close()
    def test_real_goal_without_measurements_fails_without_opening_serial(self):
        with tempfile.TemporaryDirectory() as folder:
            engine=Engine(Feed(),Feed(),SETTINGS,Path(folder)/'run')
            try:
                engine.select_mode('real')
                with self.assertRaises(ValueError):engine.set_goal([0.,.3,math.pi/2])
                self.assertEqual(engine.phase,'failed');self.assertIsNone(engine.path)
                self.assertIsNone(engine.driver.worker)
            finally:engine.close()
    def test_page_heartbeat_loss_cancels_running_task(self):
        with tempfile.TemporaryDirectory() as folder:
            engine=Engine(Feed(),Feed(),SETTINGS,Path(folder)/'run')
            try:
                engine.set_goal([0.,.3,math.pi/2]);deadline=time.monotonic()+15
                while engine.phase=='planning' and time.monotonic()<deadline:time.sleep(.05)
                self.assertEqual(engine.phase,'planned',engine.reason);engine.start()
                deadline=time.monotonic()+3
                while engine.phase=='running' and time.monotonic()<deadline:time.sleep(.05)
                self.assertEqual(engine.phase,'fault');self.assertTrue('心跳' in engine.reason or '页面失联' in engine.reason,engine.reason)
                self.assertEqual(engine.command,[0.,0.]);self.assertEqual(engine.axes,(0,0,0,0))
            finally:engine.close()
    def test_existing_protocol_handshake_arm_motion_stop_using_emulator(self):
        driver=Driver();port=DemoPort();driver.connect('SYNTHETIC',factory=lambda:port)
        def wait(state):
            end=time.monotonic()+2
            while time.monotonic()<end:
                driver.poll();driver.worker.update()
                if driver.state.get('state')==state:return
                time.sleep(.02)
            self.fail(str(driver.state))
        try:
            wait('ready');self.assertFalse(port.armed)
            driver.worker.request('arm');wait('armed')
            for _ in range(8):driver.worker.update((156,-100,0,0));driver.poll();time.sleep(.025)
            self.assertIn(b'SET 156 -100 0 0\n',port.history)
            driver.zero(disarm=True);wait('ready');self.assertFalse(port.armed)
        finally:driver.close()
    def test_simulated_navigation_and_page_heartbeat_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            engine=Engine(Feed(),Feed(),SETTINGS,Path(folder)/'run')
            try:
                engine.set_goal([0.,.18,math.pi/2]);end=time.monotonic()+15
                while engine.phase=='planning' and time.monotonic()<end:time.sleep(.05)
                self.assertEqual(engine.phase,'planned',engine.reason);engine.start()
                initial=engine.sim.copy();end=time.monotonic()+12
                while time.monotonic()<end and engine.phase=='running':engine.pulse();time.sleep(.1)
                self.assertGreater(np.linalg.norm(engine.sim[:2]-initial[:2]),.08,engine.reason)
                self.assertIsNone(engine.driver.worker)
                # New goal/start, then deliberately no pulse: no automatic resume.
                # Keep enough remaining distance that arrival cannot precede
                # the 0.8s heartbeat timeout at the fixed travel speed.
                engine.set_goal([0.,.70,math.pi/2]);end=time.monotonic()+10
                while engine.phase=='planning' and time.monotonic()<end:time.sleep(.05)
                self.assertEqual(engine.phase,'planned',engine.reason);engine.start();time.sleep(1.3)
                self.assertEqual(engine.phase,'fault');self.assertEqual(engine.command,[0.,0.])
            finally:engine.close()

if __name__=='__main__':unittest.main()
