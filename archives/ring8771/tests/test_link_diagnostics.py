import json,math,time,unittest
import yaml
from core import Driver,ROOT,pose_from_measurements
from transport import DemoPort
from artic_nav.geometry import advance
from artic_nav.steering import SteeringFeedback
import test_live
SETTINGS=test_live.SETTINGS

class LinkAndLimitTests(unittest.TestCase):
    def test_measured_angle_above_nominal_limit_remains_available(self):
        for angle in (36.,41.,-41.):
            v,i=test_live.AdapterTests().inputs();i['articulation_deg']=angle
            state,*_=pose_from_measurements(v,i,100.1,50.1,SETTINGS)
            self.assertAlmostEqual(state[3],math.radians(angle))
        v,i=test_live.AdapterTests().inputs();i['articulation_deg']=float('nan')
        with self.assertRaises(ValueError):pose_from_measurements(v,i,100.1,50.1,SETTINGS)
    def test_forty_degree_limit_allows_inward_recovery_without_snapping(self):
        cfg=yaml.safe_load((ROOT/'config/navigation.yaml').read_text(encoding='utf-8'))
        self.assertEqual(cfg['geometry']['max_articulation_deg'],40.)
        for sign in (-1,1):
            angle=sign*math.radians(42);state=[0,0,0,angle]
            self.assertAlmostEqual(advance(state,0,0,.1,cfg['geometry'])[3],angle)
            self.assertAlmostEqual(advance(state,0,sign*.1,.1,cfg['geometry'])[3],angle)
            self.assertAlmostEqual(advance(state,0,-sign*.1,.1,cfg['geometry'])[3],angle-sign*.01)
            steering=SteeringFeedback(cfg);steering.rate=0.;steering.observation_time=1.
            self.assertEqual(steering.control(sign*.1,1.,angle),0.)
            self.assertNotEqual(steering.control(-sign*.1,1.1,angle),0.)
    def test_write_failure_retains_cause_and_transfer_diagnostics_after_close(self):
        class Broken(DemoPort):
            def write(self,data):
                if data==b'STATUS\n':raise TimeoutError('injected USB stall')
                return super().write(data)
        driver=Driver();driver.connect('IN_MEMORY',factory=Broken)
        try:
            end=time.monotonic()+2
            while time.monotonic()<end:
                driver.poll()
                if driver.state.get('state')=='disconnected' and driver.error:break
                time.sleep(.01)
            self.assertEqual(driver.state['state'],'disconnected')
            self.assertIn('injected USB stall',driver.state['reason'])
            self.assertFalse(driver.state['output_known'])
            event=next(x['value'] for x in driver.events if x['kind']=='io_error')
            self.assertEqual(event['frame'],'STATUS');self.assertGreaterEqual(event['elapsed_ms'],0)
            driver.worker.join(1);driver.connect('IN_MEMORY',factory=DemoPort)
            self.assertIsNone(driver.first_fault);self.assertIsNone(driver.error)
        finally:driver.close()

if __name__=='__main__':unittest.main()
