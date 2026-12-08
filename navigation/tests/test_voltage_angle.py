"""Pure command/IMU tests: no hardware is opened."""
import json,math,unittest
import numpy as np
import yaml
from core import ROOT,axes_from_command,pose_from_measurements,VisionPositionUnavailable,VisionPositionAmbiguous
from protocol import target_voltage
from artic_nav.steering import SteeringFeedback
from artic_nav.controller import MPC

SETTINGS=json.loads((ROOT/'config/live.json').read_text(encoding='utf-8'))
CFG=yaml.safe_load((ROOT/'config/navigation.yaml').read_text(encoding='utf-8'))

class VoltageAngleTests(unittest.TestCase):
    def test_every_nonzero_command_stays_in_requested_voltage_bands(self):
        for strength in np.linspace(.000001,1,1001):
            left=axes_from_command([0,strength],SETTINGS)[1]
            right=axes_from_command([0,-strength],SETTINGS)[1]
            self.assertTrue(1.0<=target_voltage(1,left)<=1.1)
            self.assertTrue(1.9<=target_voltage(1,right)<=2.0)
        self.assertEqual(axes_from_command([0,0],SETTINGS),(0,0,0,0))
        self.assertAlmostEqual(target_voltage(1,0),1.6,delta=3.3/4096)

    def test_stronger_commands_move_toward_correct_end_of_band(self):
        left=[target_voltage(1,axes_from_command([0,x],SETTINGS)[1]) for x in (.01,.5,1)]
        right=[target_voltage(1,axes_from_command([0,-x],SETTINGS)[1]) for x in (.01,.5,1)]
        self.assertGreater(left[0],left[1]);self.assertGreater(left[1],left[2])
        self.assertLess(right[0],right[1]);self.assertLess(right[1],right[2])

    def feedback(self):
        control=SteeringFeedback(CFG)
        control.observe([{'kind':'imu','time':10.,'front':{'gyro':[0,0,0]},'rear':{'gyro':[0,0,0]}}],[0,0])
        return control

    def test_imu_angle_arrival_outputs_neutral_and_hysteresis_prevents_chatter(self):
        for sign in (-1,1):
            control=self.feedback();target=math.radians(sign*20)
            self.assertGreater(sign*control.control_angle(target,10.,0.),0)
            arrived=math.radians(sign*19.5)
            self.assertEqual(control.control_angle(target,10.1,arrived),0.)
            self.assertEqual(control.integral,0.)
            self.assertEqual(control.control_angle(target,10.2,math.radians(sign*18.8)),0.)
            self.assertGreater(sign*control.control_angle(target,10.3,math.radians(sign*18)),0.)

    def test_stale_imu_rate_cannot_produce_steering(self):
        self.assertEqual(self.feedback().control_angle(math.radians(20),13.,0.),0.)

    def test_mpc_uses_absolute_path_angle_not_a_moving_increment(self):
        controller=MPC(CFG)
        path=np.array([[0,0,0,.2,.1,0],[.04,0,0,.2,.1,0],[.08,0,0,.2,.1,0],[.12,0,0,.2,.1,0],[.16,0,0,.2,.1,0]])
        controller.set_path(path)
        observed=[]
        controller.steering.control_angle=lambda target,now,alpha:observed.append(target) or 0.
        controller.control(np.array([0,0,0,.1]),np.array([.16,0,0]),0.,.015,10.)
        self.assertEqual(observed,[.2])

    def test_detected_car_without_position_has_specific_diagnostic(self):
        vision={'status':'running','source':'0','world_units':'m','capture_epoch':100.,'frame_id':42,
                'loaders':[{'position':{'valid':False,'reason':'both_keypoints_must_be_valid'},
                 'keypoints':[{'id':11,'valid':True,'confidence':.9},{'id':12,'valid':False,'confidence':.1}]}]}
        with self.assertRaises(VisionPositionUnavailable) as caught:pose_from_measurements(vision,{},100.,50.,SETTINGS)
        self.assertEqual(caught.exception.details['detected_count'],1)
        self.assertEqual(caught.exception.details['valid_position_count'],0)
        self.assertEqual(caught.exception.details['frame_id'],42)
        vision['loaders']=[{'position':{'valid':True,'ground_xy_m':[0,0]}}]*2
        with self.assertRaisesRegex(ValueError,'IMU姿态无效'):pose_from_measurements(vision,{},100.,50.,SETTINGS)

if __name__=='__main__':unittest.main()
