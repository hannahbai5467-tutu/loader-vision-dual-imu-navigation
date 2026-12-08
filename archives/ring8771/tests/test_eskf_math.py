"""Synthetic calibration fixtures only; never copied to real configuration."""
import copy
import math
import unittest
from dataclasses import replace
import numpy as np
from localization.contracts import ImuSample,AlignedImu,WorldReference,VisualObservation
from localization.joint_eskf import DualImuESKF,exp_so3,skew

def calibration():
    body=dict(rotation_body_from_sensor=np.eye(3).tolist(),sensor_from_pivot_body_m=[0.,0.,0.],
        gyro_bias_sensor_rad_s=None,accel_bias_sensor_m_s2=[0.,0.,0.],
        noise_parameters=dict(accel_density=.02,gyro_density=.001,gyro_bias_walk=.00001,accel_bias_walk=.0001))
    return dict(specific_force_sign=1,front=copy.deepcopy(body),rear=copy.deepcopy(body),
        visual_position_std_m=.01,visual_heading_std_rad=.01,hinge_std_m=.001,zupt_std_m_s=.005,
        initial_std=dict(position_m=.1,velocity_m_s=.1,attitude_rad=.01,gyro_bias_rad_s=.005,accel_bias_m_s2=.01))

def reference(yaw=0.):
    return WorldReference(10.,(1.,2.,0.),yaw,yaw,0.,0.,
        {n:(0.,0.,0.) for n in ('front','rear')},{n:(0.,0.,9.80665) for n in ('front','rear')})

def sample(name,seq,t,acc=(0.,0.,9.80665),gyro=(0.,0.,0.),boot=1):
    return AlignedImu(ImuSample(name,seq,boot,round(t*1e6),t+.01,acc,gyro,(0.,0.,0.)),t,round(t*1e6),0)

def pair(f,k,t,acc=(0.,0.,9.80665),gyro=(0.,0.,0.)):
    for name in ('front','rear'):f.predict(sample(name,k,t,acc,gyro))

class MathTests(unittest.TestCase):
    def create(self,yaw=0.,cfg=None):
        f=DualImuESKF();f.initialize(reference(yaw),cfg or calibration());return f

    def test_stationary_gravity_world_y_and_covariance_psd(self):
        f=self.create(math.pi/2)
        for k in range(1,51):pair(f,k,10.+k*.04)
        e=f.estimate();np.testing.assert_allclose(e.pivot_world_m,[1,2,0],atol=1e-10)
        self.assertAlmostEqual(e.front_yaw_rad,math.pi/2)
        np.testing.assert_allclose(f.P,f.P.T,atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(f.P).min(),-1e-10)

    def test_constant_acceleration_world_position(self):
        f=self.create();pair(f,1,10.04,(1.,0.,9.80665))
        for k in range(2,27):pair(f,k,10.+k*.04,(1.,0.,9.80665))
        e=f.estimate();np.testing.assert_allclose(e.pivot_world_m,[1.5,2,0],atol=1e-7)
        np.testing.assert_allclose(e.velocity_world_m_s,[1,0,0],atol=1e-7)

    def test_yaw_integration_and_articulation(self):
        f=self.create()
        for k in range(1,27):
            f.predict(sample('front',k,10+k*.04,gyro=(0.,0.,.2)))
            f.predict(sample('rear',k,10+k*.04,gyro=(0.,0.,0.)))
        self.assertAlmostEqual(f.estimate().navigation_state()[3],.2,places=7)

    def test_delayed_vision_same_as_capture_order(self):
        a=self.create();b=self.create();obs=VisualObservation(10.4,11.,(1.1,2.,0.),.02,-.01,'frame1')
        for k in range(1,26):
            pair(a,k,10+k*.04);pair(b,k,10+k*.04)
            if k==10:a.correct_visual(obs)
        b.correct_visual(obs)
        np.testing.assert_allclose(a.estimate().navigation_state(),b.estimate().navigation_state(),atol=1e-10)
        np.testing.assert_allclose(a.P,b.P,atol=1e-10)
        prior=b.P.copy();b.correct_visual(obs);np.testing.assert_array_equal(prior,b.P)

    def test_zupt_needs_evidence_and_reduces_velocity(self):
        f=self.create();pair(f,1,10.04,(1.,0.,9.80665));pair(f,2,10.08,(1.,0.,9.80665))
        before=np.linalg.norm(f.estimate().velocity_world_m_s)
        with self.assertRaises(ValueError):f.update_zero_velocity(10.08,{'drive_mode':'STOP'})
        f.update_zero_velocity(10.08,{'physical_stationary':True})
        self.assertLess(np.linalg.norm(f.estimate().velocity_world_m_s),before*.1)

    def test_hinge_jacobian_matches_finite_difference(self):
        c=calibration();c['front']['sensor_from_pivot_body_m']=[.2,.1,.05];f=self.create(.7,c)
        p,H=f.pivot(0);R=f.states[0]['R'].copy()
        for j in range(3):
            d=np.zeros(3);d[j]=1e-7;f.states[0]['R']=R@exp_so3(d)
            np.testing.assert_allclose((f.pivot(0)[0]-p)/1e-7,H[:,6+j],atol=2e-8)
        f.states[0]['R']=R

    def test_unknown_calibration_and_reboot_rejected(self):
        with self.assertRaises(ValueError):DualImuESKF().initialize(reference(),{})
        c=calibration();c['front']['accel_bias_sensor_m_s2']=None
        with self.assertRaises(ValueError):self.create(cfg=c)
        f=self.create();pair(f,1,10.04)
        with self.assertRaises(ValueError):f.predict(sample('front',2,10.08,boot=2))

    def test_no_prediction_beyond_slower_sensor(self):
        f=self.create();f.predict(sample('front',1,10.04));self.assertEqual(f.estimate().time_host_s,10.)
        f.predict(sample('rear',1,10.02));self.assertEqual(f.estimate().time_host_s,10.02)

    def test_history_bound_and_old_visual_rejected(self):
        c=calibration();c['history_s']=.1;f=self.create(cfg=c)
        for k in range(1,20):pair(f,k,10+k*.04)
        with self.assertRaises(ValueError):f.correct_visual(VisualObservation(10.01,11.,(0,0,0),0,0,'old'))
        self.assertLess(len(f.events),10)

if __name__=='__main__':unittest.main()
