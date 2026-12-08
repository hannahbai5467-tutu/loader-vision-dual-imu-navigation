"""Hybrid steering thresholds and recorded outside-field false detection."""
import copy
import unittest
import numpy as np
from core import pose_from_measurements, VisionPositionAmbiguous, VisionPositionUnavailable
import test_moving_turn as moving
import test_stop_turn as stopped
from test_voltage_angle import SETTINGS


class HybridTurnTests(unittest.TestCase):
    def controller(self, degrees, direction=1):
        c=moving.MovingTurnTests().controller(direction)
        c.n.update(stop_before_turn=True,allow_moving_turn=True,
                   stop_turn_trigger_deg=15.,stop_turn_complete_deg=2.,
                   stop_turn_settle_s=.3)
        c.path[:,3]=np.deg2rad(degrees)
        return c

    def call(self,c,t,alpha=0.,direction=1):
        return stopped.StopTurnTests().call(c,t,alpha=np.deg2rad(alpha),direction=direction)

    def test_at_or_below_fifteen_moves_and_steers_both_directions(self):
        for direction in (-1,1):
            for degrees in (-15.,-14.9,14.9,15.):
                with self.subTest(direction=direction,degrees=degrees):
                    c=self.controller(degrees,direction)
                    u=self.call(c,10.,direction=direction)
                    self.assertAlmostEqual(u[0],direction)
                    self.assertGreater(u[1]*degrees,0.)
                    self.assertIsNone(c.stop_turn_target)

    def test_over_fifteen_stops_before_turning(self):
        for direction in (-1,1):
            for degrees in (-15.1,15.1):
                with self.subTest(direction=direction,degrees=degrees):
                    c=self.controller(degrees,direction)
                    np.testing.assert_array_equal(self.call(c,10.,direction=direction),[0,0])
                    self.assertEqual(c.stop_turn_phase,'waiting_stop')

    def test_large_absolute_joint_with_small_error_keeps_moving(self):
        c=self.controller(26.)
        u=self.call(c,10.,alpha=25.)
        self.assertGreater(u[0],0.)
        self.assertIsNone(c.stop_turn_target)

    def test_stop_latches_until_two_degree_fresh_stable_completion(self):
        c=self.controller(20.)
        for t in (10.,10.4):
            np.testing.assert_array_equal(self.call(c,t),[0,0])
        # Crossing below 15 degrees does not immediately release travel.
        for t in (10.5,10.6):
            self.assertEqual(self.call(c,t,alpha=10.)[0],0.)
            self.assertIsNotNone(c.stop_turn_target)
        # End the pulse, wait for feedback after settling, confirm stable samples.
        self.call(c,10.8,alpha=18.1)
        self.call(c,11.2,alpha=18.1)
        np.testing.assert_array_equal(self.call(c,11.3,alpha=18.1),[0,0])
        self.assertIsNone(c.stop_turn_target)
        self.assertEqual(c.last_result['stop_turn_state'],'turn_complete')
        self.assertGreater(self.call(c,11.4,alpha=18.1)[0],0.)


class FieldSelectionTests(unittest.TestCase):
    def pose(self,positions):
        loaders=[{'position':{'valid':True,'ground_xy_m':p}} for p in positions]
        vision={'status':'running','source':'0','world_units':'m','capture_epoch':100.,'loaders':loaders}
        channel={'heading_deg':0.,'heading_rate_deg_s':0.}
        imu={'state_valid':True,'sample_monotonic_s':50.,'articulation_deg':0.,
             'channels':{'front':channel,'rear':copy.deepcopy(channel)}}
        return pose_from_measurements(vision,imu,100.,50.,SETTINGS)

    def test_recorded_outside_false_vehicle_does_not_block_real_vehicle(self):
        real=[.513176,-.444754];false=[1.460372,-.818183]
        for positions in ([real,false],[false,real]):
            state,loader,_,_=self.pose(positions)
            self.assertEqual(loader['position']['ground_xy_m'],real)
            np.testing.assert_allclose(state[:2],[real[0]-.015,real[1]])

    def test_two_inside_vehicles_select_current_candidate(self):
        self.assertEqual(self.pose([[0.,0.],[.4,.2]])[1]['position']['ground_xy_m'],[0.,0.])

    def test_only_outside_candidates_cannot_choose_an_object(self):
        with self.assertRaises(VisionPositionUnavailable):self.pose([[1.5,0.],[1.8,.2]])

    def test_single_outside_preserves_existing_boundary_recovery(self):
        state,_,_,_=self.pose([[1.5,0.]])
        self.assertAlmostEqual(state[0],1.485)

