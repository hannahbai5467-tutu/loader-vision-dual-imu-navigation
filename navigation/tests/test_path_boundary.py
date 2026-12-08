"""Path-only field boundaries; synthetic inputs, no hardware."""
import copy
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import yaml
from core import ROOT, Engine, inside_polygon
from artic_nav.geometry import footprint, within_boundary
from artic_nav.planner import HybridAStar, PlanningError
from artic_nav.controller import MPC
from test_live import Feed, SETTINGS


class PathBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.cfg=yaml.safe_load((ROOT/'config/navigation.yaml').read_text())
        self.cfg['navigation'].update(boundary_mode='pivot_path',boundary_polygon_m=SETTINGS['field_polygon_m'])

    def test_near_edge_body_outside_can_plan_inward_and_track(self):
        start=np.array([-.92,0.,0.,0.]);goal=np.array([-.55,0.,0.])
        self.assertFalse(inside_polygon(footprint(start,self.cfg['geometry']),SETTINGS['field_polygon_m']))
        path=HybridAStar(self.cfg).plan(start,goal,.04)
        self.assertGreater(len(path),2)
        self.assertTrue(all(within_boundary(p[:4],self.cfg) for p in path))
        controller=MPC(self.cfg);controller.set_path(path)
        command=controller.control(start,goal,0.,.015,time.monotonic())
        self.assertTrue(controller.last_result['safe'],controller.last_result)
        self.assertGreater(command[0],0.)

    def test_calibrated_field_used_instead_of_nominal_square(self):
        cfg=copy.deepcopy(self.cfg)
        cfg['navigation']['boundary_polygon_m']=[[1.1,-.5],[2.,-.5],[2.,.5],[1.1,.5]]
        path=HybridAStar(cfg).plan([1.2,0.,0.,0.],[1.5,0.,0.])
        self.assertTrue(all(within_boundary(p[:4],cfg) for p in path))
        for polygon in (cfg['navigation']['boundary_polygon_m'],cfg['navigation']['boundary_polygon_m'][::-1]):
            cfg['navigation']['boundary_polygon_m']=polygon
            self.assertTrue(within_boundary([1.1,0.,0.,0.],cfg))
            self.assertFalse(within_boundary([1.09,0.,0.,0.],cfg))

    def test_outside_goal_rejected(self):
        with self.assertRaisesRegex(PlanningError,'目标轨迹点'):
            HybridAStar(self.cfg).plan([0.,0.,0.,0.],[.99,0.,0.])

    def test_stone_approach_can_center_from_four_degrees(self):
        from stone_task import StoneJob
        start = np.array([.435,-.333,np.deg2rad(131),np.deg2rad(4)])
        stone = {'position': {'valid': True, 'ground_xy_m': [-.678,-.068]}}
        job = StoneJob({'stones':[stone]}, {}, start, SETTINGS, [.305,0.])
        self.cfg['navigation']['planner_max_nodes'] = 6000
        path = HybridAStar(self.cfg).plan(start,job.pivot_goal(start),.04,job.arrived)
        self.assertTrue(job.arrived(path[-1,:4]))
        self.assertTrue(all(within_boundary(row[:4],self.cfg,.04) for row in path))
        self.assertLessEqual(np.max(np.abs(path[:,5])),np.deg2rad(self.cfg['navigation']['max_steer_rate_deg']))

    def test_predicted_outbound_motion_returns_neutral(self):
        state=np.array([.94,0.,0.,0.]);goal=np.array([.5,0.,0.])
        controller=MPC(self.cfg)
        controller.set_path(np.array([[*state,0.,0.],[*goal,0.,-.1,0.]]))
        result=SimpleNamespace(x=np.tile([.12,0.],4),fun=0.,success=True)
        with patch('artic_nav.controller.minimize',return_value=result):
            command=controller.control(state,goal,0.,.015,time.monotonic())
        self.assertFalse(controller.last_result['safe'])
        np.testing.assert_array_equal(command,[0.,0.])

    def test_live_guard_allows_body_overhang_but_stops_outside_path(self):
        with tempfile.TemporaryDirectory() as folder:
            engine=Engine(Feed(),Feed(),SETTINGS,Path(folder)/'run')
            try:
                with engine.lock:
                    state=np.array([-.92,0.,0.,0.])
                    engine.goal=np.array([-.55,0.,0.])
                    engine.path=np.array([[*state,0.,0.],[-.55,0.,0.,0.,.1,0.]])
                    self.assertFalse(engine.check_route(state))
                    engine.path[1,0]=-1.1
                    self.assertTrue(engine.check_route(state))
                    self.assertTrue(engine.route_pending)
                    self.assertEqual(engine.command,[0.,0.])
                    self.assertIn('轨迹超出',engine.route_trigger)
                    engine.stop()
            finally:engine.close()

    def test_prediction_guard_requests_replanning(self):
        with tempfile.TemporaryDirectory() as folder:
            engine=Engine(Feed(),Feed(),SETTINGS,Path(folder)/'run')
            try:
                with engine.lock:
                    state=np.array([0.,0.,0.,0.]);engine.goal=np.array([.3,0.,0.])
                    engine.path=np.array([[*state,0.,0.],[.3,0.,0.,0.,.1,0.]])
                    self.assertTrue(engine.check_route(state,predicted_outside=True))
                    self.assertEqual(engine.phase,'waiting_replan')
                    self.assertTrue(engine.route_pending)
                    engine.stop()
            finally:engine.close()
