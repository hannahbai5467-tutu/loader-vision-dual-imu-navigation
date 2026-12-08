import math
import unittest
import numpy as np
import json
from pathlib import Path
import yaml
from artic_nav.goal_region import StoneRegion, HomeRegion
from artic_nav.planner import HybridAStar


class RegionTests(unittest.TestCase):
    geom = dict(front_length=.12,rear_length=.13,max_articulation_deg=45)
    field = [[-1,-1],[1,-1],[1,1],[-1,1]]

    def test_candidates_and_tolerance(self):
        r=StoneRegion([0,0],self.field,self.geom)
        self.assertTrue(r.accepts([.80,0,math.pi,0]))
        self.assertTrue(r.accepts([0,.65,-math.pi/2,0]))
        self.assertFalse(r.accepts([0,.64999,-math.pi/2,0]))
        self.assertFalse(r.accepts([.80001,0,math.pi,0]))
        self.assertFalse(r.accepts([0,.149,-math.pi/2,0]))
        self.assertFalse(r.accepts([.65,0,math.radians(159.99),0]))
        self.assertTrue(r.accepts([.65,0,math.radians(160),0]))

    def test_arc_ends_and_field_clipping(self):
        r=StoneRegion([.82,0],self.field,self.geom)
        edge_y=math.sqrt(.65**2-.18**2)
        self.assertAlmostEqual(r.distance([1.,0]),edge_y)
        self.assertFalse(r.accepts([1.01,edge_y,math.pi,0]))
        np.testing.assert_allclose(r.nearest([1.,.15]),[1.,edge_y],atol=1e-9)

    def test_stopped_band_and_turn_chord(self):
        region = StoneRegion([0,0], self.field, self.geom)
        for radius in (.58, .6047, .6364, .6159, .6488, .6603, .68):
            self.assertTrue(region.accepts_stopped_position([radius, 0]))
        for radius in (.57999, .68001, .80):
            self.assertFalse(region.accepts_stopped_position([radius, 0]))
        self.assertTrue(region.allows_stopped_turn([.64, 0], [.63, 0]))
        self.assertFalse(region.allows_stopped_turn([.64, 0], [-.64, 0]))
        self.assertFalse(region.allows_stopped_turn([.64, 0], [.69, 0]))

    def test_uses_current_front_yaw_with_bent_joint(self):
        r=StoneRegion([0,0],self.field,self.geom)
        self.assertTrue(r.accepts([.66,0,math.pi,.7],planning=True))
        self.assertFalse(r.accepts([.66,0,math.pi+.35,.7]))
        self.assertFalse(r.accepts([.64,0,math.pi,0],planning=True))
        self.assertFalse(r.allows_segment([-.66,0],[.66,0]))
        self.assertTrue(r.allows_segment([.64,0],[.66,0]))
        self.assertFalse(r.allows_segment([.64,0],[.63,0]))

    def test_shared_planner(self):
        nav=dict(boundary_mode='pivot_path',boundary_polygon_m=self.field,
                 planner_resolution=.04,planner_heading_deg=8,planner_alpha_deg=8,
                 footprint_margin=0,max_speed=.12,max_steer_rate_deg=30,planner_max_nodes=2000)
        planner=HybridAStar(dict(navigation=nav,geometry=self.geom))
        start=np.array([-.88,0.,0.,0.])
        r=StoneRegion([0,0],self.field,self.geom)
        path=planner.plan(start,r.target(start),region=r)
        self.assertTrue(r.accepts(path[-1,:4],planning=True))
        self.assertAlmostEqual(sum(abs(np.diff(path[:,3]))),0.)
        home=HomeRegion([0,0,math.pi])
        path=planner.plan(start,[0,0,math.pi],region=home)
        self.assertTrue(home.accepts(path[-1]))
        self.assertAlmostEqual(path[-1,2],0.)
        self.assertTrue(home.accepts([0,.4,-math.pi/2,0]))
        self.assertFalse(home.accepts([.401,0,0,0]))

    def test_radial_goal_and_bounded_fallback(self):
        root = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load((root/'config/navigation.yaml').read_text())
        field = json.loads((root/'config/live.json').read_text())['field_polygon_m']
        cfg['navigation'].update(boundary_mode='pivot_path', boundary_polygon_m=field)
        region = StoneRegion([-.787,-.070],field,cfg['geometry'])
        start = np.array([.444,.382,math.radians(-126),0.])
        ideal = region.radial_intersection(start)
        np.testing.assert_allclose(ideal,[-.176832,.154042],atol=1e-6)
        for budget in (200,3000):
            cfg['navigation']['planner_max_nodes'] = budget
            path = HybridAStar(cfg).plan(start,region.target(start),region=region,prefer_radial=True)
            point = region.selected_target(start,path[-1])[:2]
            self.assertTrue(region.accepts(path[-1],planning=True))
            self.assertLessEqual(math.dist(path[-1,:2], point), region.endpoint_tolerance+1e-9)
            self.assertLessEqual(np.max(np.abs(path[:,3])), math.radians(cfg['geometry']['max_articulation_deg'])+1e-9)
            if budget == 3000:
                np.testing.assert_allclose(point,ideal)
