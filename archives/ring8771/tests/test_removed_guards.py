import unittest
from types import SimpleNamespace
import numpy as np
from loader_selector import LoaderSelector
from stone_task import StoneJob

def loader(x,score,index=1):return {'index':index,'detection_confidence':score,'position':{'valid':True,'ground_xy_m':[x,0.]}}

class SelectorTests(unittest.TestCase):
    def test_confidence_then_continuity_not_per_frame_index(self):
        s=LoaderSelector();a,b=loader(.1,.9,1),loader(.7,.8,2)
        self.assertIs(s.select([a,b],1),a)
        near,far=loader(.12,.5,2),loader(.72,.99,1)
        self.assertIs(s.select([far,near],2),near)
    def test_outside_excluded_and_late_frame_does_not_rewind_anchor(self):
        s=LoaderSelector();p=[[-1,-1],[1,-1],[1,1],[-1,1]]
        self.assertEqual(s.select([loader(.1,.5),loader(2,.99)],2,p)['position']['ground_xy_m'][0],.1)
        s.select([loader(.8,.9)],1)
        self.assertEqual(s.select([loader(.11,.4),loader(.81,.99)],3)['position']['ground_xy_m'][0],.11)
    def test_no_coordinate_reuse_when_current_candidates_absent(self):
        s=LoaderSelector();s.select([loader(.1,.5)],1)
        with self.assertRaises(ValueError):s.select([],2)

