import unittest
import cv2
import numpy as np
from tape_shape_filter import FILTER_VERSION,filter_components,component_geometry
from calibrate_tape_filter import box_corners


class TestShapeFilter(unittest.TestCase):
    def setUp(self):
        self.config={'version':FILTER_VERSION,'min_pixels':2,'max_aspect':4.5,
                     'min_minor_scale':.03,'max_major_scale':1.2}

    def test_rejects_thin_glint_and_keeps_rotated_tape(self):
        mask=np.zeros((150,200),np.uint8)
        cv2.line(mask,(10,10),(70,10),255,1)
        cv2.fillConvexPoly(mask,np.round(cv2.boxPoints(((110,80),(40,15),37))).astype(np.int32),255)
        accepted,records=filter_components(mask,80,self.config)
        self.assertFalse(accepted[10,40])
        self.assertTrue(accepted[80,110])
        self.assertEqual(sum(r['accepted'] for r in records),1)

    def test_cvat_box_rotation_preserves_edge_lengths(self):
        corners=box_corners(10,20,50,35,61.1)
        edges=np.linalg.norm(corners-np.roll(corners,-1,axis=0),axis=1)
        np.testing.assert_allclose(sorted(edges),[15,15,40,40],atol=1e-8)
        self.assertAlmostEqual(float(cv2.contourArea(corners.astype(np.float32))),600,places=3)

    def test_rotation_does_not_turn_tape_into_square_measurement(self):
        ratios=[]
        for angle in [0,45,90,135]:
            mask=np.zeros((160,160),np.uint8)
            cv2.fillConvexPoly(mask,np.round(cv2.boxPoints(((80,80),(60,15),angle))).astype(np.int32),255)
            _,records=filter_components(mask,80,self.config)
            self.assertTrue(records[0]['accepted'])
            ratios.append(records[0]['aspect'])
        self.assertLess(max(ratios)-min(ratios),.3)

    def test_scale_normalization_keeps_distant_marker(self):
        for factor in [1,2]:
            mask=np.zeros((200,200),np.uint8)
            cv2.rectangle(mask,(20,20),(20+20*factor,20+8*factor),255,-1)
            _,records=filter_components(mask,60*factor,self.config)
            self.assertTrue(records[0]['accepted'])

    def test_empty_mask_has_no_candidate(self):
        accepted,records=filter_components(np.zeros((30,30),np.uint8),80,self.config)
        self.assertFalse(accepted.any());self.assertEqual(records,[])

    def test_single_pixel_is_finite_and_rejected(self):
        mask=np.zeros((30,30),np.uint8);mask[10,10]=1
        _,records=filter_components(mask,80,self.config)
        self.assertEqual(records[0]['aspect'],1)
        self.assertFalse(records[0]['accepted'])


if __name__=='__main__':unittest.main(verbosity=2)
