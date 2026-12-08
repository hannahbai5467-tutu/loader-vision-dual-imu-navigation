"""Synthetic geometry and frame-age tests; no camera or vehicle IO."""
import copy,math,unittest
import numpy as np
from vision.frame_heading import estimate_frame_heading

def make_points(front=0.,rear=0.):
    points=[]
    for first,angle in [(i,front if i<11 else rear) for i in range(1,17,2)]:
        # Front group lies ahead of rear group in the physical forward direction.
        sign=1 if first<11 else -1
        center=np.array([math.cos(angle),math.sin(angle)])*sign*.15
        transverse=np.array([-math.sin(angle),math.cos(angle)])*.05
        for key,xy in ((first,center+transverse),(first+1,center-transverse)):
            points.append({'id':key,'valid':True,'ground_xy_m':xy.tolist()})
    return points

def frame(stamp=100.,front=0.,rear=0.,frame_id=1):
    return {'status':'running','source':'0','world_units':'m','capture_epoch':stamp,'frame_id':frame_id,
            'loaders':[{'position':{'valid':True,'ground_xy_m':[.015,0.]},'keypoints':make_points(front,rear)}]}

class HeadingTests(unittest.TestCase):
    def test_cardinal_headings_and_reversed_pair_endpoints(self):
        for angle in (0.,math.pi/2,math.pi,-math.pi/2):
            points=make_points(angle,angle)
            for j in range(0,16,4):
                points[j]['ground_xy_m'],points[j+1]['ground_xy_m']=points[j+1]['ground_xy_m'],points[j]['ground_xy_m']
            result=estimate_frame_heading(points)
            self.assertTrue(result['valid'],result)
            self.assertAlmostEqual(math.cos(result['front_heading_rad']),math.cos(angle))
            self.assertAlmostEqual(math.sin(result['rear_heading_rad']),math.sin(angle))
            self.assertNotIn('articulation_rad',result)

    def test_wrapped_articulation_and_circular_average(self):
        result=estimate_frame_heading(make_points(math.radians(179),math.radians(-179)))
        self.assertAlmostEqual(math.degrees(result['front_heading_rad']),179.)
        self.assertAlmostEqual(math.degrees(result['rear_heading_rad']),-179.)
        self.assertNotIn('articulation_rad',result)
        points=make_points(math.pi,math.pi)
        for j,angle in zip(range(0,10,2),(179,-179,180,179,-179)):
            transverse=np.array([-math.sin(math.radians(angle)),math.cos(math.radians(angle))])*.05
            points[j]['ground_xy_m']=(-np.array([.15,0])+transverse).tolist()
            points[j+1]['ground_xy_m']=(-np.array([.15,0])-transverse).tolist()
        result=estimate_frame_heading(points)
        self.assertAlmostEqual(abs(result['front_heading_rad']),math.pi)

    def test_missing_degenerate_and_nonfinite_points_are_invalid(self):
        points=make_points();points[3]['valid']=False
        self.assertFalse(estimate_frame_heading(points)['valid'])
        points=make_points();points[1]['ground_xy_m']=points[0]['ground_xy_m']
        self.assertFalse(estimate_frame_heading(points)['valid'])
        points=make_points();points[7]['ground_xy_m']=[float('nan'),0]
        self.assertFalse(estimate_frame_heading(points)['valid'])

if __name__=='__main__':unittest.main()
