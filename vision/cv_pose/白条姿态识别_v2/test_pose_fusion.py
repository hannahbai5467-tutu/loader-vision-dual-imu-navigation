"""Meaningful checks for geometry, masking, label provenance and fallbacks."""
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

from loader_pose_fusion import Dataset, PoseRefiner, temporal_groups
from pose_features import FeatureConfig, FeatureError, extract_features


def fixture():
    pairs = [(110, 80), (130, 80), (150, 80), (170, 80), (260, 80),
             (330, 50), (390, 50), (470, 40)]
    points = np.array([[x, y, .95] for y, width in pairs for x in (300-width/2,300+width/2)], float)
    image = np.full((650,650,3), (20,100,160), np.uint8)
    cv2.rectangle(image,(290,190),(310,235),(230,230,230),-1)
    cv2.rectangle(image,(275,135),(325,145),(230,230,230),-1)
    return image, points


class TestFeatures(unittest.TestCase):
    def test_existing_layout_and_local_masks(self):
        image,p=fixture()
        f,g,d=extract_features(image,p)
        self.assertEqual(g['valid_keypoints'],16)
        self.assertAlmostEqual(g['reference_width_px'],80)
        self.assertGreater(f['tape_arm_white_fraction'],0)
        self.assertGreater(f['tape_bucket_white_fraction'],0)
        self.assertIsNotNone(d['arm'])
        self.assertGreater(f['geom_pair4_forward'],0)

    def test_geometric_features_invariant_to_translation_scale_and_rotation(self):
        image,p=fixture()
        a,_,_=extract_features(image,p)
        # Rotate, resize and translate within the same frame; no point clipping.
        angle=.42
        rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        transformed=p.copy()
        transformed[:,:2]=(p[:,:2]-[300,300])@rotation.T*.75+[350,320]
        b,_,_=extract_features(image,transformed)
        for name in a:
            if name.startswith('geom_'):
                self.assertAlmostEqual(a[name],b[name],places=8,msg=name)
        self.assertNotAlmostEqual(a['view_x'],b['view_x'])

    def test_bright_background_outside_roi_is_ignored(self):
        image,p=fixture()
        a,_,_=extract_features(image,p)
        image[0:50,0:50]=255
        b,_,_=extract_features(image,p)
        for name in a:
            if name.startswith('tape_'):
                if np.isnan(a[name]):self.assertTrue(np.isnan(b[name]))
                else:self.assertEqual(a[name],b[name],name)

    def test_missing_reference_raises_instead_of_measuring_at_origin(self):
        image,p=fixture();p[8,2]=0
        with self.assertRaises(FeatureError):extract_features(image,p)

    def test_missing_bucket_point_marked_missing(self):
        image,p=fixture();p[0,2]=0
        f,_,_=extract_features(image,p)
        self.assertEqual(f['geom_k1_valid'],0)
        self.assertTrue(np.isnan(f['geom_k1_forward']))

    def test_no_white_is_a_measurement_not_a_low_state_rule(self):
        image,p=fixture();image[:]=(20,100,160)
        f,_,_=extract_features(image,p)
        self.assertEqual(f['tape_arm_white_fraction'],0)
        self.assertEqual(f['tape_bucket_white_fraction'],0)
        self.assertNotIn('class_id',f)

    def test_invalid_geometry_fallback_preserves_each_of_four_classes(self):
        image,p=fixture();p[8,2]=0
        refiner=PoseRefiner.__new__(PoseRefiner);refiner.config=FeatureConfig()
        for cls in range(4):
            result,_=refiner.refine(image,p,cls)
            self.assertEqual(result['class_id'],cls)
            self.assertEqual(result['source'],'yolo_fallback')

    def test_compare_preserves_yolo_and_replace_explicitly_uses_candidate(self):
        class Estimator:
            classes_=np.arange(4)
            def predict_proba(self,x):return np.array([[.05,.05,.85,.05]])
        image,p=fixture()
        refiner=PoseRefiner.__new__(PoseRefiner);refiner.config=FeatureConfig()
        refiner.bundle={'feature_names':['view_x'],'estimator':Estimator(),'variant':'test'}
        refiner.mode='compare'
        result,_=refiner.refine(image,p,1)
        self.assertEqual(result['class_id'],1)
        self.assertEqual(result['candidate_class_id'],2)
        refiner.mode='replace'
        result,_=refiner.refine(image,p,1)
        self.assertEqual(result['class_id'],2)


class TestDataset(unittest.TestCase):
    def test_labels_from_directory_and_zip_read_without_extractall(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            archive=Path(folder)/'原图.zip'
            image,_=fixture();ok,jpeg=cv2.imencode('.jpg',image)
            self.assertTrue(ok)
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('images/val/high_unload/frame.jpg',jpeg.tobytes())
            dataset=Dataset(archive)
            self.assertEqual(dataset.records[0]['label'],3)
            self.assertEqual(dataset.records[0]['split'],'val')
            recovered,_=dataset.read(dataset.records[0]['member'])
            self.assertEqual(recovered.shape,image.shape)
            dataset.close()

    def test_adjacent_frames_across_original_splits_share_acquisition_group(self):
        rows=[{'member':'images/train/a/WIN_20261110_08_52_38_Pro.jpg'},
              {'member':'images/val/a/WIN_20261110_08_52_43_Pro.jpg'},
              {'member':'images/train/a/WIN_20261110_09_02_38_Pro.jpg'}]
        groups,_=temporal_groups(rows)
        self.assertEqual(groups[0],groups[1])
        self.assertNotEqual(groups[0],groups[2])


if __name__=='__main__':unittest.main(verbosity=2)
