import unittest
import numpy as np
from surface_anchor_v7a42 import compare_surface_to_anchor
from rgb_probe_v7a44 import probe_rgb_differences

class AnchorResilienceTests(unittest.TestCase):
    def setUp(self):
        self.anchor={'reference_point_camera_m':[0.,0.,1.],
                     'reference_normal_camera':[0.,1.,0.],
                     'reference_height_m':.76,
                     'reference_bbox_xyxy':[120,180,430,255],
                     'operator_selected_support_pixel_xy':[218,212]}
        self.surface={'point_camera_m':[0.,0.,1.],
                      'surface_normal_camera':[0.,1.,0.],
                      'height_above_floor_m':.76,
                      'observed_image_bbox_xyxy':[120,180,430,255]}
    def test_baseline_match(self):
        a=compare_surface_to_anchor(self.surface,self.anchor)
        self.assertTrue(a['accepted'])
        self.assertEqual(a['match_method'],'CENTER_AND_BBOX')
    def test_25cm_in_plane_centroid_shift_is_not_new_surface(self):
        c=dict(self.surface,point_camera_m=[.25,0.,1.])
        a=compare_surface_to_anchor(c,self.anchor)
        self.assertTrue(a['accepted'])
        self.assertEqual(a['match_method'],'OVERLAPPING_COPLANAR_FOOTPRINT')
    def test_background_bbox_disjoint_rejected(self):
        c=dict(self.surface,point_camera_m=[1.35,0.,1.],observed_image_bbox_xyxy=[264,132,616,184])
        self.assertFalse(compare_surface_to_anchor(c,self.anchor)['accepted'])
    def test_reject_height_mismatch(self):
        c=dict(self.surface,point_camera_m=[.25,0.,1.],height_above_floor_m=.82)
        self.assertFalse(compare_surface_to_anchor(c,self.anchor)['accepted'])
    def test_reject_plane_separation(self):
        c=dict(self.surface,point_camera_m=[.25,.05,1.])
        self.assertFalse(compare_surface_to_anchor(c,self.anchor)['accepted'])
    def test_reject_bad_normal(self):
        c=dict(self.surface,point_camera_m=[.25,0.,1.],surface_normal_camera=[0.,.8,.6])
        self.assertFalse(compare_surface_to_anchor(c,self.anchor)['accepted'])
    def test_reject_overlapping_bbox_not_covering_click(self):
        c=dict(self.surface,point_camera_m=[.25,0.,1.],observed_image_bbox_xyxy=[240,180,430,255])
        self.assertFalse(compare_surface_to_anchor(c,self.anchor)['accepted'])

class ProbeRGBWitnessTests(unittest.TestCase):
    def test_identical_rgb_zero(self):
        im=np.zeros((80,80,3),dtype=np.uint8)
        d=probe_rgb_differences(im,im,(30,30))
        self.assertEqual(d['probe_rgb_weak20_pixels_30px'],0)
        self.assertFalse(d['contributes_to_candidate_safety'])
    def test_subtle_change_observed_without_pretending_to_classify(self):
        im=np.zeros((80,80,3),dtype=np.uint8)
        other=im.copy();other[22:40,22:40]=24
        d=probe_rgb_differences(other,im,(30,30))
        self.assertGreater(d['probe_rgb_weak20_pixels_30px'],0)
        self.assertEqual(d['probe_rgb_standard28_pixels_30px'],0)
        self.assertTrue(d['visual_change_is_not_verified_object_identity'])
    def test_invalid_rgb_returns_unavailable(self):
        a=np.zeros((80,80,3),dtype=np.uint8)
        self.assertFalse(probe_rgb_differences(a,np.zeros((70,80,3),dtype=np.uint8),(30,30))['available'])
    def test_out_of_frame_is_unavailable(self):
        a=np.zeros((80,80,3),dtype=np.uint8)
        self.assertFalse(probe_rgb_differences(a,a,(100,30))['available'])
if __name__=='__main__':unittest.main()
