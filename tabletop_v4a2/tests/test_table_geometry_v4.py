import sys
import math
import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from table_geometry_v4 import roi_xyz_points,horizontal_plane_hypothesis,analyze_roi
from restaurant_table_v4 import parse_roi


def info(w=160,h=120,fx=170,fy=170,cx=80,cy=60,frame='camera_color_optical_frame'):
    return SimpleNamespace(width=w,height=h,header=SimpleNamespace(frame_id=frame),
        k=[fx,0,cx,0,fy,cy,0,0,1],d=[0.,0.,0.,0.,0.],distortion_model='plumb_bob')


def make_horizontal_depth(w=160,h=120,height_above_camera=.28):
    """Generate a tabletop y=const viewed through pinhole camera; occluded above horizon."""
    ys=np.arange(h)[:,None]
    zs=np.where(ys>65,(height_above_camera*170)/np.maximum(ys-60,1),np.nan)
    zs=np.broadcast_to(zs,(h,w)).copy()
    zs[(zs<.4)|(zs>5)]=np.nan
    return zs.astype('float32')

class TestGeometryV4(unittest.TestCase):
    def test_horizontal_table_plane(self):
        depth=make_horizontal_depth()
        res=analyze_roi(depth,info(),'camera_color_optical_frame',(10,68,150,114),
                        manual=True,stride=3)
        self.assertTrue(res['plane_valid'],res)
        self.assertAlmostEqual(abs(res['normal_camera'][1]),1.,delta=.02)
        self.assertFalse(res['table_verified'])
        self.assertFalse(res['navigation_ready'])
        self.assertFalse(res['placement_ready'])

    def test_floor_also_passes_plane_but_is_never_verified_table(self):
        # Plane with y=1.0 is geometrically just as planar as tabletop.
        depth=make_horizontal_depth(height_above_camera=1.0)
        res=analyze_roi(depth,info(),'camera_color_optical_frame',(10,95,150,118),
                        manual=True,stride=3)
        self.assertTrue(res['plane_valid'],res)
        self.assertFalse(res['table_verified'])

    def test_vertical_wall_rejected(self):
        depth=np.full((120,160),2.0,dtype=np.float32)
        res=analyze_roi(depth,info(),'camera_color_optical_frame',(10,20,150,110),
                        manual=True,stride=3)
        self.assertFalse(res['plane_valid'],res)

    def test_absent_depth_rejected(self):
        depth=np.full((120,160),np.nan,dtype=np.float32)
        res=analyze_roi(depth,info(),'camera_color_optical_frame',(10,20,150,100),manual=True)
        self.assertEqual(res['reason'],'INSUFFICIENT_DEPTH_POINTS')

    def test_camera_frame_mismatch_rejected(self):
        depth=make_horizontal_depth()
        res=analyze_roi(depth,info(frame='wrong_frame'),'camera_color_optical_frame',
                        (10,68,150,110),manual=True)
        self.assertFalse(res['plane_valid']);self.assertEqual(res['reason'],'CAMERA_INFO_MISMATCH')

    def test_out_of_bounds_bbox_clipped(self):
        d=make_horizontal_depth()
        xyz,xy=roi_xyz_points(d,info(),'camera_color_optical_frame',
                              (-50,68,500,180),stride=4,top_fraction=1)
        self.assertTrue(len(xyz)>10)
        self.assertTrue(np.all(xy[:,0]>=0));self.assertTrue(np.all(xy[:,0]<160))
        self.assertTrue(np.all(xy[:,1]>=0));self.assertTrue(np.all(xy[:,1]<120))

    def test_distorted_input_uses_inverse_camera_projection(self):
        d=make_horizontal_depth()
        i=info();i.d=[.01,-.005,0,0,0]
        xyz,xy=roi_xyz_points(d,i,'camera_color_optical_frame',(10,68,150,114),stride=4)
        self.assertGreater(len(xyz),10)
        self.assertTrue(np.isfinite(xyz).all())

    def test_bad_roi_rejected(self):
        with self.assertRaises(Exception):parse_roi('2,3,1,4')
        with self.assertRaises(Exception):parse_roi('hello')
        self.assertEqual(parse_roi('1,2,3,4'),[1.,2.,3.,4.])

    def test_invalid_sampling_configuration(self):
        with self.assertRaises(ValueError):
            roi_xyz_points(make_horizontal_depth(),info(),'camera_color_optical_frame',
                           (0,0,100,100),stride=0)

    def test_random_points_not_accepted_as_table(self):
        rng=np.random.default_rng(51)
        p=rng.uniform(-2,2,(250,3))
        r=horizontal_plane_hypothesis(p,distance_threshold_m=.015)
        self.assertFalse(r['plane_valid'])

    def test_no_inference_needed_for_geometry_import(self):
        self.assertIsNone(parse_roi(None))

    def test_reflection_and_reprojection(self):
        d=make_horizontal_depth()
        pts,_=roi_xyz_points(d,info(),'camera_color_optical_frame',(10,68,150,114),
                             stride=3,top_fraction=1)
        self.assertAlmostEqual(np.median(pts[:,1]),.28,delta=.02)

if __name__=='__main__':unittest.main()
