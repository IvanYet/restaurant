import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from geometry_v7a import (Intrinsics,Plane,optical_xyz,ransac_plane,floor_candidate,
    calibrated_floor_reference,validate_floor_ref,analyze,FixedCameraTemporalGate,
    normal_angle_deg)
from synthetic_v7a import synthetic_scene


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.depth,cls.k,cls.n,cls.fd=synthetic_scene(table=True)
        cls.ref=dict(schema='restaurant_v7a_floor_reference',camera=cls.k.as_dict(),
                     normal_camera=cls.n.tolist(),offset_m=cls.fd)

    def test_camera_intrinsics_valid(self):self.k.validate()
    def test_camera_fx_bad(self):
        with self.assertRaises(ValueError):Intrinsics(320,240,0,260,160,120).validate()
    def test_camera_frame_blank(self):
        with self.assertRaises(ValueError):Intrinsics(320,240,260,260,160,120,'').validate()
    def test_depth_shape_rejected(self):
        with self.assertRaises(ValueError):optical_xyz(self.depth[:100],self.k)
    def test_stride_rejected(self):
        with self.assertRaises(ValueError):optical_xyz(self.depth,self.k,0)
    def test_metric_cloud_shape(self):
        xyz,idx,shape=optical_xyz(self.depth,self.k,3)
        self.assertEqual(len(xyz),len(idx));self.assertEqual(shape,(80,107))
    def test_floor_calibration_auto_with_table_present(self):
        xyz,*_=optical_xyz(self.depth,self.k,4)
        p=floor_candidate(xyz,self.k,self.fd,min_inliers=100)
        self.assertIsNotNone(p);self.assertAlmostEqual(p.offset,self.fd,delta=.03)
    def test_calibration_wrong_measured_height_rejected(self):
        xyz,*_=optical_xyz(self.depth,self.k,4)
        p=floor_candidate(xyz,self.k,.85,min_inliers=100)
        self.assertIsNone(p)
    def test_floor_reference_sufficient_frames(self):
        xyz,*_=optical_xyz(self.depth,self.k,4)
        p=floor_candidate(xyz,self.k,self.fd,min_inliers=100)
        r=calibrated_floor_reference([p]*8,self.k,self.fd)
        self.assertAlmostEqual(r['offset_m'],self.fd,delta=.03)
    def test_calibration_frame_count(self):
        xyz,*_=optical_xyz(self.depth,self.k,4)
        p=floor_candidate(xyz,self.k,self.fd,min_inliers=100)
        with self.assertRaises(ValueError):calibrated_floor_reference([p]*7,self.k,self.fd)
    def test_floor_reference_schema(self):
        bad=dict(self.ref,schema='not_floor')
        with self.assertRaises(ValueError):validate_floor_ref(bad,self.k)
    def test_floor_reference_size_changed(self):
        bad=Intrinsics(640,480,520,520,320,240,self.k.frame_id)
        with self.assertRaises(ValueError):validate_floor_ref(self.ref,bad)
    def test_floor_reference_frame_changed(self):
        bad=Intrinsics(320,240,260,260,160,120,'different_frame')
        with self.assertRaises(ValueError):validate_floor_ref(self.ref,bad)
    def test_floor_reference_focal_changed(self):
        bad=Intrinsics(320,240,300,260,160,120,self.k.frame_id)
        with self.assertRaises(ValueError):validate_floor_ref(self.ref,bad)
    def test_floor_reference_normal_nonunit(self):
        r=dict(self.ref,normal_camera=[0,0,3])
        with self.assertRaises(ValueError):validate_floor_ref(r,self.k)
    def test_floor_reference_negative_d(self):
        r=dict(self.ref,offset_m=-1)
        with self.assertRaises(ValueError):validate_floor_ref(r,self.k)
    def test_floor_only_rejected(self):
        d,*_=synthetic_scene(table=False)
        r=analyze(d,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.075)
        self.assertEqual(r['reason'],'NO_ELEVATED_SURFACE')
    def test_table_found(self):
        r=analyze(self.depth,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.075)
        self.assertEqual(r['status'],'GEOMETRIC_CANDIDATE_UNVERIFIED')
        self.assertTrue(.70<r['surface_candidates'][0]['height_above_floor_m']<.80)
    def test_table_geometry_not_nav(self):
        r=analyze(self.depth,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.075)
        self.assertFalse(r['navigation_ready']);self.assertFalse(r['placement_ready'])
        self.assertFalse(r['automatic_table_recognition']);self.assertIsNone(r['nav_goal'])
        self.assertFalse(r['surface_candidates'][0]['arm_collision_checked'])
    def test_missing_floor_rejected(self):
        yy,xx=np.mgrid[:self.k.height,:self.k.width]
        xyz=np.stack(((xx-self.k.cx)*self.depth/self.k.fx,(yy-self.k.cy)*self.depth/self.k.fy,self.depth),axis=-1)
        mask=np.abs(np.einsum('ijk,k->ij',xyz,self.n)+self.fd)<.04
        d=np.where(mask,np.nan,self.depth)
        r=analyze(d,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.075)
        self.assertEqual(r['reason'],'FLOOR_REFERENCE_NOT_OBSERVED')
    def test_camera_reference_offset_moved(self):
        moved=dict(self.ref,offset_m=self.fd+.11)
        r=analyze(self.depth,self.k,moved,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.075)
        self.assertIn(r['reason'],('FLOOR_REFERENCE_NOT_OBSERVED','FLOOR_REFERENCE_INCONSISTENT_OR_CAMERA_MOVED'))
    def test_low_chair_height_is_rejected_default(self):
        d,*_=synthetic_scene(table=False,chair_only=True)
        r=analyze(d,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.075)
        self.assertEqual(r['reason'],'NO_ELEVATED_SURFACE')
    def test_object_occlusion_not_filled_as_free_space(self):
        d,*_=synthetic_scene(table=True,object_on_table=True)
        r=analyze(d,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.075)
        self.assertTrue(r['surface_candidates'])
        self.assertFalse(r['surface_candidates'][0]['placement_ready'])
    def test_two_tables_can_be_separate_components(self):
        d,*_=synthetic_scene(table=True,second_table=True)
        r=analyze(d,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.075)
        self.assertGreaterEqual(len(r['surface_candidates']),2)
        self.assertNotEqual(r['surface_candidates'][0]['point_camera_m'],r['surface_candidates'][1]['point_camera_m'])
    def test_clearance_strict_rejection(self):
        r=analyze(self.depth,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.30)
        self.assertTrue(r['surface_candidates'])
        self.assertGreaterEqual(r['surface_candidates'][0]['proposed_clearance_from_unobserved_m'],.30)
    def test_low_valid_depth(self):
        d=np.full((240,320),np.nan,np.float32)
        r=analyze(d,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65)
        self.assertEqual(r['reason'],'INSUFFICIENT_VALID_DEPTH')
    def test_zero_height_band(self):
        with self.assertRaises(ValueError):analyze(self.depth,self.k,self.ref,min_height_m=1.1,max_height_m=.7)
    def test_gate_needs_multiple_frames(self):
        gate=FixedCameraTemporalGate(needed=3)
        r={'surface_candidates':[{'point_camera_m':[0,0,1]}],'visible_floor_confirmed':True}
        self.assertFalse(gate.update(r));self.assertFalse(gate.update(r));self.assertTrue(gate.update(r))
    def test_gate_reset_on_jump(self):
        gate=FixedCameraTemporalGate(needed=2)
        r={'surface_candidates':[{'point_camera_m':[0,0,1]}],'visible_floor_confirmed':True}
        gate.update(r);self.assertTrue(gate.update(r))
        r['surface_candidates'][0]['point_camera_m']=[.4,0,1]
        self.assertFalse(gate.update(r))
    def test_gate_reset_when_floor_lost(self):
        gate=FixedCameraTemporalGate(needed=2)
        r={'surface_candidates':[{'point_camera_m':[0,0,1]}],'visible_floor_confirmed':True}
        gate.update(r);self.assertTrue(gate.update(r))
        r['visible_floor_confirmed']=False
        self.assertFalse(gate.update(r))
    def test_normal_angle(self):
        self.assertAlmostEqual(normal_angle_deg(np.array([1,0,0]),np.array([0,1,0])),90)


if __name__=='__main__':unittest.main()
