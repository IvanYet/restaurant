import unittest
import numpy as np
from geometry_v7a import Intrinsics
from placement_v7a2 import PlacementParams,analyze_placement,CandidateTemporalGate
from synthetic_v7a import synthetic_scene


def scene(**kw):
    depth,k,n,d=synthetic_scene(**kw)
    ref={'schema':'restaurant_v7a_floor_reference','camera':k.as_dict(),
         'normal_camera':n.tolist(),'offset_m':d}
    return depth,k,ref


class TestPlacement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blank=analyze_placement(*scene())
        cls.bottle=analyze_placement(*scene(object_on_table=True))
        cls.no_table=analyze_placement(*scene(table=False))
        cls.low_chair=analyze_placement(*scene(table=False,chair_only=True))
        cls.double=analyze_placement(*scene(second_table=True))

    def test_empty_has_candidate(self):
        self.assertEqual(self.blank['status'],'FREE_PATCH_CANDIDATE_UNVERIFIED')

    def test_bottle_has_candidate(self):
        self.assertEqual(self.bottle['status'],'FREE_PATCH_CANDIDATE_UNVERIFIED')

    def test_bottle_cluster_found(self):
        self.assertGreater(self.bottle['primary_candidate']['foreground_obstacle_cells'],20)

    def test_bottle_exclusion_reduces_area(self):
        self.assertLess(self.bottle['primary_candidate']['safe_candidate_area_m2'],
                        self.blank['primary_candidate']['safe_candidate_area_m2'])

    def test_obstacle_clearance(self):
        p=self.bottle['primary_candidate']
        self.assertGreaterEqual(p['candidate_obstacle_clearance_m']+.001,p['required_obstacle_clearance_m'])

    def test_edge_clearance(self):
        for r in (self.blank,self.bottle):
            p=r['primary_candidate']
            self.assertGreaterEqual(p['candidate_edge_clearance_m']+.001,p['required_edge_clearance_m'])

    def test_no_false_floor(self):
        self.assertEqual(self.no_table['status'],'NO_SAFE_CANDIDATE')
        self.assertEqual(self.no_table['geometric_surface_count'],0)

    def test_no_false_chair(self):
        self.assertEqual(self.low_chair['status'],'NO_SAFE_CANDIDATE')

    def test_multiple_surfaces(self):
        self.assertGreaterEqual(self.double['geometric_surface_count'],1)

    def test_candidate_camera_frame(self):
        self.assertEqual(self.blank['frame_id'],'camera_color_optical_frame')
        self.assertEqual(len(self.blank['primary_candidate']['candidate_point_camera_m']),3)

    def test_refuses_semantic_labels(self):
        for r in (self.blank,self.bottle,self.double):
            self.assertFalse(r['automatic_table_recognition'])
            self.assertFalse(r['table_verified'])
            self.assertFalse(r['object_identity_verified'])

    def test_refuses_robot_outputs(self):
        for r in (self.blank,self.bottle,self.no_table):
            self.assertFalse(r['navigation_ready'])
            self.assertFalse(r['placement_ready'])
            self.assertFalse(r['arm_safe'])
            self.assertIsNone(r['nav_goal'])
            self.assertIsNone(r['map_pose'])

    def test_obstacle_not_identified_semantically(self):
        self.assertIn('NOT_SEMANTIC',self.bottle['primary_candidate']['object_detection_method'])

    def test_unobserved_regions_not_free(self):
        self.assertFalse(self.blank['primary_candidate']['depth_unknown_as_free'])

    def test_required_dimensions(self):
        self.assertIn('safe_candidate_area_m2',self.blank['primary_candidate'])
        self.assertIn('candidate_pixel_xy',self.blank['primary_candidate'])

    def test_stricter_footprint_reduces_free_area(self):
        d,k,ref=scene()
        r=analyze_placement(d,k,ref,params=PlacementParams(object_radius_m=.09,edge_margin_m=.13))
        self.assertLess(r['primary_candidate']['safe_candidate_area_m2'],self.blank['primary_candidate']['safe_candidate_area_m2'])

    def test_no_safe_when_footprint_cannot_fit(self):
        d,k,ref=scene(object_on_table=True)
        r=analyze_placement(d,k,ref,params=PlacementParams(object_radius_m=.12,edge_margin_m=.20))
        self.assertEqual(r['status'],'NO_SAFE_CANDIDATE')

    def test_missing_depth_hole_is_not_selected(self):
        d,k,ref=scene()
        d[95:155,170:245]=np.nan
        r=analyze_placement(d,k,ref)
        if r['primary_candidate'] is not None:
            cx,cy=r['primary_candidate']['candidate_pixel_xy']
            self.assertFalse(170<=cx<245 and 95<=cy<155)

    def test_missing_depth_reduces_clear_region(self):
        d,k,ref=scene()
        d[95:155,170:245]=np.nan
        r=analyze_placement(d,k,ref)
        if r['primary_candidate'] is not None:
            self.assertLess(r['primary_candidate']['safe_candidate_area_m2'],
                            self.blank['primary_candidate']['safe_candidate_area_m2'])

    def test_bad_intrinsics_rejected(self):
        d,k,ref=scene()
        bad=Intrinsics(k.width,k.height,k.fx*1.4,k.fy,k.cx,k.cy)
        with self.assertRaises(ValueError):analyze_placement(d,bad,ref)

    def test_invalid_params_rejected(self):
        with self.assertRaises(ValueError):PlacementParams(grid_m=0).validate()
        with self.assertRaises(ValueError):PlacementParams(object_radius_m=-1).validate()

    def test_temporal_four_consistent(self):
        gate=CandidateTemporalGate(required_frames=4)
        self.assertFalse(gate.update(self.blank))
        self.assertFalse(gate.update(self.blank))
        self.assertFalse(gate.update(self.blank))
        self.assertTrue(gate.update(self.blank))

    def test_temporal_missing_resets(self):
        gate=CandidateTemporalGate(required_frames=2)
        gate.update(self.blank);self.assertTrue(gate.update(self.blank))
        self.assertFalse(gate.update(self.no_table))
        self.assertFalse(gate.update(self.blank))

    def test_temporal_large_change_resets(self):
        gate=CandidateTemporalGate(required_frames=2,max_jump_m=.01)
        gate.update(self.blank)
        self.assertFalse(gate.update(self.bottle))

    def test_temporal_reset_for_height_change(self):
        gate=CandidateTemporalGate(required_frames=2)
        gate.update(self.blank)
        other={**self.blank, 'primary_candidate':{**self.blank['primary_candidate'],'surface_height_m':.95}}
        self.assertFalse(gate.update(other))

    def test_schema(self):
        self.assertEqual(self.blank['schema'],'restaurant_v7a2_placement_diagnostic')

    def test_surface_contains_height(self):
        self.assertAlmostEqual(self.blank['primary_candidate']['surface_height_m'],.76,places=2)

    def test_labeled_candidate_not_safe(self):
        self.assertFalse(self.blank['primary_candidate']['placement_ready'])
        self.assertFalse(self.blank['primary_candidate']['arm_reachable_verified'])


if __name__=='__main__':unittest.main()
