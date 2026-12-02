"""Regression tests for v7A.3 current-frame validated placement hysteresis."""
import unittest
import numpy as np
from placement_v7a3 import analyze_placement, PlacementParams, PlacementContinuityTracker
from synthetic_v7a import synthetic_scene


def scene(**kw):
    depth,k,n,d=synthetic_scene(**kw)
    ref={'schema':'restaurant_v7a_floor_reference','camera':k.as_dict(),
         'normal_camera':n.tolist(),'offset_m':d}
    return depth,k,ref


class TestPlacementV7A3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.empty=scene()
        cls.bottle=scene(object_on_table=True)
        cls.floor=scene(table=False)

    def test_new_candidate_has_no_preference(self):
        d,k,ref=self.empty
        result=analyze_placement(d,k,ref)
        self.assertEqual(result['status'],'FREE_PATCH_CANDIDATE_UNVERIFIED')
        self.assertFalse(result['primary_candidate']['preferred_point_revalidated'])

    def test_revalidate_previous_location_against_current_frame(self):
        d,k,ref=self.bottle
        old=analyze_placement(d,k,ref)
        pt=old['primary_candidate']['candidate_point_camera_m']
        again=analyze_placement(d,k,ref,preferred_point_camera_m=pt)
        p=again['primary_candidate']
        self.assertTrue(p['preferred_point_revalidated'])
        self.assertEqual(p['selection_method'],'REVALIDATED_PREVIOUS_FREE_CELL')
        self.assertLess(np.linalg.norm(np.array(pt)-p['candidate_point_camera_m']),.03)
        self.assertGreaterEqual(p['candidate_edge_clearance_m']+.001,p['required_edge_clearance_m'])
        self.assertGreaterEqual(p['candidate_obstacle_clearance_m']+.001,p['required_obstacle_clearance_m'])

    def test_reject_preferred_point_off_table(self):
        d,k,ref=self.bottle
        result=analyze_placement(d,k,ref,preferred_point_camera_m=[80,50,0.4])
        self.assertFalse(result['primary_candidate']['preferred_point_revalidated'])

    def test_reject_preferred_point_wrong_plane(self):
        d,k,ref=self.bottle
        initial=analyze_placement(d,k,ref)
        point=np.asarray(initial['primary_candidate']['candidate_point_camera_m'])
        normal=np.asarray(initial['primary_candidate']['source_surface_normal_camera'])
        result=analyze_placement(d,k,ref,preferred_point_camera_m=(point+.10*normal).tolist())
        self.assertFalse(result['primary_candidate']['preferred_point_revalidated'])

    def test_reject_nonfinite_preference(self):
        d,k,ref=self.bottle
        result=analyze_placement(d,k,ref,preferred_point_camera_m=[float('nan'),0,1])
        self.assertFalse(result['primary_candidate']['preferred_point_revalidated'])

    def test_tracker_held_candidate_current_frame_only(self):
        d,k,ref=self.bottle
        track=PlacementContinuityTracker(required_frames=4)
        states=[]
        for _ in range(8):
            r=analyze_placement(d,k,ref,preferred_point_camera_m=track.preferred_point_camera_m)
            r.update(track.update(r));states.append(r)
        self.assertEqual(sum(r['stable_candidate_this_frame'] for r in states),5)
        self.assertFalse(states[2]['stable_candidate_this_frame'])
        self.assertTrue(states[-1]['stable_candidate_this_frame'])
        self.assertEqual(states[-1]['stable_point_camera_m'],states[-1]['primary_candidate']['candidate_point_camera_m'])
        self.assertFalse(states[-1]['placement_ready'])
        self.assertFalse(states[-1]['arm_safe'])

    def test_tracker_rejects_floor_only_next_frame(self):
        d,k,ref=self.bottle
        track=PlacementContinuityTracker(required_frames=2)
        for _ in range(2):
            r=analyze_placement(d,k,ref,preferred_point_camera_m=track.preferred_point_camera_m)
            r.update(track.update(r))
        self.assertTrue(r['stable_candidate_this_frame'])
        d,k,ref=self.floor
        zero=analyze_placement(d,k,ref,preferred_point_camera_m=track.preferred_point_camera_m)
        zero.update(track.update(zero))
        self.assertFalse(zero['stable_candidate_this_frame'])
        self.assertIsNone(zero['stable_point_camera_m'])
        self.assertIsNone(track.preferred_point_camera_m)

    def test_tracker_restarts_after_new_far_point(self):
        d,k,ref=self.bottle
        t=PlacementContinuityTracker(required_frames=2)
        a=analyze_placement(d,k,ref);t.update(a)
        a=analyze_placement(d,k,ref,preferred_point_camera_m=t.preferred_point_camera_m)
        self.assertTrue(t.update(a)['stable_candidate_this_frame'])
        far=analyze_placement(d,k,ref)
        far['primary_candidate']=dict(far['primary_candidate'])
        far['primary_candidate']['candidate_point_camera_m']=[2,2,2]
        far['primary_candidate']['preferred_point_revalidated']=False
        out=t.update(far)
        self.assertFalse(out['stable_candidate_this_frame'])
        self.assertEqual(out['consecutive_verified_frames'],1)

    def test_surface_height_change_restarts(self):
        d,k,ref=self.bottle
        t=PlacementContinuityTracker(required_frames=2)
        r=analyze_placement(d,k,ref);t.update(r)
        other=analyze_placement(d,k,ref,preferred_point_camera_m=t.preferred_point_camera_m)
        other['primary_candidate']=dict(other['primary_candidate'])
        other['primary_candidate']['surface_height_m']+=0.1
        self.assertFalse(t.update(other)['stable_candidate_this_frame'])

    def test_semantic_and_navigation_flags_always_false(self):
        d,k,ref=self.bottle
        r=analyze_placement(d,k,ref)
        self.assertFalse(r['automatic_table_recognition'])
        self.assertFalse(r['table_verified'])
        self.assertFalse(r['placement_ready'])
        self.assertFalse(r['navigation_ready'])
        self.assertIsNone(r['nav_goal'])
        self.assertIsNone(r['map_pose'])

    def test_conservative_when_object_footprint_large(self):
        d,k,ref=self.bottle
        r=analyze_placement(d,k,ref,params=PlacementParams(object_radius_m=.12,edge_margin_m=.20))
        self.assertEqual(r['status'],'NO_SAFE_CANDIDATE')
        self.assertIsNone(r['primary_candidate'])

    def test_invalid_tracking_params(self):
        with self.assertRaises(ValueError):PlacementContinuityTracker(required_frames=1)
        with self.assertRaises(ValueError):PlacementContinuityTracker(max_step_m=0)

if __name__=='__main__': unittest.main()
