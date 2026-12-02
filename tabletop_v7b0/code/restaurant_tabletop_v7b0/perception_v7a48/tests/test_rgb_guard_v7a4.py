"""v7A.4 RGB baseline / conservative change gating, synthetic lab scenarios."""
import json, tempfile, unittest
from pathlib import Path
import cv2
import numpy as np
from geometry_v7a import Intrinsics
from synthetic_v7a import synthetic_scene
from placement_v7a4 import analyze_placement, PlacementContinuityTracker
from rgb_guard_v7a4 import (change_mask,ConservativeObstacleMemory,load_reference,
                             save_reference,reference_digest)

class TestRgbGuard(unittest.TestCase):
    def setUp(self):
        self.baseline=np.full((240,320,3),160,np.uint8)

    def test_unchanged_reference_has_no_foreground(self):
        mask,info=change_mask(self.baseline.copy(),self.baseline)
        self.assertEqual(info['status'],'RGB_COMPARISON_AVAILABLE_UNVERIFIED')
        self.assertEqual(mask.sum(),0)

    def test_opaque_object_change_is_detected(self):
        now=self.baseline.copy();cv2.rectangle(now,(125,110),(155,165),(4,4,4),-1)
        mask,info=change_mask(now,self.baseline)
        self.assertGreater(mask.sum(),1300)
        self.assertGreater(info['changed_pixels'],0)

    def test_small_change_cluster_is_filtered(self):
        now=self.baseline.copy();now[45:48,53:56]=0
        mask,_=change_mask(now,self.baseline)
        self.assertEqual(mask.sum(),0)

    def test_global_scene_change_is_rejected(self):
        now=np.zeros_like(self.baseline)
        mask,info=change_mask(now,self.baseline)
        self.assertIsNone(mask)
        self.assertEqual(info['status'],'SCENE_CHANGED_OR_CAMERA_MOVED')

    def test_no_rgb_must_be_rejected(self):
        mask,info=change_mask(None,self.baseline)
        self.assertIsNone(mask)
        self.assertEqual(info['status'],'RGB_NOT_AVAILABLE')

    def test_shape_mismatch_rejected(self):
        mask,info=change_mask(np.zeros((10,10,3),np.uint8),self.baseline)
        self.assertIsNone(mask)
        self.assertEqual(info['status'],'RGB_REFERENCE_SHAPE_MISMATCH')

    def test_invalid_guard_config(self):
        with self.assertRaises(ValueError):change_mask(self.baseline,self.baseline,delta=3)

    def test_memory_persists_temporary_missed_rgb_detection(self):
        mem=ConservativeObstacleMemory(3)
        a=np.zeros((4,5),np.uint8);a[1,1]=1
        self.assertEqual(mem.update(a).sum(),1)
        for _ in range(2):
            self.assertEqual(mem.update(np.zeros_like(a)).sum(),1)
        self.assertEqual(mem.update(np.zeros_like(a)).sum(),0)

    def test_memory_reset_on_missing(self):
        mem=ConservativeObstacleMemory()
        a=np.ones((5,5),np.uint8)
        mem.update(a);self.assertIsNone(mem.update(None))
        self.assertEqual(len(mem.history),0)

    def test_memory_resets_when_shape_changes(self):
        mem=ConservativeObstacleMemory()
        mem.update(np.ones((4,4),np.uint8))
        self.assertEqual(mem.update(np.zeros((5,5),np.uint8)).sum(),0)

    def test_memory_configuration_validation(self):
        with self.assertRaises(ValueError):ConservativeObstacleMemory(0)
        with self.assertRaises(ValueError):ConservativeObstacleMemory(13)

    def test_reference_storage_and_metadata_verification(self):
        k=Intrinsics(320,240,260.,260.,160.,120.)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);floor=root/'floor.json';floor.write_text('{"x":1}')
            im=root/'empty.png';mt=root/'empty.json'
            meta=save_reference([self.baseline.copy() for _ in range(8)],k,floor,im,mt)
            picture,loaded=load_reference(im,mt,k,floor)
            self.assertTrue(np.array_equal(picture,self.baseline))
            self.assertEqual(loaded['schema'],'restaurant_v7a4_rgb_reference')
            self.assertTrue(meta['not_usable_after_camera_motion'])
            with self.assertRaises(FileExistsError):
                save_reference([self.baseline.copy() for _ in range(8)],k,floor,im,mt)

    def test_changed_floor_reference_is_rejected(self):
        k=Intrinsics(320,240,260.,260.,160.,120.)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);floor=root/'floor.json';floor.write_text('a')
            im=root/'empty.png';mt=root/'empty.json'
            save_reference([self.baseline]*8,k,floor,im,mt)
            floor.write_text('b')
            with self.assertRaisesRegex(ValueError,'FLOOR_CALIBRATION_MISMATCH'):
                load_reference(im,mt,k,floor)

    def test_changed_camera_intrinsics_are_rejected(self):
        k=Intrinsics(320,240,260.,260.,160.,120.)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);floor=root/'floor.json';floor.write_text('a')
            im=root/'empty.png';mt=root/'empty.json'
            save_reference([self.baseline]*8,k,floor,im,mt)
            wrong=Intrinsics(320,240,266.,260.,160.,120.)
            with self.assertRaisesRegex(ValueError,'INTRINSICS_CHANGED'):
                load_reference(im,mt,wrong,floor)

    def test_unstable_reference_capture_is_rejected(self):
        k=Intrinsics(320,240,260.,260.,160.,120.)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);floor=root/'floor.json';floor.write_text('a')
            ims=[self.baseline.copy() for _ in range(5)]
            ims[0][:]=10
            with self.assertRaisesRegex(ValueError,'REFERENCE_SCENE_NOT_STABLE'):
                save_reference(ims,k,floor,root/'r.png',root/'r.json')

class TestRgbPlacement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.depth,cls.k,normal,offset=synthetic_scene()
        cls.ref={'schema':'restaurant_v7a_floor_reference','camera':cls.k.as_dict(),
                 'normal_camera':normal.tolist(),'offset_m':offset}
        cls.clean=analyze_placement(cls.depth,cls.k,cls.ref,height_min=.66,height_max=.82)

    def test_no_rgb_block_matches_original_geometry(self):
        no_block=analyze_placement(self.depth,self.k,self.ref,height_min=.66,height_max=.82,
                    additional_blocked_image_mask=np.zeros(self.depth.shape,np.uint8))
        self.assertEqual(no_block['status'],self.clean['status'])
        self.assertLess(np.linalg.norm(np.array(no_block['primary_candidate']['candidate_point_camera_m'])-
                                       np.array(self.clean['primary_candidate']['candidate_point_camera_m'])),.025)
        self.assertEqual(no_block['primary_candidate']['rgb_changed_obstacle_cells'],0)

    def test_rgb_object_blocks_original_proposal_even_when_depth_unchanged(self):
        point=self.clean['primary_candidate']['candidate_point_camera_m']
        xy=self.clean['primary_candidate']['candidate_pixel_xy']
        mask=np.zeros(self.depth.shape,np.uint8)
        cv2.circle(mask,tuple(xy),27,1,-1)
        guarded=analyze_placement(self.depth,self.k,self.ref,height_min=.66,height_max=.82,
                 preferred_point_camera_m=point,additional_blocked_image_mask=mask)
        self.assertGreater(guarded['primary_candidate']['rgb_changed_obstacle_cells'],0)
        self.assertFalse(guarded['primary_candidate']['preferred_point_revalidated'])
        self.assertGreater(np.linalg.norm(np.array(guarded['primary_candidate']['candidate_point_camera_m'])-
                                          np.array(point)),.08)
        self.assertFalse(guarded['placement_ready'])

    def test_wrong_rgb_mask_size_fails(self):
        with self.assertRaisesRegex(ValueError,'RGB_GUARD_MASK_SHAPE_MISMATCH'):
            analyze_placement(self.depth,self.k,self.ref,
                              additional_blocked_image_mask=np.zeros((22,33),np.uint8))

    def test_rgb_memory_cannot_instantly_unblock_after_missing_pixels(self):
        xy=self.clean['primary_candidate']['candidate_pixel_xy']
        mask=np.zeros(self.depth.shape,np.uint8);cv2.circle(mask,tuple(xy),27,1,-1)
        mem=ConservativeObstacleMemory(3)
        previous=None
        for current in [mask,np.zeros_like(mask),np.zeros_like(mask)]:
            blocked=mem.update(current)
            a=analyze_placement(self.depth,self.k,self.ref,height_min=.66,height_max=.82,
                                preferred_point_camera_m=previous,additional_blocked_image_mask=blocked)
            self.assertGreater(a['primary_candidate']['rgb_changed_obstacle_cells'],0)
            previous=a['primary_candidate']['candidate_point_camera_m']

    def test_unsafe_geometry_rejects_even_with_rgb(self):
        d,k,n,o=synthetic_scene(table=False)
        r={'schema':'restaurant_v7a_floor_reference','camera':k.as_dict(),
           'normal_camera':n.tolist(),'offset_m':o}
        res=analyze_placement(d,k,r,additional_blocked_image_mask=np.zeros(d.shape,np.uint8))
        self.assertEqual(res['status'],'NO_SAFE_CANDIDATE')

if __name__=='__main__':unittest.main()
