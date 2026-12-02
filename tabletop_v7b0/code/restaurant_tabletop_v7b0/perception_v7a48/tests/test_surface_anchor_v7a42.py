"""Operator-selected camera-fixed surface gate tests."""
import copy,unittest
import numpy as np
from synthetic_v7a import synthetic_scene
from placement_v7a4 import analyze_placement as old_analyze
from placement_v7a42 import analyze_placement
from surface_anchor_v7a42 import compare_surface_to_anchor

class TestSurfaceAnchor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.depth,cls.k,n,o=synthetic_scene()
        cls.ref={'schema':'restaurant_v7a_floor_reference','camera':cls.k.as_dict(),
                 'normal_camera':n.tolist(),'offset_m':o}
        old=old_analyze(cls.depth,cls.k,cls.ref,height_min=.66,height_max=.82)
        cls.primary=old['primary_candidate']
        assert cls.primary is not None
        cls.anchor={'reference_point_camera_m':cls.primary['source_plane_point_camera_m'],
                    'reference_normal_camera':cls.primary['source_surface_normal_camera'],
                    'reference_height_m':cls.primary['surface_height_m'],
                    'reference_bbox_xyxy':cls.primary['observed_image_bbox_xyxy']}

    def test_anchored_surface_is_selected(self):
        a=analyze_placement(self.depth,self.k,self.ref,height_min=.66,height_max=.82,
                            surface_anchor=self.anchor)
        self.assertEqual(a['status'],'FREE_PATCH_CANDIDATE_UNVERIFIED')
        self.assertEqual(a['surface_anchor_status'],'MATCHED')
        self.assertGreaterEqual(a['anchor_matched_surface_count'],1)
        self.assertFalse(a['placement_ready'])

    def test_missing_anchor_does_not_fallback(self):
        a=analyze_placement(self.depth,self.k,self.ref,height_min=.66,height_max=.82)
        self.assertIsNone(a['primary_candidate'])
        self.assertEqual(a['reason'],'MISSING_OPERATOR_TABLE_ANCHOR')

    def test_wrong_anchor_does_not_fallback(self):
        wrong=copy.deepcopy(self.anchor)
        wrong['reference_point_camera_m']=[55.,55.,55.]
        a=analyze_placement(self.depth,self.k,self.ref,height_min=.66,height_max=.82,
                            surface_anchor=wrong)
        self.assertIsNone(a['primary_candidate'])
        self.assertEqual(a['reason'],'NO_SURFACE_MATCHES_OPERATOR_ANCHOR')
        self.assertTrue(all(x['status']=='REJECTED_NON_TARGET_SURFACE' for x in a['surface_assessments']))

    def test_distant_background_never_accepted(self):
        s={'point_camera_m':[2.,0.,4.],
           'surface_normal_camera':self.anchor['reference_normal_camera'],
           'height_above_floor_m':self.anchor['reference_height_m'],
           'observed_image_bbox_xyxy':self.anchor['reference_bbox_xyxy']}
        check=compare_surface_to_anchor(s,self.anchor)
        self.assertFalse(check['accepted'])
        self.assertGreater(check['center_distance_m'],1.0)

    def test_height_change_rejected(self):
        s={'point_camera_m':self.anchor['reference_point_camera_m'],
           'surface_normal_camera':self.anchor['reference_normal_camera'],
           'height_above_floor_m':self.anchor['reference_height_m']+.12,
           'observed_image_bbox_xyxy':self.anchor['reference_bbox_xyxy']}
        self.assertFalse(compare_surface_to_anchor(s,self.anchor)['accepted'])

    def test_bad_bbox_rejected(self):
        s={'point_camera_m':self.anchor['reference_point_camera_m'],
           'surface_normal_camera':self.anchor['reference_normal_camera'],
           'height_above_floor_m':self.anchor['reference_height_m'],
           'observed_image_bbox_xyxy':[0,0,20,20]}
        self.assertFalse(compare_surface_to_anchor(s,self.anchor)['accepted'])

class TestCommandLine(unittest.TestCase):
    def test_ordinary_detect_requires_anchor(self):
        import contextlib,io
        from restaurant_tabletop_v7a42 import parse_args
        args=['--ros','--mode','detect','--floor-reference','floor.json',
              '--rgb-reference','table.png','--rgb-reference-meta','table.json']
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):parse_args(args)

    def test_reference_capture_remains_available_without_anchor(self):
        from restaurant_tabletop_v7a42 import parse_args
        args=['--ros','--mode','capture-reference','--floor-reference','floor.json',
              '--rgb-reference','table.png','--rgb-reference-meta','table.json']
        self.assertIsNone(parse_args(args).table_anchor)
class TestAnchorReferenceIntegrity(unittest.TestCase):
    def setUp(self):
        import tempfile, pathlib, json
        from geometry_v7a import Intrinsics
        from rgb_guard_v7a4 import reference_digest
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=pathlib.Path(self.temp.name)
        self.floor=self.root/'floor.json';self.floor.write_text('valid-floor')
        self.meta=self.root/'meta.json';self.meta.write_text(json.dumps({'reference_rgb_sha256':'known-rgb'}))
        self.k=Intrinsics(640,480,390.,390.,320.,240.)
        self.anchor={'schema':'restaurant_v7a42_operator_surface_anchor',
                     'reference_point_camera_m':[0.1,0.1,1.],
                     'reference_normal_camera':[0.,1.,0.],
                     'reference_bbox_xyxy':[100,100,400,300],
                     'floor_reference_sha256':reference_digest(self.floor),
                     'rgb_reference_sha256':'known-rgb',
                     'camera':self.k.as_dict()}
        self.path=self.root/'anchor.json'
        self.path.write_text(json.dumps(self.anchor))

    def test_valid_references_pass(self):
        from surface_anchor_v7a42 import load_anchor
        self.assertEqual(load_anchor(self.path,self.k,self.floor,self.meta)['schema'],self.anchor['schema'])

    def test_modified_floor_reference_fail_closed(self):
        from surface_anchor_v7a42 import load_anchor
        self.floor.write_text('different floor')
        with self.assertRaisesRegex(ValueError,'FLOOR_REFERENCE_CHANGED'):
            load_anchor(self.path,self.k,self.floor,self.meta)

    def test_modified_rgb_reference_fail_closed(self):
        from surface_anchor_v7a42 import load_anchor
        self.meta.write_text('{"reference_rgb_sha256":"different"}')
        with self.assertRaisesRegex(ValueError,'RGB_REFERENCE_CHANGED'):
            load_anchor(self.path,self.k,self.floor,self.meta)

    def test_camera_intrinsics_change_fail_closed(self):
        from geometry_v7a import Intrinsics
        from surface_anchor_v7a42 import load_anchor
        wrong=Intrinsics(640,480,394.,390.,320.,240.)
        with self.assertRaisesRegex(ValueError,'CAMERA_INTRINSICS_CHANGED'):
            load_anchor(self.path,wrong,self.floor,self.meta)

if __name__=='__main__':unittest.main()
