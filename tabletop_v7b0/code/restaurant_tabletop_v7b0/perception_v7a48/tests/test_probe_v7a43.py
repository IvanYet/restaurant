"""v7A.4.3 audit-only probe and challenge classifier tests."""
import json, tempfile, unittest
from pathlib import Path
import numpy as np
from probe_v7a43 import roi_rgb_changed,load_probe,SCHEMA,sha
from inspect_probe_v7a43 import inspect

class TestProbeROI(unittest.TestCase):
    def test_empty_roi(self):
        m=np.zeros((80,100),np.uint8)
        self.assertEqual(0,roi_rgb_changed(m,[50,40]))
    def test_center_changes(self):
        m=np.zeros((80,100),np.uint8)
        m[35:45,45:55]=1
        self.assertEqual(100,roi_rgb_changed(m,(50,40)))
    def test_outside_roi_not_counted(self):
        m=np.zeros((80,100),np.uint8)
        m[1:9,1:9]=1
        self.assertEqual(0,roi_rgb_changed(m,[50,40]))
    def test_invalid_mask(self):
        with self.assertRaises(ValueError):roi_rgb_changed(np.zeros((10,10,3)),[5,5])
    def test_offscreen_pixel(self):
        with self.assertRaises(ValueError):roi_rgb_changed(np.zeros((10,10)),[11,5])

class TestProbeStaleness(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.d=Path(self.tmp.name)
        for name in ('floor','rgb','anchor'):(self.d/name).write_text('a')
        self.probe={
            'schema':SCHEMA,'reference_point_camera_m':[0.,0.,1.],
            'floor_reference_sha256':sha(self.d/'floor'),
            'rgb_reference_meta_sha256':sha(self.d/'rgb'),
            'table_anchor_sha256':sha(self.d/'anchor')}
        (self.d/'probe.json').write_text(json.dumps(self.probe))
    def tearDown(self):self.tmp.cleanup()
    def test_matching_input(self):
        self.assertEqual('restaurant_v7a43_reference_probe',load_probe(
            self.d/'probe.json',self.d/'anchor',self.d/'floor',self.d/'rgb')['schema'])
    def test_modified_anchor_rejected(self):
        (self.d/'anchor').write_text('changed')
        with self.assertRaisesRegex(ValueError,'STALE_PROBE'):
            load_probe(self.d/'probe.json',self.d/'anchor',self.d/'floor',self.d/'rgb')
    def test_invalid_point_rejected(self):
        self.probe['reference_point_camera_m']=[0,0,-1]
        (self.d/'probe.json').write_text(json.dumps(self.probe))
        with self.assertRaisesRegex(ValueError,'INVALID_REFERENCE_PROBE_XYZ'):
            load_probe(self.d/'probe.json',self.d/'anchor',self.d/'floor',self.d/'rgb')

class TestChallengeInspector(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.d=Path(self.tmp.name)
        self.probe=self.d/'probe.json'
        self.probe.write_text(json.dumps({'reference_point_camera_m':[0.,0.,1.]}))
        (self.d/'summary.json').write_text(json.dumps({'schema':'test'}))
    def tearDown(self):self.tmp.cleanup()
    def write_run(self,passed,changed=120,frames=35):
        rows=[]
        for _ in range(frames):
            rows.append(dict(rgb_pairing_status='PAIRED_RGB_DEPTH',reference_probe={
                'evaluated':True,'probe_passes_current_clearance':passed},
                primary_candidate={'candidate_point_camera_m':[.20,0,1.]},
                probe_rgb_changed_pixels_30px=changed,
                stable_candidate_this_frame=True))
        (self.d/'diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    def test_empty_eligible(self):
        self.write_run(True,0)
        self.assertEqual('PASS_BASELINE_VISIBLY_ELIGIBLE',inspect(self.d,'empty',self.probe)['assessment'])
    def test_empty_rejected(self):
        self.write_run(False,0)
        self.assertEqual('FAIL_BASELINE_REJECTED_WITHOUT_OBJECT',inspect(self.d,'empty',self.probe)['assessment'])
    def test_opaque_rejected(self):
        self.write_run(False,200)
        self.assertEqual('PASS_BASELINE_REJECTED_CONDITIONAL_ON_OPERATOR_PLACEMENT',inspect(self.d,'opaque-on-point',self.probe)['assessment'])
    def test_transparent_still_eligible(self):
        self.write_run(True,200)
        self.assertEqual('FAIL_BASELINE_STILL_ELIGIBLE_WHILE_OPERATOR_REPORTS_OCCUPIED',inspect(self.d,'transparent-on-point',self.probe)['assessment'])
    def test_missing_rgb_change_inconclusive(self):
        self.write_run(False,0)
        self.assertEqual('INCONCLUSIVE_NO_STRONG_RGB_CHANGE_AT_PROBE',inspect(self.d,'transparent-on-point',self.probe)['assessment'])
    def test_too_few_frames_inconclusive(self):
        self.write_run(False,200,frames=3)
        self.assertEqual('INCONCLUSIVE_INSUFFICIENT_PAIRED_PROBE_FRAMES',inspect(self.d,'opaque-on-point',self.probe)['assessment'])

if __name__=='__main__':unittest.main()
