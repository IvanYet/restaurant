import unittest, json, pathlib, tempfile
import numpy as np
from alternate_probe_v7a46 import project_pixel_to_anchor_plane,build_probe,preview,audit_probe
from inspect_v7a46 import run_report
ROOT=pathlib.Path(__file__).resolve().parents[1]
class V7A46AlternateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.anchor=ROOT/'config/operator_table_anchor_05.json'
        cls.template=ROOT/'config/target_probe_v7a43_05.json'
        cls.meta=ROOT/'config/empty_table_rgb_v7a41_05.json'
        cls.floor=ROOT/'config/floor_v7a41_02.json'
        cls.rgb=ROOT/'config/empty_table_rgb_v7a41_05.png'
    def test_plane_projection_reprojects_pixel(self):
        a=json.loads(self.anchor.read_text()); x,y=(265,210)
        p=project_pixel_to_anchor_plane((x,y),a)
        c=a['camera']
        self.assertAlmostEqual(c['fx']*p[0]/p[2]+c['cx'],x,places=5)
        self.assertAlmostEqual(c['fy']*p[1]/p[2]+c['cy'],y,places=5)
        self.assertAlmostEqual(float((p-np.array(a['reference_point_camera_m']))@np.array(a['reference_normal_camera'])),0,places=5)
    def test_invalid_pixel_rejected(self):
        a=json.loads(self.anchor.read_text())
        with self.assertRaises(ValueError):project_pixel_to_anchor_plane((-1,210),a)
        with self.assertRaises(ValueError):project_pixel_to_anchor_plane((265,480),a)
    def test_distinct_probe_and_unsafe_flag(self):
        q=build_probe(self.anchor,self.template,(265,210))
        old=json.loads(self.template.read_text())
        self.assertEqual(q['reference_pixel_xy'],[265,210])
        self.assertGreater(float(np.linalg.norm(np.array(q['reference_point_camera_m'])-np.array(old['reference_point_camera_m']))),.09)
        self.assertFalse(q['arm_safe']);self.assertFalse(q['placement_ready'])
    def test_saved_ten_empty_pairs_pass(self):
        r=audit_probe(ROOT/'config/alternate_probe_v7a46_05.json',
            ROOT/'reference_samples/empty_table_05',floor_path=self.floor,
            anchor_path=self.anchor,rgb_path=self.rgb,meta_path=self.meta)
        self.assertEqual(r['samples'],10)
        self.assertEqual(r['probe_accepted'],10)
        self.assertTrue(r['passes_90pct_empty_replay'])
    def test_preview_and_partial_report(self):
        with tempfile.TemporaryDirectory() as d:
            out=pathlib.Path(d)/'preview.png'
            self.assertEqual(preview(self.rgb,self.template,ROOT/'config/alternate_probe_v7a46_05.json',out),str(out))
            self.assertTrue(out.exists())
            r=run_report(d)
            self.assertFalse(r['complete_challenge']);self.assertEqual(r['cases'],{})
if __name__=='__main__':unittest.main()
