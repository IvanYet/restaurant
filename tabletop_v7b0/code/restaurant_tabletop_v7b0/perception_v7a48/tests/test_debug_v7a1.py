import sys
import tempfile
import unittest
import json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from synthetic_v7a import synthetic_scene
from geometry_v7a import analyze,Intrinsics
from replay_debug_v7a1 import run

class InstrumentedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.depth,cls.k,cls.n,cls.fd=synthetic_scene(table=True)
        cls.ref=dict(schema='restaurant_v7a_floor_reference',camera=cls.k.as_dict(),
                     normal_camera=cls.n.tolist(),offset_m=cls.fd)

    def test_debug_has_height_evidence(self):
        r=analyze(self.depth,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.075)
        self.assertGreater(r['geometry_debug']['elevated_samples'],100)
        self.assertEqual(len(r['geometry_debug']['height_histogram']),10)
        self.assertGreater(r['geometry_debug']['fit_attempts'],0)

    def test_debug_extraction_strategy(self):
        r=analyze(self.depth,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.075)
        self.assertEqual(r['surface_candidates'][0]['extraction_strategy'],'global_ransac')

    def test_floor_only_has_zero_elevated(self):
        d,*_=synthetic_scene(table=False)
        r=analyze(d,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.075)
        self.assertEqual(r['geometry_debug']['elevated_samples'],0)

    def test_stratified_disable_retains_original_result(self):
        r=analyze(self.depth,self.k,self.ref,stride=3,min_floor_points=70,min_plane_points=65,min_clearance_m=.075,stratified_fallback=False)
        self.assertTrue(r['surface_candidates'])
        self.assertFalse(r['geometry_debug']['stratified_fallback_attempted'])

    def test_offline_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);samples=root/'samples';samples.mkdir()
            (root/'ref.json').write_text(json.dumps(self.ref))
            np.savez_compressed(samples/'depth_00001.npz',depth_m=self.depth,
               k_width=self.k.width,k_height=self.k.height,fx=self.k.fx,fy=self.k.fy,
               cx=self.k.cx,cy=self.k.cy,frame_id=self.k.frame_id,capture_stamp_s=1.0)
            result=run(samples,root/'ref.json',root/'out')
            self.assertEqual(len(result['samples']),1)
            self.assertTrue((root/'out'/'replay_report.json').is_file())
            self.assertIn('height_histogram',result['samples'][0]['with_height_band_fallback']['geometry_debug'])

if __name__=='__main__':unittest.main()
