import unittest
from workspace_audit_v7a47 import passes_criterion,rank_candidates,min_separation_m

class TestWorkspaceAudit(unittest.TestCase):
    def test_nine_of_ten(self):
        self.assertTrue(passes_criterion({'sample_frames':10,'accepted_fraction':.9}))
    def test_short_recording_rejected(self):
        self.assertFalse(passes_criterion({'sample_frames':7,'accepted_fraction':1.}))
    def test_under_90_rejected(self):
        self.assertFalse(passes_criterion({'sample_frames':10,'accepted_fraction':.8}))
    def test_min_separation(self):
        self.assertAlmostEqual(min_separation_m([.2,0,0],[[0,0,0],[.1,0,0]]),.1)
    def test_rank(self):
        rows=[{'pixel_xy':[1,2],'sample_frames':10,'accepted_fraction':1.,'min_separation_m':.09},
              {'pixel_xy':[3,4],'sample_frames':10,'accepted_fraction':1.,'min_separation_m':.15},
              {'pixel_xy':[5,6],'sample_frames':10,'accepted_fraction':.8,'min_separation_m':.25}]
        self.assertEqual([r['pixel_xy'] for r in rank_candidates(rows)],[[3,4]])

if __name__=='__main__':unittest.main()
