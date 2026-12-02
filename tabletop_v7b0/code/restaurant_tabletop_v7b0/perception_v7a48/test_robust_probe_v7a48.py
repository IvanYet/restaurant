import unittest
from robust_third_probe_v7a48 import rank
class TestRank(unittest.TestCase):
    def r(self,xy,accept,sep):
        return {'pixel_xy':list(xy),'sample_counts':{'empty':10,'restored':10},
                'acceptance_fractions':{'empty':accept[0]/10,'restored':accept[1]/10},
                'min_separation_m':sep}
    def test_both_good(self):
        self.assertEqual(rank([self.r((188,200),(10,10),.147)])[0]['pixel_xy'],[188,200])
    def test_one_run_bad(self):
        self.assertEqual(rank([self.r((348,210),(7,9),.18)]),[])
    def test_far_but_unreliable(self):
        r=rank([self.r((188,200),(10,10),.147),self.r((348,210),(7,9),.183)])
        self.assertEqual(r[0]['pixel_xy'],[188,200])
    def test_too_close(self):
        self.assertEqual(rank([self.r((200,210),(10,10),.06)]),[])
    def test_exact_threshold(self):
        self.assertEqual(len(rank([self.r((200,210),(10,10),.12)])),1)
    def test_95pct_requires_both_runs(self):
        self.assertEqual(rank([self.r((188,200),(9,10),.147)]),[])
    def test_strict_both_sides(self):
        self.assertEqual(rank([self.r((188,200),(10,9),.147)]),[])
    def test_prefer_more_separated(self):
        r=rank([self.r((198,200),(10,10),.133),self.r((188,200),(10,10),.147)])
        self.assertEqual(r[0]['pixel_xy'],[188,200])
    def test_missing_sample_counts(self):
        self.assertEqual(rank([{'pixel_xy':[1,2]}]),[])
    def test_empty(self):
        self.assertEqual(rank([]),[])
if __name__=='__main__':unittest.main()
