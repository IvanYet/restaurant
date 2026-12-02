"""Bounded-wait checks including delayed exact matches and fail-closed behavior."""
import sys
import time
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restaurant_table_v4 import get_args, match_with_bounded_wait

class Cache:
    def __init__(self, matches_after=0, failure_reason='DEPTH_TIMESTAMP_MISMATCH'):
        self.calls=0
        self.matches_after=matches_after
        self.failure_reason=failure_reason
    def match(self, *args, **kwargs):
        self.calls+=1
        if self.matches_after and self.calls>=self.matches_after:
            return object(), 'OK'
        return None, self.failure_reason

class WaitTests(unittest.TestCase):
    def invoke(self, cache, wait=.05, age=.4):
        return match_with_bounded_wait(cache,1.,'camera_color_optical_frame',640,480,
          arrival_monotonic=time.monotonic(),max_age=age,tolerance_s=.015,wait_s=wait)
    def test_retries_for_late_exact_match(self):
        c=Cache(matches_after=4)
        m,r,d,rescue=self.invoke(c)
        self.assertIsNotNone(m); self.assertTrue(rescue)
        self.assertEqual(r,'OK');self.assertGreaterEqual(c.calls,4)
    def test_expires_without_match(self):
        c=Cache()
        m,r,d,rescue=self.invoke(c,wait=.02)
        self.assertIsNone(m);self.assertFalse(rescue)
        self.assertEqual(r,'DEPTH_TIMESTAMP_MISMATCH')
        self.assertLess(d,.15)
    def test_no_wait_if_nonretryable_reason(self):
        c=Cache(failure_reason='CALIBRATION_FRAME_OR_SIZE_MISMATCH')
        m,r,d,rescue=self.invoke(c)
        self.assertEqual(c.calls,1);self.assertEqual(d,0)
    def test_zero_wait_behaves_as_original(self):
        c=Cache(matches_after=2)
        m,r,d,rescue=self.invoke(c,wait=0)
        self.assertIsNone(m);self.assertEqual(c.calls,1)
    def test_depth_gap_stays_strict(self):
        a=get_args(['--ros','--depth-wait','.09'])
        self.assertEqual(a.max_depth_gap,.015)
        self.assertEqual(a.depth_wait,.09)
if __name__=='__main__':unittest.main()
