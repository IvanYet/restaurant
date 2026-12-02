"""Static-camera review safeguard tests. No identity re-identification claims."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from customer_calls_v2 import CallRegister
from wave_logic_v2 import Event


def ev(tid=1, xy=(100, 100, 400, 500), t=1.0):
    return Event(tid, 'WAVING_CANDIDATE', 'right', t, xy, .91,
                 (190, 100), (250, 220), .8, 2)

class ReviewGateTests(unittest.TestCase):
    def test_same_region_different_tracklets_quarantined_static(self):
        c=CallRegister()
        first, review=c.triage_candidate(ev(),'camera','a.jpg',True)
        self.assertEqual(first.call_id,'call_0001')
        self.assertIsNone(review)
        other, review=c.triage_candidate(ev(tid=40, xy=(125,110,415,500),t=4.0),'camera','b.jpg',True)
        self.assertIsNone(other)
        self.assertEqual(review['prior_call_id'],'call_0001')
        self.assertEqual(len(c.active()),1)
        self.assertEqual(len(c.reviews()),1)
        self.assertFalse(review['identity_verified'])
        self.assertFalse(review['navigation_ready'])

    def test_different_regions_are_independent_pending_candidates(self):
        c=CallRegister()
        c.triage_candidate(ev(), 'camera','a.jpg',True)
        second, review = c.triage_candidate(ev(tid=2,xy=(550,100,850,500)), 'camera','b.jpg',True)
        self.assertEqual(second.call_id,'call_0002')
        self.assertIsNone(review)
        self.assertEqual(len(c.active()),2)

    def test_static_guard_requires_explicit_flag(self):
        c=CallRegister()
        c.triage_candidate(ev(),'camera','a.jpg',False)
        second, review=c.triage_candidate(ev(tid=30),'camera','b.jpg',False)
        self.assertEqual(second.call_id,'call_0002')
        self.assertIsNone(review)

    def test_same_tracklet_is_not_duplicate_record(self):
        c=CallRegister()
        c.triage_candidate(ev(),'camera','a.jpg',True)
        second, review=c.triage_candidate(ev(tid=1,t=4),'camera','b.jpg',True)
        self.assertIsNone(second)
        self.assertIsNone(review)
        self.assertEqual(len(c.active()),1)

    def test_review_was_not_acknowledgement_or_identity_claim(self):
        c=CallRegister()
        c.triage_candidate(ev(),'camera','a.jpg',True)
        c.triage_candidate(ev(tid=2,t=5),'camera','b.jpg',True)
        self.assertFalse(c.active()[0]['acknowledged'])
        self.assertFalse(c.active()[0]['identity_verified'])
        self.assertEqual(c.active()[0]['snapshot_path'],'a.jpg')

if __name__=='__main__':
    unittest.main()
