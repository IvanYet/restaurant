import unittest
from collections import deque
from tempfile import TemporaryDirectory
from pathlib import Path
import json
from wave_logic_v2 import Track, WaveDetector, Observation
from pose_quality_v31 import quality_of, summarize_jsonl


def kps(left_wrist=.90,right_wrist=.90):
    p=[(0.,0.,.9) for _ in range(17)]
    p[5]=(100.,100.,.9);p[6]=(160.,100.,.9)
    p[9]=(100.,60.,left_wrist);p[10]=(160.,150.,right_wrist)
    return p


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.det=WaveDetector()

    def test_one_low_wrist_can_still_wave_other(self):
        tr=Track(23,(0,0,230,230),0,.8,kps(right_wrist=.2))
        q=quality_of(tr,'RAISING',self.det)
        self.assertTrue(q['one_hand_eligible_with_other_wrist_unreliable'])
        self.assertEqual(q['raised_sides_eligible'],['left'])
        self.assertIn('RIGHT_WRIST_LOW_CONFIDENCE',q['quality_issues'])

    def test_low_both_shoulders_blocks_gesture(self):
        k=kps();k[5]=(100,100,.1)
        tr=Track(1,(0,0,230,230),0,.8,k)
        q=quality_of(tr,'POSE_UNCERTAIN',self.det)
        self.assertFalse(q['raised_sides_eligible'])
        self.assertIn('LEFT_SHOULDER_LOW_CONFIDENCE',q['quality_issues'])

    def test_wave_history_readonly(self):
        tr=Track(2,(0,0,230,230),0,.8,kps())
        for i,x in enumerate([-.5,-.1,.2,.4,.3,.0,-.4,-.1,.4]):
            tr.history['left'].append(Observation(i*.1,x))
        before=list(tr.history['left'])
        q=quality_of(tr,'HAND_RAISED',self.det)
        self.assertEqual(len(tr.history['left']),len(before))
        self.assertEqual(q['wave_history']['left']['observations'],9)
        self.assertTrue(q['wave_history']['left']['enough_samples'])

    def test_summary(self):
        tr=Track(2,(0,0,230,230),0,.8,kps())
        q=quality_of(tr,'HAND_RAISED',self.det)
        with TemporaryDirectory() as td:
            p=Path(td)/'pose_quality_v31.jsonl'
            p.write_text(json.dumps({'tracks':[q]})+'\n')
            summ=summarize_jsonl(p)
            self.assertEqual(summ['tracks'][0]['observations'],1)
            self.assertEqual(summ['frames_logged'],1)

    def test_nonfinite_keypoint_doesnt_crash(self):
        k=kps();k[9]=(float('nan'),10,.8)
        q=quality_of(Track(3,(0,0,230,230),0,.8,k),'POSE_UNCERTAIN',self.det)
        self.assertIn('LEFT_WRIST_NONFINITE',q['quality_issues'])
        self.assertEqual(q['raised_sides_eligible'],[])

if __name__=='__main__':unittest.main()
