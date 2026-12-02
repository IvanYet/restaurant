import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wave_logic_v2 import Detection, WaveDetector, swing_stats, valid_raised_sides

BOX = (80., 55., 310., 370.)

def sample(x=0.0, raised=True, side='right', conf=0.99, shift=0):
    kp = [(0., 0., 0.) for _ in range(17)]
    kp[5] = (130. + shift, 150., conf)
    kp[6] = (190. + shift, 150., conf)
    kp[9] = (105. + shift, 195., conf)
    kp[10] = (220. + shift + x * 60., 105. if raised else 195., conf)
    if side == 'left':
        kp[9] = (95. + shift + x * 60., 105. if raised else 195., conf)
        kp[10] = (220. + shift, 195., conf)
    return Detection(tuple(v + shift if i % 2 == 0 else v for i, v in enumerate(BOX)), kp, 0.94)

class WaveTests(unittest.TestCase):
    def test_no_raised_arms(self):
        wd=WaveDetector()
        events=[]
        for i in range(35):
            events += wd.update([sample(raised=False)], i*0.10)
        self.assertEqual(events, [])

    def test_held_hand_is_not_wave(self):
        wd=WaveDetector()
        events=[]
        for i in range(35):
            events += wd.update([sample(x=0.0)], i*0.10)
        types=[e.event_type for e in events]
        self.assertEqual(types.count('RAISED_HAND_CANDIDATE'), 1)
        self.assertEqual(types.count('WAVING_CANDIDATE'), 0)

    def test_actual_wave_detected(self):
        wd=WaveDetector()
        xs=[0, .1, .3, .6, .9, .6, .25, -.05, -.4, -.8, -.45, -.1, .3, .75, .4, 0, -.4, -.8, -.5]
        events=[]
        for i, x in enumerate(xs):
            events += wd.update([sample(x=x)], i*0.10)
        self.assertIn('WAVING_CANDIDATE', [e.event_type for e in events])
        self.assertEqual([e.event_type for e in events].count('WAVING_CANDIDATE'),1)

    def test_noise_not_wave(self):
        wd=WaveDetector()
        events=[]
        for i in range(40):
            events += wd.update([sample(x=(.05 if i%2 else -.05))], i*.1)
        self.assertNotIn('WAVING_CANDIDATE', [e.event_type for e in events])

    def test_shoulders_move_together_not_wave(self):
        wd=WaveDetector()
        events=[]
        shifts=[0,3,8,12,15,12,8,3,0,-4,-10,-13,-9,0]*2
        for i, dx in enumerate(shifts):
            events += wd.update([sample(x=0,shift=dx)], i*.10)
        self.assertNotIn('WAVING_CANDIDATE', [e.event_type for e in events])

    def test_low_confidence_suppressed(self):
        wd=WaveDetector()
        events=[]
        for i in range(30):
            events += wd.update([sample(x=2*(i%2)-1,conf=.15)], i*.1)
        self.assertEqual(events, [])

    def test_gap_clears_motion_history(self):
        wd=WaveDetector()
        events=[]
        for i,x in enumerate([0,.6,.9,.4,0,-.7]):
            events += wd.update([sample(x=x)],i*.1)
        events += wd.update([sample(x=.7)],1.4)
        self.assertNotIn('WAVING_CANDIDATE',[e.event_type for e in events])

    def test_rearm_after_hand_lowered(self):
        wd=WaveDetector()
        events=[]
        t=0.
        for _ in range(12):
            events += wd.update([sample()],t); t+=.1
        for _ in range(8):
            events += wd.update([sample(raised=False)],t); t+=.1
        for _ in range(12):
            events += wd.update([sample()],t); t+=.1
        self.assertEqual([e.event_type for e in events].count('RAISED_HAND_CANDIDATE'),2)

    def test_two_people_independent(self):
        wd=WaveDetector()
        events=[]
        # distinct far boxes to avoid matching
        def second():
            d=sample(raised=False)
            return Detection((450.,55.,680.,370.),[(x+370,y,c) for x,y,c in d.keypoints], .94)
        for i in range(12):
            events += wd.update([sample(),second()],i*.1)
        self.assertEqual(len(events),1)
        self.assertEqual(events[0].tracklet_id,1)

    def test_overlapping_people_ignored(self):
        wd=WaveDetector()
        events=[]
        for i in range(15):
            a=sample()
            b=Detection((a.bbox[0]+8,a.bbox[1],a.bbox[2]+8,a.bbox[3]),a.keypoints,a.confidence)
            events += wd.update([a,b],i*.1)
        self.assertEqual(events,[])
        self.assertGreater(wd.ambiguous_associations,0)

    def test_invalid_timestamps(self):
        wd=WaveDetector()
        wd.update([],1.0)
        with self.assertRaises(ValueError): wd.update([],1.0)

    def test_basic_swing(self):
        n, amp = swing_stats([0,.5,1,.6,0,-.5,-1,-.5,0,.5,1,1,1],.25)
        self.assertGreaterEqual(n,2)
        self.assertGreaterEqual(amp,1.5)

    def test_missing_keypoints(self):
        self.assertEqual(valid_raised_sides([]),{})

if __name__=='__main__':
    unittest.main()
