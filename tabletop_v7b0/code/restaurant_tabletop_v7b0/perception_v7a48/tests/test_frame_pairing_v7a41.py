"""Callback-time RGB/depth pairing tests; no ROS or camera required."""
import unittest
from frame_pairing_v7a41 import SensorFrame,CallbackTimePairer


def frame(t,arrival,frame_id='camera_color_optical_frame',width=640,height=480,payload=None):
    return SensorFrame(float(t),frame_id,width,height,payload if payload is not None else (t,arrival),float(arrival))


class TestCallbackPairs(unittest.TestCase):
    def test_depth_first_then_delayed_rgb_with_matching_stamp(self):
        p=CallbackTimePairer()
        self.assertIsNone(p.add_depth(frame(100.0,10.0,'camera_color_optical_frame',payload='D')))
        self.assertIsNone(p.take_latest(now=10.01))
        p.add_rgb(frame(100.0,10.03,payload='R'))
        got=p.take_latest(now=10.031)
        self.assertEqual((got.depth.msg,got.rgb.msg),('D','R'))
        self.assertEqual(got.gap_ms,0)

    def test_rgb_first_then_depth(self):
        p=CallbackTimePairer()
        p.add_rgb(frame(14,2,payload='rgb'))
        p.add_depth(frame(14.009,2.02,payload='depth'))
        got=p.take_latest(now=2.03)
        self.assertEqual(got.depth.msg,'depth')
        self.assertAlmostEqual(got.gap_ms,9,places=4)

    def test_gap_exactly_15ms_passes(self):
        p=CallbackTimePairer(max_gap_ms=15)
        p.add_depth(frame(10,1))
        p.add_rgb(frame(10.015,1.01))
        self.assertIsNotNone(p.take_latest(now=1.02))

    def test_gap_larger_than_15ms_is_not_silently_paired(self):
        p=CallbackTimePairer()
        p.add_depth(frame(10,1))
        p.add_rgb(frame(10.021,1.01))
        self.assertIsNone(p.take_latest(now=1.02))
        p.expire(1.50)
        self.assertEqual(p.stats['depth_unmatched_timeout'],1)
        self.assertEqual(p.stats['rgb_unmatched_timeout'],1)

    def test_mismatched_frame_id_rejected(self):
        p=CallbackTimePairer()
        p.add_depth(frame(10,1))
        p.add_rgb(frame(10,1.01,frame_id='wrong_frame'))
        self.assertIsNone(p.take_latest(now=1.02))
        self.assertEqual(p.stats['rgb_no_compatible_metadata_yet'],1)

    def test_mismatched_dimensions_rejected(self):
        p=CallbackTimePairer()
        p.add_depth(frame(10,1))
        p.add_rgb(frame(10,1.01,width=320))
        self.assertIsNone(p.take_latest(now=1.02))

    def test_nearest_stamp_selected_when_multiple_candidates_wait(self):
        p=CallbackTimePairer(max_gap_ms=15)
        p.add_rgb(frame(10.002,1,payload='near'))
        p.add_rgb(frame(10.010,1.001,payload='far'))
        p.add_depth(frame(10.000,1.002,payload='d'))
        self.assertEqual(p.take_latest(now=1.003).rgb.msg,'near')
        self.assertEqual(len(p.rgb),1)

    def test_each_message_used_once(self):
        p=CallbackTimePairer()
        p.add_depth(frame(10,1))
        p.add_rgb(frame(10,1.001))
        p.take_latest(now=1.002)
        p.add_depth(frame(10,1.003))
        self.assertIsNone(p.take_latest(now=1.004))
        self.assertEqual(p.stats['paired'],1)

    def test_old_pair_stale_not_reused(self):
        p=CallbackTimePairer()
        p.add_depth(frame(10,1));p.add_rgb(frame(10,1.01))
        self.assertIsNone(p.take_latest(now=2,max_age_ms=500))
        self.assertEqual(p.stats['ready_age_rejected'],1)

    def test_ready_queue_bounded_even_with_fast_camera(self):
        p=CallbackTimePairer(ready_frames=3)
        for i in range(30):
            p.add_depth(frame(100+i/30,1+i/30))
            p.add_rgb(frame(100+i/30,1+i/30+.001))
        self.assertEqual(len(p.ready),3)
        self.assertEqual(p.stats['ready_overflow'],27)
        latest=p.take_latest(now=2.01)
        self.assertIsNotNone(latest)
        self.assertAlmostEqual(latest.depth.stamp_s,100+29/30,places=3)

    def test_pending_buffer_is_bounded_and_expires(self):
        p=CallbackTimePairer(buffer_frames=4,timeout_ms=200)
        for i in range(9):p.add_depth(frame(100+i/30,1+i*.001))
        self.assertEqual(len(p.depth),4)
        self.assertEqual(p.stats['depth_buffer_overflow'],5)
        p.expire(now=1.50)
        self.assertEqual(len(p.depth),0)
        self.assertEqual(p.stats['depth_unmatched_timeout'],4)

    def test_bad_timestamps_rejected(self):
        p=CallbackTimePairer()
        p.add_rgb(frame(0,1))
        p.add_depth(frame(float('nan'),1))
        self.assertEqual(p.stats['rgb_invalid'],1)
        self.assertEqual(p.stats['depth_invalid'],1)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):CallbackTimePairer(max_gap_ms=0)
        with self.assertRaises(ValueError):CallbackTimePairer(buffer_frames=0)
        with self.assertRaises(ValueError):CallbackTimePairer(timeout_ms=5)
        with self.assertRaises(ValueError):CallbackTimePairer().take_latest(now=1,max_age_ms=0)

    def test_late_rgb_after_slow_sampling_still_forms_pair(self):
        """Legacy sampled unmatched depth before a matching RGB callback arrived."""
        p=CallbackTimePairer()
        for i in range(20):
            ts=100+i
            arrival=1+i
            p.add_depth(frame(ts,arrival,payload='d'+str(i)))
            # Simulate legacy 1Hz sampling occurring between callbacks.
            self.assertIsNone(p.take_latest(now=arrival+.001))
            p.add_rgb(frame(ts,arrival+.025,payload='r'+str(i)))
            got=p.take_latest(now=arrival+.026)
            self.assertEqual(got.depth.msg,'d'+str(i))
            self.assertEqual(got.rgb.msg,'r'+str(i))
        self.assertEqual(p.stats['paired'],20)

    def test_frame_metadata_and_snapshot(self):
        p=CallbackTimePairer()
        p.add_depth(frame(5,1));p.add_rgb(frame(5.003,1.02))
        snap=p.snapshot()
        self.assertEqual(snap['stats']['paired'],1)
        self.assertLessEqual(snap['last_gap_ms'],15)
        self.assertEqual(snap['max_gap_ms'],15.0)

    def test_30fps_callback_stream_1fps_detector(self):
        """New matched frames survive the slow geometry update schedule."""
        p=CallbackTimePairer(ready_frames=12)
        seen=[]
        for second in range(5):
            for f in range(30):
                idx=second*30+f
                timestamp=1000+idx/30
                arrival=second+f/30
                p.add_depth(frame(timestamp,arrival))
                p.add_rgb(frame(timestamp,arrival+.008))
            pair=p.take_latest(now=second+1.005)
            self.assertIsNotNone(pair)
            seen.append(pair.depth.stamp_s)
        self.assertEqual(len(seen),5)
        self.assertEqual(p.stats['paired'],150)
        self.assertEqual(p.stats['pairs_selected_for_processing'],5)

if __name__=='__main__':unittest.main()
