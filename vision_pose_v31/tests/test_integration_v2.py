import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restaurant_signal_node import image_to_bgr, parse_detections, Processor
from customer_calls_v2 import CallRegister
from wave_logic_v2 import Detection, Event, WaveDetector


class Tensor:
    def __init__(self, arr):self.value=np.array(arr,dtype=np.float32)
    def cpu(self):return self
    def numpy(self):return self.value

class Boxes:
    def __len__(self):return 1
    xyxy=Tensor([[75,40,380,395]])
    cls=Tensor([0])
    conf=Tensor([.95])

class Result:
    def __init__(self, x=0., raised=True):
        self.boxes=Boxes()
        k=np.zeros((1,17,3),dtype=np.float32)
        k[0,5]=[140,180,.98]
        k[0,6]=[200,180,.98]
        k[0,7]=[130,120,.98]
        k[0,8]=[230,230,.98]
        k[0,9]=[105,245,.98]
        k[0,10]=[235+60*x,110 if raised else 240,.98]
        self.keypoints=types.SimpleNamespace(data=Tensor(k))

class FakeYOLO:
    task='pose'
    names={0:'person'}
    wave=[0,.1,.3,.6,.9,.6,.25,-.05,-.4,-.8,-.45,-.1,.3,.75,.4,0,-.4,-.8,-.5]
    def __init__(self,path):self.i=0
    def predict(self,*args,**kwargs):
        x=self.wave[min(self.i,len(self.wave)-1)]
        self.i+=1
        return [Result(x)]


def fake_event(tid=1, type='WAVING_CANDIDATE', t=1.2):
    return Event(tid,type,'right',t,(75,40,380,395),.99,(235,110),(200,180),1.4,2)


class CallsTests(unittest.TestCase):
    def test_only_wave_generates_pending_call(self):
        calls=CallRegister()
        self.assertIsNone(calls.add_candidate(fake_event(type='RAISED_HAND_CANDIDATE'),'camera','x.jpg'))
        self.assertEqual(len(calls.active()),0)

    def test_wave_latched_after_detector_reset_and_acknowledged(self):
        calls=CallRegister()
        ev=fake_event()
        rec=calls.add_candidate(ev,'camera','snapshot.jpg')
        self.assertEqual(rec.call_id,'call_0001')
        det=WaveDetector()
        det.reset()
        self.assertEqual(len(calls.active()),1)
        self.assertFalse(calls.active()[0]['navigation_ready'])
        self.assertFalse(calls.active()[0]['identity_verified'])
        self.assertTrue(calls.acknowledge('call_0001',123.))
        self.assertEqual(len(calls.active()),0)
        self.assertFalse(calls.acknowledge('call_0001',124.))

    def test_no_repeat_for_same_track_but_no_cross_identity_merging(self):
        calls=CallRegister()
        self.assertIsNotNone(calls.add_candidate(fake_event(tid=10),'camera','x'))
        self.assertIsNone(calls.add_candidate(fake_event(tid=10,t=3.),'camera','x'))
        # Same position is NOT reliable evidence for the same human.
        self.assertIsNotNone(calls.add_candidate(fake_event(tid=11,t=4.),'camera','y'))
        self.assertEqual(len(calls.active()),2)

class StatusTests(unittest.TestCase):
    def test_stationary_raised_hand_remains_status_without_wave(self):
        detector=WaveDetector()
        states=[]
        kinds=[]
        for i in range(24):
            ev=detector.update([self.make_detection(raised=True,x=0)], i*.1)
            states.append(detector.current_states(i*.1)[0]['state'])
            kinds.extend([e.event_type for e in ev])
        self.assertEqual(states[-1],'HAND_RAISED')
        self.assertEqual(kinds.count('WAVING_CANDIDATE'),0)
        self.assertEqual(kinds.count('RAISED_HAND_CANDIDATE'),1)

    @staticmethod
    def make_detection(raised=True,x=0):
        k=list(Result(x,raised).keypoints.data.numpy()[0])
        return Detection((75,40,380,395),[tuple(map(float,p)) for p in k], .96)

    def test_wave_state_lingers_only_while_hand_raised(self):
        d=WaveDetector()
        xs=FakeYOLO.wave
        events=[]
        for i,x in enumerate(xs):
            events.extend(d.update([self.make_detection(x=x)],i*.1))
        self.assertEqual([e.event_type for e in events].count('WAVING_CANDIDATE'),1)
        self.assertEqual(d.current_states((len(xs)-1)*.1)[0]['state'],'WAVE_CONFIRMED')
        for j in range(10):
            t=len(xs)*.1+j*.1
            d.update([self.make_detection(raised=False)],t)
        self.assertEqual(d.current_states(t)[0]['state'],'IDLE')

    def test_occluded_wrist_is_uncertain_not_idle(self):
        d=WaveDetector()
        person=self.make_detection(raised=False)
        person.keypoints[9]=(0,0,.0)
        person.keypoints[10]=(0,0,.0)
        d.update([person],.0)
        self.assertEqual(d.current_states(.0)[0]['state'],'POSE_UNCERTAIN')

    def test_stale_old_track_is_never_current_state(self):
        d=WaveDetector()
        d.update([self.make_detection()],.0)
        d.update([],.2)
        self.assertEqual(d.current_states(.2),[])

class IntegrationTests(unittest.TestCase):
    def test_ros_rgb_stride(self):
        m=types.SimpleNamespace(encoding='rgb8',width=2,height=1,step=8,
                                data=bytes([255,0,0,0,255,0,20,20]))
        img=image_to_bgr(m)
        self.assertEqual(tuple(img[0,0]),(0,0,255))
        self.assertEqual(tuple(img[0,1]),(0,255,0))

    def test_invalid_encoding(self):
        m=types.SimpleNamespace(encoding='16UC1',width=2,height=1,step=4,data=b'\0'*4)
        with self.assertRaises(ValueError):image_to_bgr(m)

    def test_pose_parsing(self):
        self.assertEqual(len(parse_detections(Result())),1)

    def test_mock_pipeline_event_status_snapshot_and_video(self):
        args=types.SimpleNamespace(model='NO_WEIGHTS',conf=.35,kp_conf=.48,device='cpu',
                                   imgsz=640,max_age=.4,out=None)
        fake=types.ModuleType('ultralytics')
        fake.YOLO=FakeYOLO
        events=[]
        statuses=[]
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules,{'ultralytics':fake}):
            args.out=folder
            proc=Processor(args,event_publish=events.append,status_publish=statuses.append)
            img=np.zeros((480,640,3),dtype=np.uint8)
            for i in range(len(FakeYOLO.wave)):
                proc.process(img,i*.1,ros_stamp=100+i*.1,frame_id='camera_color_optical_frame',
                             write_video=True,fps=10.)
            proc.close()
            summary=json.loads(Path(folder,'summary.json').read_text())
            self.assertEqual(summary['frames_processed'],len(FakeYOLO.wave))
            self.assertEqual(summary['waving_candidates'],1)
            self.assertEqual(summary['pending_calls'],1)
            self.assertEqual(len(json.loads(Path(folder,'calls.json').read_text())),1)
            self.assertTrue(Path(folder,'events.jsonl').exists())
            self.assertGreaterEqual(len(statuses),4)
            last_status=json.loads(statuses[-1])
            self.assertFalse(last_status['navigation_ready'])
            self.assertTrue(last_status['tracked_people'])
            self.assertEqual(len(list(Path(folder,'snapshots').glob('*.jpg'))),2)
            v=cv2.VideoCapture(str(Path(folder,'annotated.avi')))
            self.assertTrue(v.isOpened())
            self.assertTrue(v.read()[0])
            v.release()

    def test_stale_frame_rejected_without_events(self):
        args=types.SimpleNamespace(model='NO_WEIGHTS',conf=.35,kp_conf=.48,device='cpu',
                                   imgsz=640,max_age=.4,out=None)
        fake=types.ModuleType('ultralytics'); fake.YOLO=FakeYOLO
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules,{'ultralytics':fake}):
            args.out=folder
            p=Processor(args)
            ok=p.process(np.zeros((480,640,3),dtype=np.uint8),1.0,
                         arrival_mono=time.monotonic()-4.)
            p.close()
            self.assertFalse(ok)
            self.assertEqual(p.frame_number,0)
            self.assertEqual(p.calls.active(),[])

if __name__=='__main__':unittest.main()
