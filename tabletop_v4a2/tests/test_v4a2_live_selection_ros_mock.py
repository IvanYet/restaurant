"""Simulated ROS + GUI test: select ROI from current RGB and use same pixel rectangle."""
import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from restaurant_table_v4 import get_args,live_mode

class InteractiveSelectionIntegration(unittest.TestCase):
    def test_live_selection_freeze_and_analysis(self):
        import cv2
        h,w=120,160
        raw_frame=np.zeros((h,w,3),dtype=np.uint8)
        yy=np.arange(h)[:,None]
        z=np.broadcast_to(np.where(yy>65,.28*170/np.maximum(yy-60,1),0),(h,w)).astype('<f4').copy()
        z[(z<.4)|(z>5)]=0.
        optical='camera_color_optical_frame'
        def mk_header(t):
            sec=int(t)
            return types.SimpleNamespace(stamp=types.SimpleNamespace(sec=sec,nanosec=int((t-sec)*1e9)),frame_id=optical)
        class FakeImage:pass
        class FakeInfo:pass
        class FakeString:
            def __init__(self,data=''):self.data=data
        class Publisher:
            def __init__(self):self.sent=[]
            def publish(self,msg):self.sent.append(msg.data)
        class FakeNode:
            def __init__(self,*args):self.subs={};self.publisher=Publisher()
            def create_publisher(self,*args):return self.publisher
            def create_subscription(self,msgtype,topic,callback,qos):self.subs[topic]=callback
            def destroy_node(self):pass
        class FakeRclpy(types.ModuleType):
            def init(self):pass
            def ok(self):return True
            def shutdown(self):pass
            def spin_once(self,node,timeout_sec=0.02):
                t=1000.+round(time.monotonic(),2)
                rgb=FakeImage();rgb.header=mk_header(t)
                rgb.height=h;rgb.width=w;rgb.step=w*3;rgb.encoding='bgr8';rgb.data=raw_frame.tobytes()
                depth=FakeImage();depth.header=mk_header(t)
                depth.height=h;depth.width=w;depth.step=w*4
                depth.encoding='32FC1';depth.is_bigendian=False;depth.data=z.tobytes()
                info=FakeInfo();info.header=mk_header(t);info.height=h;info.width=w
                info.k=[170,0,80,0,170,60,0,0,1];info.d=[0]*5
                info.distortion_model='plumb_bob'
                node.subs['/camera/camera/aligned_depth_to_color/camera_info'](info)
                node.subs['/camera/camera/aligned_depth_to_color/image_raw'](depth)
                node.subs['/camera/camera/color/image_raw'](rgb)
                time.sleep(.012)
        fake_ros=FakeRclpy('rclpy')
        fake_node=types.ModuleType('rclpy.node');fake_node.Node=FakeNode
        fake_qos=types.ModuleType('rclpy.qos');fake_qos.qos_profile_sensor_data=object()
        fake_sensor=types.ModuleType('sensor_msgs');fake_sensormsg=types.ModuleType('sensor_msgs.msg')
        fake_sensormsg.Image=FakeImage;fake_sensormsg.CameraInfo=FakeInfo
        fake_std=types.ModuleType('std_msgs');fake_stdmsg=types.ModuleType('std_msgs.msg');fake_stdmsg.String=FakeString
        wait_counter={'count':0}
        gui_events={'calls':0}
        def key(_):
            wait_counter['count']+=1
            return ord('s') if wait_counter['count']==4 else 255
        def pick(name,img,**kwargs):
            gui_events['calls']+=1
            self.assertEqual(img.shape,(120,160,3))
            return (10,68,140,46)
        with tempfile.TemporaryDirectory() as tmp:
            opts=get_args(['--ros','--view','--select-roi-live','--seconds','0.9',
                           '--max-rate','4','--out',str(Path(tmp)/'run')])
            with patch.dict(sys.modules,{'rclpy':fake_ros,'rclpy.node':fake_node,'rclpy.qos':fake_qos,
                          'sensor_msgs':fake_sensor,'sensor_msgs.msg':fake_sensormsg,
                          'std_msgs':fake_std,'std_msgs.msg':fake_stdmsg}), \
                 patch.object(cv2,'imshow',lambda *args:None), \
                 patch.object(cv2,'waitKey',key), \
                 patch.object(cv2,'selectROI',pick), \
                 patch.object(cv2,'destroyWindow',lambda *args:None), \
                 patch.object(cv2,'destroyAllWindows',lambda *args:None):
                live_mode(opts)
            root=Path(tmp)/'run'
            summ=json.loads((root/'table_summary.json').read_text())
            roi=json.loads((root/'selected_roi.json').read_text())
            self.assertEqual(gui_events['calls'],1)
            self.assertEqual(roi['roi_xyxy_rgb_pixels'],[10,68,150,114])
            self.assertEqual(roi['coordinate_system'],'raw_RGB_image_pixels_no_resize')
            self.assertEqual((roi['selection_rgb_width'],roi['selection_rgb_height']),(160,120))
            self.assertTrue((root/'selected_roi_visual_check.jpg').exists())
            self.assertEqual(summ['mode'],'live_selected_roi')
            self.assertGreater(summ['stats'].get('frames_processed',0),0)
            first=json.loads((root/'table_observations.jsonl').read_text().splitlines()[0])
            self.assertEqual(first['candidates'][0]['bbox_xyxy'],[10.,68.,150.,114.])
            self.assertFalse(first['navigation_ready'])

if __name__=='__main__':unittest.main()
