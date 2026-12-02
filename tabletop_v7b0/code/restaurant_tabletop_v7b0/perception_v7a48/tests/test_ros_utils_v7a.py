import sys,unittest
from contextlib import redirect_stderr
import io
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from restaurant_tabletop_v7a import (depth_to_m,rgb_to_bgr,intrinsics_from_info,
                                    arguments,stamp_s)


def msg(encoding,data,w=2,h=2,step=None,frame='camera_color_optical_frame',big=False):
    bpp={'16UC1':2,'32FC1':4,'rgb8':3,'bgr8':3}.get(encoding,2)
    return NS(encoding=encoding,data=data,width=w,height=h,step=step or w*bpp,
              is_bigendian=int(big),header=NS(frame_id=frame,stamp=NS(sec=123,nanosec=500)))

class ROSHelperTests(unittest.TestCase):
    def test_depth_u16_mm(self):
        a=np.array([[1000,0],[2000,3000]],dtype='<u2')
        d=depth_to_m(msg('16UC1',a.tobytes()),.001)
        self.assertAlmostEqual(float(d[1,0]),2.0);self.assertTrue(np.isnan(d[0,1]))
    def test_depth_f32(self):
        a=np.array([[1.,2.],[0.,np.nan]],dtype='<f4')
        d=depth_to_m(msg('32FC1',a.tobytes()),.001)
        self.assertAlmostEqual(float(d[0,1]),2.)
        self.assertTrue(np.isnan(d[1,0]))
    def test_depth_big_endian(self):
        a=np.array([[1000,2000],[3000,4000]],dtype='>u2')
        d=depth_to_m(msg('16UC1',a.tobytes(),big=True),.001)
        self.assertAlmostEqual(float(d[0,1]),2.)
    def test_depth_padding(self):
        arr=np.array([[1000,2000],[3000,4000]],dtype='<u2')
        raw=arr[0].tobytes()+b'\0\0'+arr[1].tobytes()+b'\0\0'
        d=depth_to_m(msg('16UC1',raw,step=6),.001)
        self.assertAlmostEqual(float(d[1,1]),4.)
    def test_reject_colorized_depth(self):
        with self.assertRaises(ValueError):depth_to_m(msg('bgr8',b'\0'*12),.001)
    def test_reject_truncated(self):
        with self.assertRaises(ValueError):depth_to_m(msg('16UC1',b'\x00'),.001)
    def test_bgr_color(self):
        bgr=bytes([1,2,3]*4)
        self.assertEqual(tuple(rgb_to_bgr(msg('bgr8',bgr))[0,0]),(1,2,3))
    def test_rgb_color(self):
        rgb=bytes([1,2,3]*4)
        self.assertEqual(tuple(rgb_to_bgr(msg('rgb8',rgb))[0,0]),(3,2,1))
    def test_camera_info_matching(self):
        info=NS(width=2,height=2,header=NS(frame_id='camera_color_optical_frame'),
                k=[500.,0.,1.,0.,500.,1.,0.,0.,1.])
        k=intrinsics_from_info(info,msg('16UC1',b'\0'*8))
        self.assertEqual(k.fx,500.)
    def test_camera_info_mismatch(self):
        info=NS(width=2,height=2,header=NS(frame_id='other'),k=[500.,0.,1.,0.,500.,1.,0.,0.,1.])
        with self.assertRaises(ValueError):intrinsics_from_info(info,msg('16UC1',b'\0'*8))
    def test_timestamp(self):
        self.assertAlmostEqual(stamp_s(msg('16UC1',b'\0'*8)),123.0000005)
    def test_calibration_height_required(self):
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            arguments(['--ros','--mode','calibrate-floor'])
    def test_bad_detection_height(self):
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            arguments(['--ros','--mode','detect','--camera-height-m','1.2'])
    def test_correct_detect_mode(self):
        a=arguments(['--ros','--mode','detect'])
        self.assertEqual(a.mode,'detect')

if __name__=='__main__':unittest.main()
