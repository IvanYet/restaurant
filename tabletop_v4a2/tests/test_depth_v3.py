import math
import struct
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from depth_localizer_v3 import (AlignedDepthCache, MatchedDepth, decode_depth_m,
                                torso_xyz, validate_intrinsics)
from restaurant_depth_v3 import build_observation


def header(stamp, frame='camera_color_optical_frame'):
    sec=int(stamp)
    nano=round((stamp-sec)*1e9)
    return types.SimpleNamespace(stamp=types.SimpleNamespace(sec=sec,nanosec=nano),frame_id=frame)


def info(stamp=10.0, width=640, height=480, frame='camera_color_optical_frame',
         k=(600,0,320,0,600,240,0,0,1),dist=(),distmodel=''):
    return types.SimpleNamespace(header=header(stamp,frame), width=width,height=height,
                                  k=list(k),d=list(dist),distortion_model=distmodel)


def image_depth(stamp=10.0, width=640, height=480, raw=1500, enc='16UC1',
                frame='camera_color_optical_frame', pad=0, endian=0):
    dt=np.dtype(('>' if endian else '<')+('u2' if enc=='16UC1' else 'f4'))
    data=np.full((height,width),raw,dtype=dt)
    if pad:
        rows=b''.join(data[y].tobytes()+b'\x00'*pad for y in range(height))
    else:
        rows=data.tobytes()
    return types.SimpleNamespace(header=header(stamp,frame),width=width,height=height,
                                 step=width*dt.itemsize+pad,encoding=enc,
                                 is_bigendian=endian,data=rows)


def track(bbox=(200,100,420,440),kp_conf=.95):
    k=[(0.,0.,0.)]*17
    k[5]=(275.,190.,kp_conf)
    k[6]=(345.,190.,kp_conf)
    return types.SimpleNamespace(tid=7,bbox=bbox,keypoints=k)


class DepthDecodeTests(unittest.TestCase):
    def test_16u_mm_and_padded_row(self):
        m=image_depth(width=3,height=2,raw=1573,pad=2)
        x=decode_depth_m(m)
        self.assertEqual(x.shape,(2,3))
        self.assertAlmostEqual(x[1,2],1.573,places=3)

    def test_16u_bigendian(self):
        x=decode_depth_m(image_depth(width=3,height=2,raw=2650,endian=1))
        self.assertAlmostEqual(x[0,0],2.65,places=3)

    def test_32f_meters(self):
        x=decode_depth_m(image_depth(width=3,height=2,raw=1.8,enc='32FC1'))
        self.assertAlmostEqual(x[0,1],1.8,places=5)

    def test_invalid_zero(self):
        x=decode_depth_m(image_depth(width=3,height=2,raw=0))
        self.assertTrue(np.isnan(x).all())

    def test_reject_colorized_depth(self):
        m=image_depth(width=2,height=2)
        m.encoding='rgb8'
        with self.assertRaises(ValueError):decode_depth_m(m)

    def test_reject_truncated_or_bad_stride(self):
        m=image_depth(width=3,height=2)
        m.data=b'\x00'
        with self.assertRaises(ValueError):decode_depth_m(m)
        m=image_depth(width=3,height=2)
        m.step=3
        with self.assertRaises(ValueError):decode_depth_m(m)

    def test_explicit_nonstandard_raw_scale(self):
        x=decode_depth_m(image_depth(width=3,height=2,raw=2000),.0005)
        self.assertAlmostEqual(x[0,0],1.0,places=4)


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.c=AlignedDepthCache()
        self.c.set_info(info(),arrival=100.)

    def test_matched_stamps(self):
        self.c.add_depth(image_depth(stamp=10.029),arrival=100.02)
        m,why=self.c.match(10.,'camera_color_optical_frame',640,480,now=100.1,tolerance_s=.045)
        self.assertEqual(why,'OK')
        self.assertAlmostEqual(m.stamp_delta_s,.029,places=4)

    def test_select_nearest_not_most_recent(self):
        self.c.add_depth(image_depth(stamp=10.01),arrival=100.01)
        self.c.add_depth(image_depth(stamp=10.035),arrival=100.03)
        m,why=self.c.match(10.,'camera_color_optical_frame',640,480,now=100.04,tolerance_s=.045)
        self.assertEqual(why,'OK')
        self.assertAlmostEqual(m.stamp_delta_s,.01,places=4)

    def test_reject_timestamp_mismatch(self):
        self.c.add_depth(image_depth(stamp=10.050),arrival=100.)
        m,why=self.c.match(10.,'camera_color_optical_frame',640,480,now=100.1)
        self.assertIsNone(m)
        self.assertEqual(why,'DEPTH_TIMESTAMP_MISMATCH')

    def test_reject_stale_depth(self):
        self.c.add_depth(image_depth(),arrival=98.)
        m,why=self.c.match(10.,'camera_color_optical_frame',640,480,now=100.)
        self.assertEqual(why,'STALE_DEPTH')
        self.assertIsNone(m)

    def test_reject_stale_info(self):
        self.c.set_info(info(),arrival=90.)
        self.c.add_depth(image_depth(),arrival=100.)
        m,why=self.c.match(10.,'camera_color_optical_frame',640,480,now=100.)
        self.assertEqual(why,'STALE_CAMERA_INFO')

    def test_reject_mismatched_frame(self):
        self.c.add_depth(image_depth(frame='camera_depth_optical_frame'),arrival=100.)
        m,why=self.c.match(10.,'camera_color_optical_frame',640,480,now=100.)
        self.assertEqual(why,'DEPTH_FRAME_OR_SIZE_MISMATCH')

    def test_reject_bad_calibration(self):
        self.c.set_info(info(width=1280),arrival=100.)
        self.c.add_depth(image_depth(),arrival=100.)
        m,why=self.c.match(10.,'camera_color_optical_frame',640,480,now=100.)
        self.assertEqual(why,'CALIBRATION_FRAME_OR_SIZE_MISMATCH')

    def test_no_depth_frames(self):
        m,why=self.c.match(10.,'camera_color_optical_frame',640,480,now=100.)
        self.assertEqual(why,'NO_DEPTH_FRAMES')


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.cal=info()
        self.t=track()
        self.z=np.full((480,640),1.5,dtype=np.float32)

    def test_center_point(self):
        result=torso_xyz(self.t,self.z,self.cal,'camera_color_optical_frame')
        self.assertTrue(result['xyz_valid'],result)
        X,Y,Z=result['xyz_camera_m']
        self.assertAlmostEqual(Z,1.5,places=3)
        self.assertAlmostEqual(X,(310-320)/600*1.5,places=3)
        self.assertGreater(Y,-.15)
        self.assertFalse(result['navigation_ready'])
        self.assertFalse(result['identity_verified'])

    def test_reject_shoulders_missing(self):
        self.t.keypoints[5]=(275.,190.,.1)
        x=torso_xyz(self.t,self.z,self.cal,'camera_color_optical_frame')
        self.assertFalse(x['xyz_valid'])
        self.assertEqual(x['reason'],'SHOULDERS_NOT_CONFIDENT')

    def test_reject_sparse_depth(self):
        self.z[:]=np.nan
        x=torso_xyz(self.t,self.z,self.cal,'camera_color_optical_frame')
        self.assertFalse(x['xyz_valid'])
        self.assertEqual(x['reason'],'INSUFFICIENT_VALID_TORSO_DEPTH')

    def test_reject_depth_discontinuity(self):
        self.z[:,:310]=1.0
        self.z[:,310:]=3.0
        x=torso_xyz(self.t,self.z,self.cal,'camera_color_optical_frame')
        self.assertFalse(x['xyz_valid'])
        self.assertEqual(x['reason'],'DEPTH_PATCH_DISCONTINUITY')

    def test_intrinsic_validation(self):
        bad=info(k=(0,0,320,0,600,240,0,0,1))
        self.z[:]=1.5
        x=torso_xyz(self.t,self.z,bad,'camera_color_optical_frame')
        self.assertFalse(x['xyz_valid'])
        self.assertEqual(x['reason'],'BAD_CAMERA_INTRINSICS')

    def test_distortion_supported(self):
        x=torso_xyz(self.t,self.z,info(dist=[.05,-.01,0,0,0],distmodel='plumb_bob'),
                    'camera_color_optical_frame')
        self.assertTrue(x['xyz_valid'])

    def test_distortion_unsupported(self):
        x=torso_xyz(self.t,self.z,info(dist=[.05,0,0,0],distmodel='equidistant'),
                    'camera_color_optical_frame')
        self.assertFalse(x['xyz_valid'])
        self.assertEqual(x['reason'],'UNSUPPORTED_DISTORTION')

    def test_diagnostic_integration(self):
        msg=image_depth(stamp=12.03)
        matched=MatchedDepth(msg,info(),.03,.08)
        args=types.SimpleNamespace(kp_conf=.48,min_depth=.35,max_depth=5.5)
        ob=build_observation(self.t,'WAVE_CONFIRMED',matched,self.z,12.,
                             'camera_color_optical_frame',args=args)
        self.assertTrue(ob['xyz_valid'])
        self.assertEqual(ob['frame_id'],'camera_color_optical_frame')
        self.assertAlmostEqual(ob['depth_color_stamp_delta_ms'],30.,places=2)
        self.assertFalse(ob['navigation_ready'])


if __name__=='__main__':unittest.main()
