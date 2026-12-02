#!/usr/bin/env python3
"""ROS-independent RGB/aligned-depth association and conservative visible-torso XYZ.

No ROS, TF or navigation dependencies. Outputs are *camera-frame torso surface*
measurements; they are NOT person centers, collision-free approach poses or IDs.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import hypot, isfinite
from threading import Lock
import time
import numpy as np


@dataclass(frozen=True)
class MatchedDepth:
    depth_msg: object
    info_msg: object
    stamp_delta_s: float
    reception_age_s: float


def stamp_s(msg) -> float:
    return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9


class AlignedDepthCache:
    """Bounded thread-safe cache; messages are immutable after ROS delivery.

    Select by RGB/DEPTH HEADER stamp, never by approximate arrival time alone.
    Calibration is required and checked against the color optical frame/size.
    """
    def __init__(self, capacity=18):
        self._lock = Lock()
        self._depth = deque(maxlen=capacity)
        self._info = None
        self._info_arrival = None
        self.bad_stamps = 0

    def add_depth(self, msg, arrival=None):
        t = stamp_s(msg)
        if not isfinite(t) or t <= 0:
            with self._lock:
                self.bad_stamps += 1
            return False
        with self._lock:
            # Distinct timestamps only; out-of-order ROS arrivals are allowed.
            if any(abs(stamp_s(old)-t) < 1e-7 for old, _ in self._depth):
                return False
            self._depth.append((msg, time.monotonic() if arrival is None else arrival))
        return True

    def set_info(self, info_msg, arrival=None):
        with self._lock:
            self._info = info_msg
            self._info_arrival = time.monotonic() if arrival is None else arrival

    def match(self, rgb_stamp, rgb_frame, width, height, *, now=None,
              tolerance_s=0.045, max_reception_age_s=0.40, info_max_age_s=3.0):
        """Return (MatchedDepth or None, reason), with fail-closed validation."""
        now = time.monotonic() if now is None else now
        with self._lock:
            info, info_arrival = self._info, self._info_arrival
            depths = list(self._depth)
        if not isfinite(rgb_stamp) or rgb_stamp <= 0:
            return None, 'INVALID_RGB_STAMP'
        if info is None or info_arrival is None:
            return None, 'NO_CAMERA_INFO'
        if now - info_arrival > info_max_age_s or now < info_arrival:
            return None, 'STALE_CAMERA_INFO'
        if (int(info.width) != width or int(info.height) != height or
                str(info.header.frame_id) != rgb_frame):
            return None, 'CALIBRATION_FRAME_OR_SIZE_MISMATCH'
        if not depths:
            return None, 'NO_DEPTH_FRAMES'
        closest = min(depths, key=lambda pair: abs(stamp_s(pair[0])-rgb_stamp))
        msg, arrival = closest
        gap = abs(stamp_s(msg)-rgb_stamp)
        if gap > tolerance_s:
            return None, 'DEPTH_TIMESTAMP_MISMATCH'
        if now-arrival > max_reception_age_s or now < arrival:
            return None, 'STALE_DEPTH'
        if (int(msg.width) != width or int(msg.height) != height or
                str(msg.header.frame_id) != rgb_frame):
            return None, 'DEPTH_FRAME_OR_SIZE_MISMATCH'
        if str(msg.encoding).upper() not in ('16UC1','32FC1'):
            return None, 'UNSUPPORTED_DEPTH_ENCODING'
        return MatchedDepth(msg, info, gap, now-arrival), 'OK'


def decode_depth_m(msg, scale_16u=0.001):
    """Decode sensor_msgs/Image including row padding and big-endian data.

    16UC1 is assumed to contain depth values in units specified by scale_16u
    (default: 0.001 m/unit). Verify this scale against a measured object.
    32FC1 conventionally stores metres. Invalid 0/negative/nonfinite -> NaN.
    """
    enc=str(msg.encoding).upper()
    if enc not in ('16UC1','32FC1'):
        raise ValueError('Depth must be 16UC1 or 32FC1; colorized depth is NOT metric depth')
    if not isfinite(scale_16u) or scale_16u<=0:
        raise ValueError('Invalid depth scale')
    w,h,step=int(msg.width),int(msg.height),int(msg.step)
    bpp=2 if enc=='16UC1' else 4
    if min(w,h)<=0 or step<w*bpp or step%bpp!=0:
        raise ValueError('Bad depth size/stride')
    if len(msg.data)<h*step:
        raise ValueError('Truncated depth data')
    endian='>' if int(msg.is_bigendian) else '<'
    dt=np.dtype(endian+('u2' if bpp==2 else 'f4'))
    # ndarray with explicit strides handles padded ROS image rows.
    view=np.ndarray(shape=(h,w),dtype=dt,buffer=msg.data,strides=(step,bpp))
    depth=view.astype(np.float32)
    if enc=='16UC1':
        depth *= float(scale_16u)
    depth[~np.isfinite(depth) | (depth<=0)] = np.nan
    return depth


def validate_intrinsics(info, width, height, frame_id):
    if int(info.width)!=width or int(info.height)!=height or str(info.header.frame_id)!=frame_id:
        raise ValueError('CAMERA_INFO_MISMATCH')
    if len(info.k)!=9:
        raise ValueError('BAD_CAMERA_INTRINSICS')
    fx,fy,cx,cy=(float(info.k[0]),float(info.k[4]),float(info.k[2]),float(info.k[5]))
    if not all(isfinite(z) for z in (fx,fy,cx,cy)) or fx<=0 or fy<=0:
        raise ValueError('BAD_CAMERA_INTRINSICS')
    model=str(getattr(info,'distortion_model','') or '')
    coeffs=tuple(float(v) for v in getattr(info,'d',[]))
    if not all(isfinite(v) for v in coeffs):
        raise ValueError('BAD_DISTORTION_COEFFICIENTS')
    if any(abs(v)>1e-10 for v in coeffs):
        if model not in ('plumb_bob','rational_polynomial') or len(coeffs) not in (4,5,8,12,14):
            raise ValueError('UNSUPPORTED_DISTORTION')
    return fx,fy,cx,cy,coeffs


def torso_xyz(track, depth_m, info, frame_id, *, kp_conf=.48, min_depth=.35,
              max_depth=5.5):
    """One visible upper-torso *surface point*; no physical body-center estimate.

    When both shoulders are reliable, samples a compact chest patch below the
    shoulder midpoint and requires plentiful, low-dispersion depth samples.
    Never silently use bbox center or background if shoulders are unavailable.
    """
    result={'tracklet_id':int(track.tid),'xyz_valid':False,'xyz_camera_m':None,
            'reason':'UNKNOWN','point_type':'VISIBLE_UPPER_TORSO_SURFACE',
            'navigation_ready':False,'identity_verified':False}
    k=track.keypoints
    if len(k)<17:
        result['reason']='MISSING_KEYPOINTS';return result
    shoulders=(k[5],k[6])
    if any(len(p)<3 or not all(isfinite(float(v)) for v in p[:3]) or p[2]<kp_conf for p in shoulders):
        result['reason']='SHOULDERS_NOT_CONFIDENT';return result
    span=hypot(k[5][0]-k[6][0],k[5][1]-k[6][1])
    if span<15:
        result['reason']='SHOULDERS_TOO_CLOSE';return result
    x1,y1,x2,y2=(float(v) for v in track.bbox)
    box_h=y2-y1
    if box_h<=0 or x2<=x1:
        result['reason']='INVALID_BBOX';return result
    u=(k[5][0]+k[6][0])/2
    v=(k[5][1]+k[6][1])/2 + min(.12*box_h,.55*span)
    if not (isfinite(u) and isfinite(v) and x1+3<u<x2-3 and y1+3<v<y2-3):
        result['reason']='TORSO_ANCHOR_OUTSIDE_BBOX';return result
    h,w=depth_m.shape[:2]
    if not (0<=u<w and 0<=v<h):
        result['reason']='TORSO_ANCHOR_OUTSIDE_IMAGE';return result
    radius=int(max(5,min(13,.085*span)))
    uc,vc=round(u),round(v)
    xa,xb=max(0,uc-radius),min(w,uc+radius+1)
    ya,yb=max(0,vc-radius),min(h,vc+radius+1)
    patch=depth_m[ya:yb,xa:xb]
    good=patch[np.isfinite(patch)&(patch>=min_depth)&(patch<=max_depth)]
    n=patch.size
    result['anchor_pixel']=[round(u,1),round(v,1)]
    result['valid_depth_fraction']=round(float(good.size/n),3) if n else 0.0
    result['valid_depth_samples']=int(good.size)
    if n==0 or good.size<24 or good.size/n<.65:
        result['reason']='INSUFFICIENT_VALID_TORSO_DEPTH';return result
    median=float(np.median(good))
    q25,q75=np.percentile(good,[25,75])
    if float(q75-q25)>max(.10,.065*median):
        result['reason']='DEPTH_PATCH_DISCONTINUITY';return result
    try:
        fx,fy,cx,cy,coeffs=validate_intrinsics(info,w,h,frame_id)
    except ValueError as ex:
        result['reason']=str(ex);return result
    if coeffs and any(abs(v)>1e-10 for v in coeffs):
        import cv2
        K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],dtype=np.float64)
        D=np.asarray(coeffs,dtype=np.float64)
        undistorted=cv2.undistortPoints(np.array([[[u,v]]],dtype=np.float64),K,D)
        nx,ny=(float(z) for z in undistorted[0,0])
    else:
        nx,ny=(u-cx)/fx,(v-cy)/fy
    xyz=[nx*median,ny*median,median]
    if not all(isfinite(z) for z in xyz):
        result['reason']='NONFINITE_XYZ';return result
    result.update({'xyz_valid':True,'xyz_camera_m':[round(float(z),4) for z in xyz],
                   'depth_m':round(median,4),'depth_iqr_m':round(float(q75-q25),4),
                   'reason':'OK'})
    return result
