#!/usr/bin/env python3
"""Independent fixed-reference RGB change witness for the stationary probe.

Lower threshold is diagnostic only. It never overrides geometry, marks a point
safe, certifies an object, or issues robot commands.
"""
from __future__ import annotations
import cv2
import numpy as np


def probe_rgb_differences(rgb_bgr, baseline_bgr, xy, radius_px=30, thresholds=(20, 28)):
    if rgb_bgr is None or baseline_bgr is None:
        return {'available': False, 'reason': 'RGB_NOT_AVAILABLE'}
    a=np.asarray(rgb_bgr); b=np.asarray(baseline_bgr)
    if a.ndim!=3 or a.shape[2]!=3 or a.shape!=b.shape or a.dtype!=np.uint8 or b.dtype!=np.uint8:
        return {'available': False, 'reason': 'INVALID_RGB_OR_REFERENCE_SHAPE'}
    x,y=map(int,xy); h,w=a.shape[:2]
    if x<0 or y<0 or x>=w or y>=h or radius_px<1:
        return {'available': False, 'reason': 'PROBE_COORDINATES_OUT_OF_FRAME'}
    aa=cv2.GaussianBlur(a,(5,5),0).astype(np.int16)
    bb=cv2.GaussianBlur(b,(5,5),0).astype(np.int16)
    x0=max(0,x-radius_px);x1=min(w,x+radius_px+1)
    y0=max(0,y-radius_px);y1=min(h,y+radius_px+1)
    yy,xx=np.ogrid[y0:y1,x0:x1]
    inside=(xx-x)**2+(yy-y)**2<=radius_px**2
    delta=np.max(np.abs(aa[y0:y1,x0:x1]-bb[y0:y1,x0:x1]),axis=2)
    counts={str(int(t)):int(np.count_nonzero(inside & (delta>=t))) for t in thresholds}
    # This is only a count. No fixed pixel-count threshold can prove an object.
    return {'available':True, 'status':'LOCAL_RGB_DIFFERENCE_UNVERIFIED',
            'radius_px':int(radius_px), 'count_by_channel_delta':counts,
            'probe_rgb_weak20_pixels_30px':counts.get('20'),
            'probe_rgb_standard28_pixels_30px':counts.get('28'),
            'visual_change_is_not_verified_object_identity':True,
            'contributes_to_candidate_safety':False}
