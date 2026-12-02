#!/usr/bin/env python3
"""Conservative, stationary-camera, operator-certified EMPTY-RGB-reference change guard.

This is NOT object recognition, navigation or a certified collision-free perception layer.
Scene changes or missing RGB cause rejection rather than a vision placement claim.
"""
from __future__ import annotations
from collections import deque
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

SCHEMA='restaurant_v7a4_rgb_reference'

def reference_digest(floor_ref_path):
    return hashlib.sha256(Path(floor_ref_path).read_bytes()).hexdigest()

def save_reference(rgb_images_bgr, k, floor_ref_path, png_path, meta_path):
    images=[np.asarray(i) for i in rgb_images_bgr]
    if len(images)<5:raise ValueError('INSUFFICIENT_REFERENCE_RGB_FRAMES')
    if any(i.shape!=(k.height,k.width,3) or i.dtype!=np.uint8 for i in images):
        raise ValueError('INVALID_REFERENCE_RGB_SHAPE')
    stack=np.stack(images).astype(np.uint8)
    baseline=np.median(stack,axis=0).astype(np.uint8)
    # Frame-to-frame consistency is a camera/static-scene screening check, not an
    # automatic proof the table was empty or that the camera will remain fixed.
    median_diffs=[float(np.median(np.abs(im.astype(np.int16)-baseline.astype(np.int16)))) for im in images]
    p95=float(np.percentile(median_diffs,95))
    if p95>16.:raise ValueError('REFERENCE_SCENE_NOT_STABLE')
    png=Path(png_path);meta=Path(meta_path)
    if png.exists() or meta.exists():raise FileExistsError('REFERENCE_FILES_ALREADY_EXIST')
    png.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(png),baseline):raise OSError('CANNOT_SAVE_REFERENCE_RGB')
    obj={ 'schema':SCHEMA, 'status':'OPERATOR_DECLARED_EMPTY_TABLE_UNVERIFIED',
          'reference_png':png.name,
          'reference_rgb_sha256':hashlib.sha256(baseline.tobytes()).hexdigest(),
          'floor_reference_sha256':reference_digest(floor_ref_path),
          'camera':k.as_dict(), 'frames_collected':len(images),
          'p95_reference_frame_median_difference':round(p95,3),
          'stationary_camera_only':True,'no_guarantee_transparent_object_detected':True,
          'operator_must_verify_empty_table':True, 'not_usable_after_camera_motion':True,
          'placement_ready':False }
    meta.write_text(json.dumps(obj,indent=2)+'\n')
    return obj

def load_reference(png_path, meta_path, k, floor_ref_path):
    meta=json.loads(Path(meta_path).read_text())
    rgb=cv2.imread(str(png_path),cv2.IMREAD_COLOR)
    if meta.get('schema')!=SCHEMA or rgb is None:
        raise ValueError('INVALID_RGB_REFERENCE')
    cam=meta.get('camera',{})
    for fld,value in [('width',k.width),('height',k.height),('frame_id',k.frame_id)]:
        if cam.get(fld)!=value:raise ValueError('REFERENCE_CAMERA_MISMATCH_'+fld)
    for fld,value in [('fx',k.fx),('fy',k.fy),('cx',k.cx),('cy',k.cy)]:
        if abs(float(cam.get(fld,-100))-value)>0.01:
            raise ValueError('REFERENCE_CAMERA_INTRINSICS_CHANGED_'+fld)
    if meta.get('floor_reference_sha256')!=reference_digest(floor_ref_path):
        raise ValueError('REFERENCE_FLOOR_CALIBRATION_MISMATCH')
    if meta.get('reference_rgb_sha256')!=hashlib.sha256(rgb.tobytes()).hexdigest():
        # PNG lossless roundtrip; hash catches reference replacement.
        raise ValueError('REFERENCE_RGB_CHANGED')
    return rgb,meta

def change_mask(rgb,baseline, *, delta=28.,min_component_pixels=45,
                max_global_change_fraction=.28):
    """Return conservative RGB-change pixels (not an object mask).

    Color/exposure change can resemble an obstacle; reject large scene changes.
    A completely unchanged transparent object may remain INVISIBLE to this guard.
    """
    if rgb is None: return None,{'status':'RGB_NOT_AVAILABLE','change_fraction':None,'changed_pixels':0}
    if rgb.shape!=baseline.shape or rgb.dtype!=np.uint8 or baseline.dtype!=np.uint8:
        return None,{'status':'RGB_REFERENCE_SHAPE_MISMATCH','change_fraction':None,'changed_pixels':0}
    if not (8<=delta<=90 and 1<=min_component_pixels<=1000 and .05<=max_global_change_fraction<=.80):
        raise ValueError('INVALID_RGB_GUARD_PARAMETERS')
    x=cv2.GaussianBlur(rgb,(5,5),0).astype(np.int16)
    y=cv2.GaussianBlur(baseline,(5,5),0).astype(np.int16)
    # max single-channel difference is sensitive to transparent bottle labels/caps.
    raw=(np.max(np.abs(x-y),axis=2)>=delta).astype(np.uint8)
    fraction=float(raw.mean())
    if fraction>max_global_change_fraction:
        return None,{'status':'SCENE_CHANGED_OR_CAMERA_MOVED',
                     'change_fraction':round(fraction,5),'changed_pixels':int(raw.sum())}
    raw=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,lab,stats,_=cv2.connectedComponentsWithStats(raw,8)
    mask=np.zeros_like(raw)
    for i in range(1,n):
        if stats[i,cv2.CC_STAT_AREA]>=min_component_pixels:
            mask[lab==i]=1
    return mask,{'status':'RGB_COMPARISON_AVAILABLE_UNVERIFIED',
                 'change_fraction':round(fraction,5),'changed_pixels':int(mask.sum())}

class ConservativeObstacleMemory:
    """Fixed-camera image occupancy union of at most N recent accepted observations."""
    def __init__(self,remember_frames=4):
        if not 1<=remember_frames<=12:raise ValueError('INVALID_MEMORY_FRAMES')
        self.history=deque(maxlen=remember_frames)
        self.shape=None
    def reset(self):
        self.history.clear();self.shape=None
    def update(self,mask):
        if mask is None:
            self.reset();return None
        arr=(np.asarray(mask)>0).astype(np.uint8)
        if arr.ndim!=2:raise ValueError('INVALID_MASK')
        if self.shape is not None and arr.shape!=self.shape:self.reset()
        self.shape=arr.shape
        self.history.append(arr.copy())
        return np.maximum.reduce(list(self.history)).astype(np.uint8)
