#!/usr/bin/env python3
"""Operator-selected fixed-camera support surface anchor (not semantic recognition).

Built from empty-table *depth* samples and tied to exact floor/RGB references.
A fixed camera and unchanged table are required. No robot-arm reachability claim.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from geometry_v7a import Intrinsics, validate_floor_ref
from placement_v7a4 import PlacementParams, analyze_placement
from rgb_guard_v7a4 import reference_digest,load_reference

SCHEMA='restaurant_v7a42_operator_surface_anchor'

def sample_intrinsics(sample):
    return Intrinsics(int(sample['k_width']),int(sample['k_height']),
        float(sample['fx']),float(sample['fy']),float(sample['cx']),float(sample['cy']),
        str(sample['frame_id']))

def compare_surface_to_anchor(surface,anchor,*, max_center_m=.18,max_height_m=.055,
                              max_normal_deg=14.,min_bbox_iou=.28):
    point=np.asarray(surface['point_camera_m'],dtype=float)
    ref=np.asarray(anchor['reference_point_camera_m'],dtype=float)
    normal=np.asarray(surface['surface_normal_camera'],dtype=float)
    nref=np.asarray(anchor['reference_normal_camera'],dtype=float)
    a=np.asarray(surface['observed_image_bbox_xyxy'],dtype=float)
    b=np.asarray(anchor['reference_bbox_xyxy'],dtype=float)
    overlap=np.maximum(0.,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    ia=float(np.prod(overlap))
    aa=float(np.prod(np.maximum(0.,a[2:]-a[:2])))
    bb=float(np.prod(np.maximum(0.,b[2:]-b[:2])))
    iou=ia/max(aa+bb-ia,1e-10)
    d=float(np.linalg.norm(point-ref))
    dh=abs(float(surface['height_above_floor_m'])-float(anchor['reference_height_m']))
    dot=float(np.dot(normal,nref)/(np.linalg.norm(normal)*np.linalg.norm(nref)))
    theta=float(np.degrees(np.arccos(np.clip(abs(dot),-1.,1.))))
    # A fitted *representative point* is not a persistent table center. A bottle
    # can occlude plane inliers and move this point by >20 cm even though the
    # observed physical tabletop plane and image footprint stay unchanged.
    # The alternative match MUST pass stricter support-plane, normal, height,
    # image overlap, AND operator-click checks together. Never relax the
    # background-surface rejection simply by increasing max_center_m.
    plane_separation_m=float(abs(np.dot(ref-point,normal/max(np.linalg.norm(normal),1e-9))))
    click=anchor.get('operator_selected_support_pixel_xy')
    target_in_bbox=False if click is None else bool(
        a[0]<=click[0]<=a[2] and a[1]<=click[1]<=a[3])
    center_rule=(d<=max_center_m and dh<=max_height_m and theta<=max_normal_deg and iou>=min_bbox_iou)
    footprint_plane_rule=(iou>=.84 and dh<=.03 and theta<=8. and
                          plane_separation_m<=.03 and target_in_bbox)
    ok=center_rule or footprint_plane_rule
    return dict(accepted=bool(ok),center_distance_m=round(d,4),height_delta_m=round(dh,4),
                normal_angle_deg=round(theta,2),bbox_iou=round(iou,4),
                anchor_point_to_surface_plane_m=round(plane_separation_m,4),
                operator_pixel_in_surface_bbox=target_in_bbox,
                match_method=('CENTER_AND_BBOX' if center_rule else
                              'OVERLAPPING_COPLANAR_FOOTPRINT' if footprint_plane_rule else 'REJECTED'))

def _choose_sample_surface(diag, target_pixel):
    candidate=[]
    for a in diag['surface_assessments']:
        if a['status']!='FREE_PATCH_CANDIDATE_UNVERIFIED':continue
        x0,y0,x1,y1=a['observed_image_bbox_xyxy']
        x,y=target_pixel
        if x0<=x<=x1 and y0<=y<=y1:
            candidate.append(a)
    if len(candidate)!=1:return None
    a=candidate[0]
    if a.get('depth_foreground_obstacle_cells',99)>8:return None
    return a

def make_anchor(samples_dir,floor_path,rgb_png,rgb_meta,out_file,target_pixel,
                *,height_min=.66,height_max=.82,require_frames=5):
    samples=sorted(Path(samples_dir).glob('depth_*.npz'))
    if len(samples)<require_frames:raise ValueError('NOT_ENOUGH_SAVED_EMPTY_DEPTH_FRAMES')
    floor_path=Path(floor_path).resolve();floor=json.loads(floor_path.read_text())
    anchor_rows=[];kref=None;rgb_sha=None
    for path in samples:
        with np.load(path,allow_pickle=False) as n:
            k=sample_intrinsics(n)
            if kref is None:
                _,rgb_meta_obj=load_reference(rgb_png,rgb_meta,k,floor_path)
                rgb_sha=rgb_meta_obj['reference_rgb_sha256']
                kref=k
            elif k!=kref:
                raise ValueError('CAMERA_INTRINSICS_CHANGED_IN_EMPTY_SAMPLES')
            validate_floor_ref(floor,k)
            d=np.asarray(n['depth_m'])
        diag=analyze_placement(d,k,floor,params=PlacementParams(),height_min=height_min,height_max=height_max)
        a=_choose_sample_surface(diag,target_pixel)
        if a is not None:anchor_rows.append(a)
    if len(anchor_rows)<require_frames:raise ValueError(f'INSUFFICIENT_CONSISTENT_EMPTY_SURFACE_FRAMES_{len(anchor_rows)}')
    pts=np.asarray([a['source_plane_point_camera_m'] for a in anchor_rows],dtype=float)
    normals=np.asarray([a['source_surface_normal_camera'] for a in anchor_rows],dtype=float)
    height=np.asarray([a['surface_height_m'] for a in anchor_rows],dtype=float)
    bboxes=np.asarray([a['observed_image_bbox_xyxy'] for a in anchor_rows],dtype=float)
    med=np.median(pts,axis=0)
    dispersions=np.linalg.norm(pts-med,axis=1)
    if np.percentile(dispersions,90)>.11 or np.ptp(height)>.04:
        raise ValueError('EMPTY_REFERENCE_SURFACE_UNSTABLE')
    normal=np.median(normals,axis=0)
    normal=normal/np.linalg.norm(normal)
    anchor=dict(schema=SCHEMA,
        operator_selected_support_pixel_xy=[int(target_pixel[0]),int(target_pixel[1])],
        reference_point_camera_m=[round(float(x),5) for x in med],
        reference_normal_camera=[round(float(x),6) for x in normal],
        reference_height_m=round(float(np.median(height)),5),
        reference_bbox_xyxy=[int(round(x)) for x in np.median(bboxes,axis=0)],
        frames_accepted=len(anchor_rows),frames_seen=len(samples),
        max_accepted_reference_spread_m=round(float(np.max(dispersions)),4),
        camera=kref.as_dict(),floor_reference_sha256=reference_digest(floor_path),
        rgb_reference_sha256=rgb_sha,
        operator_must_verify_table_pixel_on_empty_rgb=True,
        fixed_camera_only=True,not_semantic_table_recognition=True,
        placement_ready=False,arm_safe=False,nav_ready=False)
    dest=Path(out_file).expanduser()
    if dest.exists():raise FileExistsError('REFUSING_TO_OVERWRITE_ANCHOR')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(anchor,indent=2)+'\n')
    return anchor

def load_anchor(path,k,floor_path,rgb_meta_path):
    anchor=json.loads(Path(path).read_text())
    if anchor.get('schema')!=SCHEMA:raise ValueError('INVALID_TABLE_ANCHOR_SCHEMA')
    if anchor['floor_reference_sha256']!=reference_digest(floor_path):
        raise ValueError('TABLE_ANCHOR_FLOOR_REFERENCE_CHANGED')
    meta=json.loads(Path(rgb_meta_path).read_text())
    if anchor['rgb_reference_sha256']!=meta.get('reference_rgb_sha256'):
        raise ValueError('TABLE_ANCHOR_RGB_REFERENCE_CHANGED')
    original=anchor['camera']
    if (original.get('frame_id')!=k.frame_id or original.get('width')!=k.width or original.get('height')!=k.height):
        raise ValueError('TABLE_ANCHOR_CAMERA_CHANGED')
    for fld in ('fx','fy','cx','cy'):
        if abs(float(original[fld])-float(getattr(k,fld)))>.01:
            raise ValueError('TABLE_ANCHOR_CAMERA_INTRINSICS_CHANGED')
    for key,shape in [('reference_point_camera_m',(3,)),('reference_normal_camera',(3,)),('reference_bbox_xyxy',(4,))]:
        arr=np.asarray(anchor[key],float)
        if arr.shape!=shape or not np.isfinite(arr).all():raise ValueError('INVALID_TABLE_ANCHOR_'+key)
    return anchor
