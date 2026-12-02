#!/usr/bin/env python3
"""Pinned empty-table reference point for stationary-camera adversarial placement tests.

Audits a baseline point; never commands an arm or declares manipulation safety.
"""
from __future__ import annotations
import argparse,hashlib,json,statistics
from pathlib import Path
import numpy as np

SCHEMA='restaurant_v7a43_reference_probe'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def make_probe(empty_run,anchor_path,floor_path,rgb_meta_path,out_path):
    out=Path(out_path).expanduser()
    if out.exists():raise FileExistsError('PROBE_FILE_EXISTS')
    rows=[json.loads(line) for line in (Path(empty_run)/'diagnostics.jsonl').read_text().splitlines() if line.strip()]
    stable=[r for r in rows if r.get('stable_candidate_this_frame') and
            r.get('surface_anchor_status')=='MATCHED' and
            r.get('primary_candidate',{}).get('candidate_point_camera_m') and
            r.get('rgb_guard_status')=='RGB_COMPARISON_AVAILABLE_UNVERIFIED']
    if len(stable)<8:raise ValueError('NOT_ENOUGH_STABLE_EMPTY_FRAMES')
    pts=np.asarray([r['primary_candidate']['candidate_point_camera_m'] for r in stable],dtype=float)
    pix=np.asarray([r['primary_candidate']['candidate_pixel_xy'] for r in stable],dtype=float)
    if pts.shape[1:]!=(3,) or not np.isfinite(pts).all():raise ValueError('INVALID_BASELINE_POINTS')
    med=np.median(pts,axis=0)
    maxdev=float(np.max(np.linalg.norm(pts-med,axis=1)))
    if maxdev>.045:raise ValueError('EMPTY_POINT_TOO_VARIABLE')
    anchor=json.loads(Path(anchor_path).read_text())
    floor_hash=sha(floor_path)
    if anchor.get('floor_reference_sha256')!=floor_hash:
        raise ValueError('FLOOR_REFERENCE_MISMATCH')
    meta=json.loads(Path(rgb_meta_path).read_text())
    if anchor.get('rgb_reference_sha256')!=meta.get('reference_rgb_sha256'):
        raise ValueError('RGB_REFERENCE_MISMATCH')
    ids=set(r.get('frame_id') for r in stable)
    if ids!={anchor['camera']['frame_id']}:raise ValueError('BASELINE_FRAME_ID_MISMATCH')
    obj={
        'schema':SCHEMA,'reference_point_camera_m':[round(float(v),5) for v in med],
        'reference_pixel_xy':[int(round(v)) for v in np.median(pix,axis=0)],
        'camera':anchor['camera'],'floor_reference_sha256':floor_hash,
        'rgb_reference_meta_sha256':sha(rgb_meta_path),
        'table_anchor_sha256':sha(anchor_path),
        'empty_recording_stable_frames':len(stable),
        'max_empty_reference_point_spread_m':round(maxdev,4),
        'operator_target_placement_required':True,
        'stationary_camera_only':True,
        'vision_only':True,'arm_safe':False,'placement_ready':False,
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(obj,indent=2)+'\n')
    return obj

def load_probe(path, anchor_path, floor_path, rgb_meta_path, camera=None):
    probe=json.loads(Path(path).read_text())
    if probe.get('schema')!=SCHEMA:raise ValueError('INVALID_REFERENCE_PROBE_SCHEMA')
    for key,p in [('floor_reference_sha256',floor_path),
                  ('rgb_reference_meta_sha256',rgb_meta_path),
                  ('table_anchor_sha256',anchor_path)]:
        if probe.get(key)!=sha(p):raise ValueError('STALE_PROBE_'+key)
    xyz=np.asarray(probe.get('reference_point_camera_m'),float)
    if xyz.shape!=(3,) or not np.isfinite(xyz).all() or xyz[2]<=0:
        raise ValueError('INVALID_REFERENCE_PROBE_XYZ')
    if camera is not None:
        cam=probe['camera']
        if cam['frame_id']!=camera.frame_id or cam['width']!=camera.width or cam['height']!=camera.height:
            raise ValueError('PROBE_CAMERA_MISMATCH')
        for key in ('fx','fy','cx','cy'):
            if abs(float(cam[key])-float(getattr(camera,key)))>.01:
                raise ValueError('PROBE_INTRINSICS_MISMATCH')
    return probe

def roi_rgb_changed(mask,xy,radius_px=30):
    if mask is None:return None
    m=np.asarray(mask)
    if m.ndim!=2:raise ValueError('INVALID_RGB_PROBE_MASK')
    x,y=[int(v) for v in xy]
    h,w=m.shape
    if not (0<=x<w and 0<=y<h):raise ValueError('PROBE_PIXEL_OUTSIDE_IMAGE')
    x0=max(0,x-radius_px);x1=min(w,x+radius_px+1)
    y0=max(0,y-radius_px);y1=min(h,y+radius_px+1)
    yy,xx=np.ogrid[y0:y1,x0:x1]
    area=(xx-x)**2+(yy-y)**2<=radius_px**2
    return int(np.count_nonzero((m[y0:y1,x0:x1]>0)&area))

def preview(probe_path,rgb_path,out_path):
    import cv2
    meta=json.loads(Path(probe_path).read_text())
    img=cv2.imread(str(rgb_path))
    if img is None:raise ValueError('MISSING_PREVIEW_RGB')
    x,y=meta['reference_pixel_xy']
    cv2.drawMarker(img,(x,y),(255,255,0),cv2.MARKER_TILTED_CROSS,24,3)
    cv2.circle(img,(x,y),30,(255,255,0),2)
    cv2.putText(img,'PROBE: put bottle BASE at cyan cross',(6,35),cv2.FONT_HERSHEY_SIMPLEX,.56,(255,255,0),2,cv2.LINE_AA)
    Path(out_path).parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(out_path),img):raise ValueError('CANNOT_SAVE_PROBE_PREVIEW')
    return out_path

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--empty-run',required=True)
    ap.add_argument('--anchor',required=True)
    ap.add_argument('--floor',required=True)
    ap.add_argument('--rgb-meta',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--preview-rgb')
    ap.add_argument('--preview-out',default='results/target_probe_preview.png')
    a=ap.parse_args()
    res=make_probe(a.empty_run,a.anchor,a.floor,a.rgb_meta,a.out)
    print(json.dumps(res,indent=2))
    if a.preview_rgb:
        print('PREVIEW',preview(a.out,a.preview_rgb,a.preview_out))
