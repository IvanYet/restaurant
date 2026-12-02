#!/usr/bin/env python3
"""Replays synchronized saved RGB+depth to audit the EMPTY reference point.

This replays saved frames, not actual validation of object location or safety.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from geometry_v7a import Intrinsics,validate_floor_ref
from placement_v7a42 import PlacementParams,analyze_placement,PlacementContinuityTracker
from rgb_guard_v7a4 import load_reference,change_mask,ConservativeObstacleMemory
from surface_anchor_v7a42 import load_anchor
from probe_v7a43 import load_probe,roi_rgb_changed

def replay(samples, floor_file, rgb_file, meta_file, anchor_file, probe_file, out_file):
    files=sorted(Path(samples).expanduser().glob('depth_*.npz'))
    if not files:raise ValueError('NO_SAVED_FRAMES')
    floor_file=Path(floor_file).expanduser().resolve(); floor=json.loads(floor_file.read_text())
    gate=PlacementContinuityTracker(required_frames=4)
    memory=ConservativeObstacleMemory(remember_frames=4)
    rows=[];baseline=None;anchor=None;probe=None
    for src in files:
        with np.load(src,allow_pickle=False) as d:
            if 'rgb_bgr' not in d:raise ValueError('REPLAY_REQUIRES_SYNCHRONIZED_RAW_RGB')
            k=Intrinsics(int(d['k_width']),int(d['k_height']),float(d['fx']),float(d['fy']),
              float(d['cx']),float(d['cy']),str(d['frame_id']))
            depth=np.asarray(d['depth_m']);rgb=np.asarray(d['rgb_bgr'])
        validate_floor_ref(floor,k)
        if baseline is None:
            baseline,_=load_reference(rgb_file,meta_file,k,floor_file)
            anchor=load_anchor(anchor_file,k,floor_file,meta_file)
            probe=load_probe(probe_file,anchor_file,floor_file,meta_file,k)
        mask,guard=change_mask(rgb,baseline)
        if mask is None:
            memory.reset();gate.reset()
            diag=dict(status='NO_SAFE_CANDIDATE',reason=guard['status'],primary_candidate=None,
                      reference_probe={'evaluated':False,'reason':'RGB_GUARD_REJECTED'})
        else:
            blocked=memory.update(mask)
            diag=analyze_placement(depth,k,floor,params=PlacementParams(),height_min=.66,height_max=.82,
                  preferred_point_camera_m=gate.preferred_point_camera_m,
                  additional_blocked_image_mask=blocked,surface_anchor=anchor,
                  probe_point_camera_m=probe['reference_point_camera_m'])
            diag.update(gate.update(diag))
        diag['rgb_guard_status']=guard['status']
        diag['probe_rgb_changed_pixels_30px']=roi_rgb_changed(mask,probe['reference_pixel_xy'])
        rows.append({'source':src.name,'diagnostic':diag})
        print(src.name,diag['status'],'probe:',diag.get('reference_probe',{}).get('probe_passes_current_clearance'))
    out=Path(out_file).expanduser()
    if out.exists():raise FileExistsError('WILL_NOT_OVERWRITE_REPLAY')
    out.parent.mkdir(parents=True,exist_ok=True)
    result=dict(schema='restaurant_v7a43_offline_replay',samples=len(rows),
        tested_with_saved_frames_only=True,operator_placement_not_proven=True,arm_safe=False,results=rows)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print('SAVED',out)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--samples',required=True)
    ap.add_argument('--floor',required=True)
    ap.add_argument('--rgb',required=True)
    ap.add_argument('--meta',required=True)
    ap.add_argument('--anchor',required=True)
    ap.add_argument('--probe',required=True)
    ap.add_argument('--out',required=True)
    a=ap.parse_args()
    replay(a.samples,a.floor,a.rgb,a.meta,a.anchor,a.probe,a.out)
