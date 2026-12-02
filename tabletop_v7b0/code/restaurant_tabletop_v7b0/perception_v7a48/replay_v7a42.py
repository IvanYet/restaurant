#!/usr/bin/env python3
"""Offline v7A.4.2 lab replay. RGB guard requires raw synchronized RGB in each NPZ.

Older v7A.3 depth-only NPZ files are useful for geometry-regression testing,
but cannot establish RGB-assisted obstacle detection.
"""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from geometry_v7a import Intrinsics,validate_floor_ref
from placement_v7a42 import PlacementParams,analyze_placement,PlacementContinuityTracker
from surface_anchor_v7a42 import load_anchor
from rgb_guard_v7a4 import load_reference,change_mask,ConservativeObstacleMemory

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--samples',required=True)
    ap.add_argument('--floor-reference',required=True)
    ap.add_argument('--rgb-reference',required=True)
    ap.add_argument('--rgb-reference-meta',required=True)
    ap.add_argument('--table-anchor',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--height-min',type=float,default=.66)
    ap.add_argument('--height-max',type=float,default=.82)
    ap.add_argument('--rgb-change-threshold',type=float,default=28.)
    ap.add_argument('--rgb-memory-frames',type=int,default=4)
    args=ap.parse_args(argv)
    out=Path(args.out).expanduser().resolve()
    if out.exists() and any(out.iterdir()):raise SystemExit('Refusing to overwrite '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    floor_path=Path(args.floor_reference).expanduser().resolve()
    ref=json.loads(floor_path.read_text())
    samples=sorted(Path(args.samples).expanduser().glob('depth_*.npz'))
    if not samples:raise SystemExit('No depth_*.npz samples')
    gate=PlacementContinuityTracker()
    memory=ConservativeObstacleMemory(args.rgb_memory_frames)
    params=PlacementParams()
    base=None;anchor=None;rows=[]
    for src in samples:
        with np.load(src,allow_pickle=False) as npz:
            k=Intrinsics(int(npz['k_width']),int(npz['k_height']),
                 float(npz['fx']),float(npz['fy']),float(npz['cx']),float(npz['cy']),
                 str(npz['frame_id']))
            validate_floor_ref(ref,k)
            depth=np.asarray(npz['depth_m'])
            rgb=np.asarray(npz['rgb_bgr']) if 'rgb_bgr' in npz else None
        if base is None:
            base,_=load_reference(args.rgb_reference,args.rgb_reference_meta,k,floor_path)
            anchor=load_anchor(args.table_anchor,k,floor_path,args.rgb_reference_meta)
        mask,guard=change_mask(rgb,base,delta=args.rgb_change_threshold)
        if mask is None:
            memory.reset();gate.reset()
            diag=dict(schema='restaurant_v7a42_placement_diagnostic',
                 status='NO_SAFE_CANDIDATE',reason=guard['status'],primary_candidate=None,
                 frame_id=k.frame_id,placement_ready=False,arm_safe=False,
                 navigation_ready=False,camera_frame_only=True)
        else:
            combined=memory.update(mask)
            diag=analyze_placement(depth,k,ref,params=params,height_min=args.height_min,
                     height_max=args.height_max,preferred_point_camera_m=gate.preferred_point_camera_m,
                     additional_blocked_image_mask=combined,surface_anchor=anchor)
        diag.update(gate.update(diag))
        diag.update(rgb_guard_status=guard['status'],rgb_changed_pixels=guard.get('changed_pixels',0))
        rows.append({'filename':src.name,'diagnostic':diag})
        cp=diag.get('primary_candidate')
        print(src.name,diag['status'],guard['status'],
              cp and cp['rgb_changed_obstacle_cells'],flush=True)
    rep=dict(schema='restaurant_v7a42_replay',samples=len(rows),
             status_counts=dict(Counter(r['diagnostic']['status'] for r in rows)),
             rgb_guard_counts=dict(Counter(r['diagnostic']['rgb_guard_status'] for r in rows)),
             raw_rgb_required=True,auto_table_recognition=False,
             placement_ready=False,navigation_ready=False,read_only=True,results=rows)
    (out/'replay_report.json').write_text(json.dumps(rep,indent=2)+'\n')
    cp_cells=[r['diagnostic'].get('primary_candidate',{}).get('rgb_changed_obstacle_cells',0)
              for r in rows if r['diagnostic'].get('primary_candidate')]
    print('PROVISIONAL_CANDIDATES',len(cp_cells),
          'FRAMES_WITH_RGB_CONTACT_OR_PLANE_CELLS',sum(x>0 for x in cp_cells))
    print('SAVED',out/'replay_report.json')
if __name__=='__main__':main()
