#!/usr/bin/env python3
"""Offline v7A.3 geometry/placement replay, no ROS and no navigation."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from geometry_v7a import Intrinsics
from placement_v7a3 import PlacementParams, analyze_placement, PlacementContinuityTracker

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--samples',required=True)
    ap.add_argument('--floor-reference',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--object-radius-m',type=float,default=.045)
    ap.add_argument('--edge-margin-m',type=float,default=.055)
    ap.add_argument('--obstacle-margin-m',type=float,default=.065)
    a=ap.parse_args()
    out=Path(a.out).expanduser();out.mkdir(parents=True,exist_ok=True)
    if (out/'replay_report.json').exists():raise SystemExit('Refusing to overwrite report')
    ref=json.loads(Path(a.floor_reference).expanduser().read_text())
    params=PlacementParams(object_radius_m=a.object_radius_m,edge_margin_m=a.edge_margin_m,
                           obstacle_margin_m=a.obstacle_margin_m)
    gate=PlacementContinuityTracker()
    rows=[]
    for sample in sorted(Path(a.samples).expanduser().glob('depth_*.npz')):
        with np.load(sample,allow_pickle=False) as x:
            k=Intrinsics(int(x['k_width']),int(x['k_height']),float(x['fx']),
                         float(x['fy']),float(x['cx']),float(x['cy']),str(x['frame_id']))
            diag=analyze_placement(x['depth_m'],k,ref,params=params,preferred_point_camera_m=gate.preferred_point_camera_m)
        diag.update(gate.update(diag))
        diag['temporal_consistency_fixed_camera_only']=diag['stable_candidate_this_frame']
        rows.append(dict(filename=sample.name,result=diag))
        c=diag['primary_candidate']
        print(sample.name,diag['status'],c['candidate_point_camera_m'] if c else '-',flush=True)
    if not rows:raise SystemExit('No NPZ samples found')
    report=dict(schema='restaurant_v7a3_replay',samples=len(rows),
                status_counts=dict(Counter(r['result']['status'] for r in rows)),
                stable_frames=sum(r['result'].get('stable_candidate_this_frame',False) for r in rows),
                diagnostic_rows=rows,read_only=True,placement_ready=False)
    (out/'replay_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('SAVED',out/'replay_report.json')
if __name__=='__main__':main()
