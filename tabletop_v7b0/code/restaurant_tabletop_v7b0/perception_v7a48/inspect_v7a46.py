#!/usr/bin/env python3
"""Audit alternate placement-point challenge; raw and settled statistics retained."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from inspect_v7a45 import check_run
SCENARIOS=('empty','opaque-on-point','transparent-on-point','restored')

def run_report(root,settle_frames=5):
    root=Path(root);by={}
    for case in SCENARIOS:
        p=root/f'v7a46_{case}_01'
        if not (p/'diagnostics.jsonl').exists():continue
        audit=check_run(p,case,settle_frames=settle_frames)
        rows=[json.loads(line) for line in (p/'diagnostics.jsonl').read_text().splitlines() if line.strip()]
        paired=[r for r in rows if r.get('rgb_pairing_status')=='PAIRED_RGB_DEPTH']
        pts=np.array([r['primary_candidate']['candidate_point_camera_m'] for r in paired if
                      (r.get('primary_candidate') or {}).get('candidate_point_camera_m')],dtype=float)
        jumps=int(np.count_nonzero(np.linalg.norm(np.diff(pts,axis=0),axis=1)>.05)) if len(pts)>1 else 0
        audit['candidate_jumps_over_5cm']=jumps
        audit['stable_candidate_frames']=sum(r.get('stable_candidate_this_frame') is True for r in paired)
        audit['surface_anchor_unmatched_frames']=sum(r.get('reason')=='NO_SURFACE_MATCHES_OPERATOR_ANCHOR' for r in paired)
        by[case]=audit
    eligible=len(by)==4
    return {'schema':'v7a46_second_point_robustness_audit',
            'complete_challenge':eligible,'cases':by,
            'requires_operator_confirmed_base_on_new_target':True,
            'independent_object_footprint_not_verified':True,
            'vision_only':True,'arm_safe':False,'navigation_ready':False,
            'note':'Diagnostics cannot establish physical arm-safe placement or semantic recognition.'}
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-root',default='results')
    ap.add_argument('--settle-frames',type=int,default=5)
    ap.add_argument('--out',default='results/v7a46_second_point_report.json')
    args=ap.parse_args()
    output=run_report(args.results_root,args.settle_frames)
    dst=Path(args.out);dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps(output,indent=2)+'\n')
    for case,d in output['cases'].items():
        s=d['full_run']
        print(f"{case}: {d['assessment']}; paired {s['paired_frames']}/{d['processing_intervals']}; "
              f"point eligible {s['accepted']} rejected {s['rejected']} evaluated {s['evaluated_frames']}; "
              f"candidate jumps >5cm {d['candidate_jumps_over_5cm']}")
    print('COMPLETE',output['complete_challenge'])
    print('SAVED',dst)
