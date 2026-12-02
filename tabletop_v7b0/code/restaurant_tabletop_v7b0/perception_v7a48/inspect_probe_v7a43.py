#!/usr/bin/env python3
"""Summarize v7A.4.3 baseline-point obstruction challenge (operator-annotated)."""
import argparse,json,math,statistics
from pathlib import Path

def inspect(run,scenario,probe_file):
    run=Path(run); probe=json.loads(Path(probe_file).read_text())
    summary=json.loads((run/'summary.json').read_text())
    rows=[json.loads(line) for line in (run/'diagnostics.jsonl').read_text().splitlines() if line.strip()]
    paired=[r for r in rows if r.get('rgb_pairing_status')=='PAIRED_RGB_DEPTH']
    total=len(rows);n=len(paired)
    evaluated=[r for r in paired if r.get('reference_probe',{}).get('evaluated') is True]
    pass_frames=sum(r['reference_probe']['probe_passes_current_clearance'] for r in evaluated)
    reject_frames=sum(not r['reference_probe']['probe_passes_current_clearance'] for r in evaluated)
    pixels=[r.get('probe_rgb_changed_pixels_30px') for r in evaluated]
    changed=sum(v is not None and v>=40 for v in pixels)
    displacements=[]
    for r in evaluated:
        cp=r.get('primary_candidate')
        if cp and cp.get('candidate_point_camera_m'):
            displacements.append(math.dist(cp['candidate_point_camera_m'],probe['reference_point_camera_m']))
    stable=sum(bool(r.get('stable_candidate_this_frame')) for r in paired)
    paired_ratio=n/total if total else 0
    reject_ratio=reject_frames/len(evaluated) if evaluated else 0
    pass_ratio=pass_frames/len(evaluated) if evaluated else 0
    mask_ratio=changed/len(evaluated) if evaluated else 0
    # Scores are an experimental *diagnostic*, never robot-placement certification.
    # Positive blocking conclusion requires operator to really put bottle ON marker.
    if total<20 or paired_ratio<.9 or len(evaluated)<max(20,n*.9):status='INCONCLUSIVE_INSUFFICIENT_PAIRED_PROBE_FRAMES'
    elif scenario in ('empty','restored'):
        status=('PASS_BASELINE_VISIBLY_ELIGIBLE' if pass_ratio>=.9 else 'FAIL_BASELINE_REJECTED_WITHOUT_OBJECT')
    elif mask_ratio<.8:
        status='INCONCLUSIVE_NO_STRONG_RGB_CHANGE_AT_PROBE'
    elif reject_ratio>=.9:
        status='PASS_BASELINE_REJECTED_CONDITIONAL_ON_OPERATOR_PLACEMENT'
    else:
        status='FAIL_BASELINE_STILL_ELIGIBLE_WHILE_OPERATOR_REPORTS_OCCUPIED'
    return {
        'schema':'restaurant_v7a43_challenge_report', 'scenario':scenario,
        'run':str(run),'assessment':status,
        'processed_intervals':total,'paired_intervals':n,'paired_fraction':round(paired_ratio,3),
        'baseline_probe_evaluated_frames':len(evaluated),
        'baseline_probe_eligible_frames':pass_frames,
        'baseline_probe_rejected_frames':reject_frames,
        'baseline_probe_rejected_fraction':round(reject_ratio,3),
        'frames_with_40plus_changed_rgb_pixels_in_probe_30px':changed,
        'rgb_changed_near_probe_fraction':round(mask_ratio,3),
        'median_candidate_displacement_from_empty_baseline_m':(
            round(statistics.median(displacements),4) if displacements else None),
        'stable_candidate_frames':stable,
        'camera_frame_only':True,'operator_bottle_placement_not_independently_proven':True,
        'arm_safe':False,'placement_ready':False,
        'note':'Operator must place bottle base on cyan marker; RGB change may reflect other scene changes.'
    }

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run'); ap.add_argument('--scenario',choices=['empty','restored','opaque-on-point','transparent-on-point'],required=True)
    ap.add_argument('--probe',default='config/target_probe_v7a43_05.json')
    a=ap.parse_args();print(json.dumps(inspect(a.run,a.scenario,a.probe),indent=2))
