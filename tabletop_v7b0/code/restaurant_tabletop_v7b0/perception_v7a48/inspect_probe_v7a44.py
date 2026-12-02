#!/usr/bin/env python3
"""Report live fixed-camera probe challenge; vision evidence, NOT manipulation safety."""
import argparse,json,statistics
from pathlib import Path


def inspect(run,scenario,probe_file):
    run=Path(run)
    probe=json.loads(Path(probe_file).read_text())
    rows=[json.loads(line) for line in (run/'diagnostics.jsonl').read_text().splitlines() if line.strip()]
    paired=[r for r in rows if r.get('rgb_pairing_status')=='PAIRED_RGB_DEPTH']
    evaluated=[r for r in paired if r.get('reference_probe',{}).get('evaluated') is True]
    accept=sum(r['reference_probe'].get('probe_passes_current_clearance') is True for r in evaluated)
    reject=sum(r['reference_probe'].get('probe_passes_current_clearance') is False for r in evaluated)
    weak=[r.get('probe_rgb_sensitivity_audit',{}).get('probe_rgb_weak20_pixels_30px') for r in paired]
    strong=[r.get('probe_rgb_changed_pixels_30px') for r in paired]
    strong_detect=sum(v is not None and v>=40 for v in strong)
    weak_detect=sum(v is not None and v>=150 for v in weak)
    no_safe=sum(r.get('status')=='NO_SAFE_CANDIDATE' for r in paired)
    no_anchor=sum(r.get('reason')=='NO_SURFACE_MATCHES_OPERATOR_ANCHOR' for r in paired)
    n=len(rows);p=len(paired);q=len(evaluated)
    ratio=lambda numerator,denominator:round(numerator/denominator,3) if denominator else 0.0
    if n<20 or ratio(p,n)<.9 or q<max(20,p*.9):
        status='INCONCLUSIVE_NOT_ENOUGH_PAIRED_AND_EVALUATED_FRAMES'
    elif scenario in ('empty','restored'):
        status=('PASS_EMPTY_BASELINE_ELIGIBLE' if ratio(accept,q)>=.9 else 'FAIL_EMPTY_BASELINE_REJECTED')
    elif ratio(reject,q)<.9:
        status='FAIL_OCCUPIED_REFERENCE_POINT_ACCEPTED'
    elif ratio(strong_detect,p)>=.8:
        status='PASS_GEOMETRIC_REJECTION_WITH_STRONG_RGB_CHANGE_UNVERIFIED'
    elif ratio(weak_detect,p)>=.8:
        status='PASS_GEOMETRIC_REJECTION_WITH_WEAK_RGB_CHANGE_DIAGNOSTIC_ONLY'
    else:
        status='GEOMETRIC_REJECTION_PASS_BUT_RGB_OBJECT_EVIDENCE_UNPROVEN'
    return {
        'schema':'restaurant_v7a44_challenge_report', 'run':str(run),'scenario':scenario,
        'assessment':status, 'processing_intervals':n,'paired_intervals':p,'paired_fraction':ratio(p,n),
        'probe_evaluated_frames':q,'probe_evaluation_coverage':ratio(q,p),
        'probe_accepted_frames':accept,'probe_rejected_frames':reject,
        'probe_rejected_fraction_of_evaluated':ratio(reject,q),
        'no_safe_candidate_frames':no_safe, 'anchor_not_matched_frames':no_anchor,
        'frames_with_40plus_standard_rgb_change_pixels':strong_detect,
        'frames_with_150plus_weak_rgb20_change_pixels':weak_detect,
        'weak_change_is_diagnostic_only':True,'operator_on_point_placement_not_independently_verified':True,
        'transparent_materials_not_fully_observable':True,
        'frame_id':probe['camera']['frame_id'], 'camera_frame_only':True,
        'arm_safe':False,'placement_ready':False, 'navigation_ready':False,
        'note':'Geometric probe rejection does not certify the entire bottle footprint or physical-arm safety.'
    }

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run');parser.add_argument('--scenario',choices=['empty','restored','opaque-on-point','transparent-on-point'],required=True)
    parser.add_argument('--probe',default='config/target_probe_v7a43_05.json')
    args=parser.parse_args()
    print(json.dumps(inspect(args.run,args.scenario,args.probe),indent=2))
