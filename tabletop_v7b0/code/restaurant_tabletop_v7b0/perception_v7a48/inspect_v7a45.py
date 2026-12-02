#!/usr/bin/env python3
"""v7A.4.5: retrospective full-vs-settled audit of a fixed-camera placement-point challenge.

Read-only diagnostic; an observed unoccupied tabletop is not proof of collision-free arm placement.
Do not mask the startup transition in the raw results: publish BOTH full-run and settled figures.
"""
from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path

SCENARIOS = ('empty', 'opaque-on-point', 'transparent-on-point', 'restored',
             'opaque-away', 'transparent-away')

def ratio(a,b):
    return round(a/b,4) if b else None

def check_run(path, scenario, *, settle_frames=5):
    path=Path(path)
    rows=[json.loads(x) for x in (path/'diagnostics.jsonl').read_text().splitlines() if x.strip()]
    paired=[r for r in rows if r.get('rgb_pairing_status')=='PAIRED_RGB_DEPTH']
    if not 0<=settle_frames<=min(20,len(paired)):
        raise ValueError('INVALID_SETTLE_FRAME_COUNT')
    def metrics(sample):
        evaluated=[r for r in sample if (r.get('reference_probe') or {}).get('evaluated') is True]
        accepted=sum((r['reference_probe'].get('probe_passes_current_clearance') is True) for r in evaluated)
        rejected=sum((r['reference_probe'].get('probe_passes_current_clearance') is False) for r in evaluated)
        reasons=Counter((r.get('reference_probe') or {}).get('reason','NOT_EVALUATED') for r in sample)
        outcomes=Counter(r.get('status','UNKNOWN') for r in sample)
        return dict(paired_frames=len(sample), evaluated_frames=len(evaluated),
            evaluation_coverage=ratio(len(evaluated),len(sample)),
            accepted=accepted,rejected=rejected,
            accepted_fraction=ratio(accepted,len(evaluated)),rejected_fraction=ratio(rejected,len(evaluated)),
            probe_reasons=dict(reasons),placement_status=dict(outcomes),
            no_anchor_match=sum(r.get('reason')=='NO_SURFACE_MATCHES_OPERATOR_ANCHOR' for r in sample),
            strong_rgb_local_change_frames=sum((r.get('probe_rgb_changed_pixels_30px') or 0)>=40 for r in sample),
            weak_rgb20_local_change_frames=sum(((r.get('probe_rgb_sensitivity_audit') or {}).get('probe_rgb_weak20_pixels_30px') or 0)>=150 for r in sample))
    full=metrics(paired)
    settled=metrics(paired[settle_frames:]); first=metrics(paired[:settle_frames])
    valid_sync=len(rows)>=20 and len(paired)>=.9*len(rows)
    valid_cov=full['evaluated_frames']>=.9*len(paired)
    case= 'INCONCLUSIVE_INSUFFICIENT_PAIRED_OR_EVALUATED_FRAMES'
    if valid_sync and valid_cov:
        if scenario in ('empty','restored'):
            if (full['accepted_fraction'] or 0)>=.9:
                case='PASS_FULL_RUN_EMPTY_PROBE'
            elif (settled['accepted_fraction'] or 0)>=.9 and settled['evaluated_frames']>=20:
                case='PASS_SETTLED_RECOVERY_ONLY_FULL_RUN_BELOW_TARGET'
            else:case='FAIL_EMPTY_POINT_STILL_REJECTED'
        elif scenario in ('opaque-on-point','transparent-on-point'):
            if (full['rejected_fraction'] or 0)>=.9:
                case='PASS_CONSERVATIVE_PROBE_REJECTION_NOT_OBJECT_RECOGNITION'
            else:case='FAIL_OCCUPIED_PROBE_NOT_CONSISTENTLY_REJECTED'
        else:case='DIAGNOSTIC_ONLY_OFF_POINT_NO_EXPECTED_OUTCOME'
    return dict(schema='restaurant_v7a45_robustness_audit',run=str(path),scenario=scenario,
        assessment=case,processing_intervals=len(rows),paired_fraction=ratio(len(paired),len(rows)),
        transition_window_is_diagnostic_not_safety_exemption=True,
        transition_frames_excluded_from_settled_report=settle_frames,
        full_run=full,first_n_paired_frames=first,settled_paired_frames=settled,
        transparent_object_recognition_verified=False,operator_hand_presence_not_automatically_recognized=True,
        independent_physical_object_position_unverified=True,
        camera_frame_only=True,manipulation_ready=False,arm_safe=False,navigation_ready=False)

def audit(root,settle_frames=5,required=('empty','opaque-on-point','transparent-on-point','restored')):
    root=Path(root);out={}
    for case in SCENARIOS:
        p=root/f'v7a45_{case}_01'
        if p.joinpath('diagnostics.jsonl').is_file():
            out[case]=check_run(p,case,settle_frames=settle_frames)
        elif case in required:
            raise FileNotFoundError('REQUIRED_RUN_NOT_FOUND: '+str(p))
    return dict(schema='restaurant_v7a45_full_and_settled_report',
        settle_frames=settle_frames,conditions=out,unverified_arm_placement=True,
        note='Settled statistics supplement but never replace full-run outcomes.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',default='results')
    parser.add_argument('--settle-frames',type=int,default=5)
    parser.add_argument('--out',default='results/v7a45_robustness_report.json')
    parser.add_argument('--optional-only',action='store_true',help='Report any new runs present; do not demand four repeated runs')
    args=parser.parse_args()
    res=audit(args.results_root,args.settle_frames,required=() if args.optional_only else ('empty','opaque-on-point','transparent-on-point','restored'))
    dest=Path(args.out);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(res,indent=2)+'\n')
    for name,report in res['conditions'].items():
        raw=report['full_run'];settled=report['settled_paired_frames']
        print(name,report['assessment'])
        print('  raw accepted/rejected',raw['accepted'],raw['rejected'],'evaluated',raw['evaluated_frames'])
        print('  after transition accepted/rejected',settled['accepted'],settled['rejected'],
              'evaluated',settled['evaluated_frames'], 'probe reasons:',settled['probe_reasons'])
    print('SAVED',dest)
