#!/usr/bin/env python3
"""v7A.4.8: read-only, offline cross-run selection of a proposed third tabletop point.

Audits both *independent* live empty/restored recordings. Does not alter the
placement detector or claim robot reachability, general safety, or semantic
recognition of transparent objects.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import cv2
import numpy as np
from alternate_probe_v7a46 import audit_probe,build_probe
from probe_v7a43 import load_probe
from surface_anchor_v7a42 import load_anchor
from geometry_v7a import Intrinsics

FLOOR=Path('config/floor_v7a46_new.json')
RGB=Path('config/empty_table_v7a46_new.png')
META=Path('config/empty_table_v7a46_new.json')
ANCHOR=Path('config/operator_table_anchor_v7a46_new.json')
MAIN=Path('config/target_probe_v7a46_new.json')
SECOND=Path('config/alternate_probe_v7a46_new.json')
FAILED=Path('results/v7a47_proposed_third_probe.json')
SAMPLES={
 'empty':Path('reference_samples/v7a47_live_empty'),
 'restored':Path('reference_samples/v7a47_live_restored')
}
OUT=Path('results/v7a48_crossrun_candidate_audit.json')
PROBE=Path('config/third_probe_v7a48_robust.json')
PREVIEW=Path('results/v7a48_robust_third_preview.png')
# Modest fixed set centered on the area that appeared more stable in the live recordings.
# Keep it sparse to run on a CPU-only Ubuntu laptop.
POINTS=[(168,200),(168,210),(178,200),(178,210),(188,200),
        (188,210),(198,200),(198,210),(208,200),(208,210),
        (228,200),(248,200),(308,200),(348,200),(348,210)]


def rank(rows, min_distance_m=.12, min_fraction=.95):
    """Require both empty recordings to pass independently; prefer separation."""
    qualified=[r for r in rows if r.get('sample_counts') and
               min(r['acceptance_fractions'].values())>=min_fraction and
               r['min_separation_m']>=min_distance_m]
    return sorted(qualified,key=lambda r:(r['min_separation_m'],
                 min(r['acceptance_fractions'].values())),reverse=True)


def validate_inputs():
    for p in [FLOOR,RGB,META,ANCHOR,MAIN,SECOND,FAILED]:
        if not p.is_file():raise FileNotFoundError(f'MISSING_SOURCE:{p}')
    for label,p in SAMPLES.items():
        n=len(list(p.glob('depth_*.npz')))
        if n<8:raise ValueError(f'INSUFFICIENT_{label.upper()}_SAMPLES:{n}')
    with np.load(sorted(SAMPLES['empty'].glob('depth_*.npz'))[0],allow_pickle=False) as f:
        intr=Intrinsics(int(f['k_width']),int(f['k_height']),float(f['fx']),float(f['fy']),
                        float(f['cx']),float(f['cy']),str(f['frame_id']))
    anchor=load_anchor(ANCHOR,intr,FLOOR,META)
    points=[load_probe(p,ANCHOR,FLOOR,META,intr)['reference_point_camera_m'] for p in [MAIN,SECOND]]
    return anchor,points


def analyze_candidate(xy,known,temporary):
    q=build_probe(ANCHOR,MAIN,xy)
    point=np.array(q['reference_point_camera_m'],dtype=float)
    dist=min(float(np.linalg.norm(point-np.asarray(x))) for x in known)
    temporary.write_text(json.dumps(q)+'\n')
    assessments={}
    for label,p in SAMPLES.items():
        assessments[label]=audit_probe(temporary,p,floor_path=FLOOR,anchor_path=ANCHOR,
                                      rgb_path=RGB,meta_path=META)
    return dict(pixel_xy=list(xy), point_camera_m=q['reference_point_camera_m'],
                min_separation_m=round(dist,4),
                sample_counts={k:a['samples'] for k,a in assessments.items()},
                accepted_counts={k:a['probe_accepted'] for k,a in assessments.items()},
                acceptance_fractions={k:a['probe_fraction'] for k,a in assessments.items()},
                rejection_reasons={k:sorted(set(r['reason'] for r in a['rows'] if not r['eligible']))
                                   for k,a in assessments.items()})


def draw_preview(selection):
    im=cv2.imread(str(RGB))
    if im is None:raise ValueError('RGB_REFERENCE_IMAGE_UNREADABLE')
    positions=[(tuple(json.loads(MAIN.read_text())['reference_pixel_xy']),'MAIN',(255,190,0)),
               (tuple(json.loads(SECOND.read_text())['reference_pixel_xy']),'SECOND',(0,165,255)),
               (tuple(json.loads(FAILED.read_text())['reference_pixel_xy']),'FAILED THIRD',(0,0,255)),
               (tuple(selection['pixel_xy']),'PROPOSED THIRD',(255,255,0))]
    for xy,label,color in positions:
        cv2.drawMarker(im,xy,color,cv2.MARKER_TILTED_CROSS,20,2)
        cv2.circle(im,xy,15,color,2)
    cv2.rectangle(im,(0,0),(im.shape[1],110),(15,15,15),-1)
    lines=['v7A.4.8 / NEW THIRD-POINT CANDIDATE (VISION ONLY)',
           'CYAN = proposed THIRD point; RED = failed previous third',
           'Orange = SECOND point; other mark = MAIN point',
           'CHECK physically: bottle BASE must cover proposed CYAN point']
    for i,line in enumerate(lines):
        cv2.putText(im,line,(8,20+i*24),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
    PREVIEW.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(PREVIEW),im):raise OSError(f'PREVIEW_SAVE_FAILED:{PREVIEW}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify-only',action='store_true',help='Audit but never write a probe file')
    args=p.parse_args()
    _,known=validate_inputs()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    temp=OUT.parent/'.v7a48_candidate_temp.json'
    rows=[]
    try:
        for xy in POINTS:
            try:
                r=analyze_candidate(xy,known,temp);rows.append(r)
                print('CHECK',tuple(xy),
                      f"empty={r['accepted_counts']['empty']}/{r['sample_counts']['empty']}",
                      f"restored={r['accepted_counts']['restored']}/{r['sample_counts']['restored']}",
                      f"nearest_known={r['min_separation_m']:.3f}m",flush=True)
            except (ValueError,KeyError,IndexError) as e:
                rows.append({'pixel_xy':list(xy),'error':str(e)})
    finally:temp.unlink(missing_ok=True)
    eligible=rank(rows)
    data={'schema':'v7a48_two_empty_run_candidate_audit',
          'source':'actual_v7a47_empty_and_restored_saved_rgb_depth_samples',
          'selection_min_fraction_per_run':.95,'selection_min_distance_m':.12,
          'sampled_points':len(rows),'qualified_points':len(eligible),
          'recommended':eligible[0] if eligible else None,'all_results':rows,
          'fixed_camera_only':True,'operator_must_confirm_actual_table_point':True,
          'uncertainty':'Replay of 20 frames from two recordings, NOT 100% general safety',
          'algorithm_modified':False,'camera_frame_only':True,'arm_safe':False,
          'placement_ready':False,'automatic_table_recognition':False}
    OUT.write_text(json.dumps(data,indent=2)+'\n')
    if not eligible:
        print('NO_ROBUST_CANDIDATE: adjust view rather than reduce clearance thresholds')
        return 2
    winner=eligible[0]
    print('RECOMMENDED',winner['pixel_xy'],'empty',winner['accepted_counts']['empty'],
          'restored',winner['accepted_counts']['restored'],'distance_m',winner['min_separation_m'])
    if not args.verify_only:
        if PROBE.exists():
            existing=json.loads(PROBE.read_text())
            if existing['reference_pixel_xy']!=winner['pixel_xy']:
                raise FileExistsError(f'EXISTING_PROBE_CONFLICT:{PROBE}')
            print('EXISTING_SAME_PROBE_PRESERVED',PROBE)
        else:
            probe=build_probe(ANCHOR,MAIN,tuple(winner['pixel_xy']))
            probe['development_label']='v7a48_offline_robust_third_candidate_not_approved'
            probe['proof']='TWO_SAVED_EMPTY_SCENE_RUNS_NOT_ARM_SAFE'
            probe['independent_empty_replay_counts']=winner['accepted_counts']
            probe['operator_target_placement_required']=True
            PROBE.parent.mkdir(parents=True,exist_ok=True)
            PROBE.write_text(json.dumps(probe,indent=2)+'\n')
            print('NEW_PROBE_SAVED',PROBE)
    draw_preview(winner)
    print('AUDIT_SAVED',OUT,'PREVIEW_SAVED',PREVIEW)
    return 0

if __name__=='__main__':raise SystemExit(main())
