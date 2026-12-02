#!/usr/bin/env python3
"""Rebase v7A.4.6 to a new, fixed D455 viewpoint. No autonomous manipulation.

Requires new floor calibration, operator-inspected empty RGB reference and an
unanchored v7A.4.1 baseline with saved synchronized depth/RGB NPZ files.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from make_table_anchor_v7a42 import main as _unused_anchor_cli
from surface_anchor_v7a42 import make_anchor
from probe_v7a43 import make_probe,preview as first_preview,sha as file_sha,SCHEMA as PROBE_SCHEMA,load_probe
from alternate_probe_v7a46 import build_probe,audit_probe,preview as alternate_preview,project_pixel_to_anchor_plane

BASE=Path('results/v7a46_new_empty_baseline')
FLOOR=Path('config/floor_v7a46_new.json')
RGB=Path('config/empty_table_v7a46_new.png')
META=Path('config/empty_table_v7a46_new.json')
ANCHOR=Path('config/operator_table_anchor_v7a46_new.json')
ANCHORED_RUN=Path('results/v7a46_new_anchored_baseline')
FIRST=Path('config/target_probe_v7a46_new.json')
SECOND=Path('config/alternate_probe_v7a46_new.json')
BOOT=Path('config/bootstrap_probe_v7a46_new.json')


def assert_inputs(include_depth=True):
    required=[FLOOR,RGB,META,BASE/'diagnostics.jsonl']
    for p in required:
        if not p.is_file():raise FileNotFoundError(f'MISSING_NEW_REFERENCE: {p}')
    if include_depth and len(list((BASE/'debug_depth').glob('depth_*.npz')))<5:
        raise ValueError('NEED_AT_LEAST_FIVE_NEW_VIEW_EMPTY_DEPTH_NPZ')


def suggested_anchor_pixel():
    assert_inputs(False)
    rows=[json.loads(line) for line in (BASE/'diagnostics.jsonl').read_text().splitlines() if line.strip()]
    good=[r['primary_candidate'] for r in rows
          if r.get('status')=='FREE_PATCH_CANDIDATE_UNVERIFIED' and
          (r.get('primary_candidate') or {}).get('candidate_pixel_xy') and
          (r.get('primary_candidate') or {}).get('observed_image_bbox_xyxy')]
    if len(good)<8:raise ValueError('NOT_ENOUGH_EMPTY_TABLE_CANDIDATE_FRAMES')
    pixels=np.array([x['candidate_pixel_xy'] for x in good],float)
    pixel=np.rint(np.median(pixels,axis=0)).astype(int)
    bboxes=np.array([x['observed_image_bbox_xyxy'] for x in good],float)
    if not np.all(np.isfinite(bboxes)):raise ValueError('BAD_BBOX')
    within=sum(x[0]<=pixel[0]<=x[2] and x[1]<=pixel[1]<=x[3] for x in bboxes)
    if within < max(5, int(np.ceil(.75*len(good)))):
        raise ValueError('ANCHOR_SUGGESTION_NOT_CONSISTENT_WITH_TABLE_BBOX')
    median_bbox=np.rint(np.median(bboxes,axis=0)).astype(int)
    return tuple(map(int,pixel)),tuple(map(int,median_bbox)),len(good),within


def anchor_preview():
    point,bbox,n,overlap=suggested_anchor_pixel()
    im=cv2.imread(str(RGB));
    if im is None:raise FileNotFoundError(RGB)
    x0,y0,x1,y1=bbox
    cv2.rectangle(im,(x0,y0),(x1,y1),(0,225,0),2)
    cv2.drawMarker(im,point,(0,255,255),cv2.MARKER_CROSS,24,3)
    cv2.circle(im,point,22,(0,255,255),2)
    cv2.rectangle(im,(0,0),(im.shape[1],95),(20,20,20),-1)
    cv2.putText(im,'NEW CAMERA VIEW: OPERATOR CHECK REQUIRED',(7,25),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),2)
    cv2.putText(im,'GREEN=proposed TABLE bounds; YELLOW=anchor pixel',(7,49),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
    cv2.putText(im,'Do NOT continue if these point to a shelf/floor',(7,72),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
    dst=Path('results/v7a46_new_anchor_selection_preview.png')
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(dst),im):raise OSError('PREVIEW_NOT_SAVED')
    print('PREVIEW_SAVED',dst)
    print('PROPOSED_ANCHOR_PIXEL',point,'table_box',bbox,'candidate_frames',n,'bbox_hits',overlap)
    return point


def create_anchor(confirmed):
    if not confirmed:raise ValueError('REQUIRES_EXPLICIT_--confirm-table')
    p,_,_,_=suggested_anchor_pixel()
    print('OPERATOR_CONFIRMED_TABLE_PIXEL',p)
    result=make_anchor(BASE/'debug_depth',FLOOR,RGB,META,ANCHOR,p)
    print('NEW_ANCHOR_SAVED',ANCHOR,'frames',result['frames_accepted'],'/',result['frames_seen'])



def create_bootstrap_probe():
    """Derive a temporary, audit-checked probe from NEW unanchored empty frames.

    The v7A.4.4 detector REQUIRES --target-probe even for its anchored
    baseline. This bootstrap point resolves that dependency without using any
    old-view point or disabling a detector safety condition.
    """
    assert_inputs()
    if not ANCHOR.is_file():raise FileNotFoundError(f'MISSING_NEW_ANCHOR: {ANCHOR}')
    frames=BASE/'debug_depth'
    samples=len(list(frames.glob('depth_*.npz')))
    if samples<8:raise ValueError('BOOTSTRAP_REQUIRES_EIGHT_REAL_EMPTY_DEPTH_FRAMES')
    if BOOT.is_file():
        # A preexisting bootstrap must be from THIS exact floor/anchor/RGB
        # combination, and must still pass the saved-frame clearance audit.
        load_probe(BOOT,ANCHOR,FLOOR,META)
        audit=audit_probe(BOOT,frames,floor_path=FLOOR,
                          anchor_path=ANCHOR,rgb_path=RGB,meta_path=META)
        if audit['samples']<8 or audit['probe_fraction']<.9:
            raise ValueError('EXISTING_BOOTSTRAP_NO_LONGER_PASSES_EMPTY_REPLAY')
        print('BOOTSTRAP_REUSED',BOOT,'empty_replay',audit['probe_accepted'],'/',audit['samples'])
        return
    anchor=json.loads(ANCHOR.read_text())
    meta=json.loads(META.read_text())
    if anchor.get('floor_reference_sha256')!=file_sha(FLOOR):
        raise ValueError('BOOTSTRAP_FLOOR_HASH_MISMATCH')
    if anchor.get('rgb_reference_sha256')!=meta.get('reference_rgb_sha256'):
        raise ValueError('BOOTSTRAP_RGB_HASH_MISMATCH')
    center,bbox,_,_=suggested_anchor_pixel()
    from itertools import product
    offsets=[(0,0),(8,0),(-8,0),(0,8),(0,-8),
             (16,0),(-16,0),(0,16),(0,-16),
             (12,8),(-12,8),(12,-8),(-12,-8),
             (24,0),(-24,0),(0,20),(0,-20),
             (20,12),(-20,12),(20,-12),(-20,-12)]
    rows=[json.loads(line) for line in (BASE/'diagnostics.jsonl').read_text().splitlines() if line.strip()]
    seen=set();candidates=[]
    for offset in offsets:
        candidates.append((center[0]+offset[0],center[1]+offset[1]))
    # Fallback: current-view observed candidates, never previous-view pixels.
    for row in rows:
        px=(row.get('primary_candidate') or {}).get('candidate_pixel_xy')
        if px:candidates.append(tuple(map(int,px)))
    trial=Path('results/.v7a46_new_bootstrap_probe.tmp.json')
    candidates_checked=0
    try:
        for xy in candidates:
            if xy in seen:continue
            seen.add(xy)
            x,y=xy
            if not (bbox[0]+8<=x<=bbox[2]-8 and bbox[1]+8<=y<=bbox[3]-8):continue
            try:
                xyz=project_pixel_to_anchor_plane(xy,anchor)
                proposal={
                    'schema':PROBE_SCHEMA,
                    'reference_point_camera_m':[round(float(v),5) for v in xyz],
                    'reference_pixel_xy':[int(x),int(y)],
                    'camera':anchor['camera'],
                    'floor_reference_sha256':file_sha(FLOOR),
                    'rgb_reference_meta_sha256':file_sha(META),
                    'table_anchor_sha256':file_sha(ANCHOR),
                    'empty_recording_stable_frames':0,
                    'max_empty_reference_point_spread_m':None,
                    'bootstrap_only':True,
                    'bootstrap_source':'NEW_VIEW_ANCHOR_PLANE_AND_SAVED_EMPTY_DEPTH',
                    'operator_target_placement_required':False,
                    'stationary_camera_only':True,
                    'vision_only':True,'arm_safe':False,'placement_ready':False,
                }
                trial.parent.mkdir(parents=True,exist_ok=True)
                trial.write_text(json.dumps(proposal,indent=2)+'\n')
                report=audit_probe(trial,frames,floor_path=FLOOR,
                                   anchor_path=ANCHOR,rgb_path=RGB,meta_path=META)
            except (ValueError,KeyError,IndexError) as ex:
                print('BOOTSTRAP_CANDIDATE_REJECTED',xy,str(ex),flush=True)
                continue
            candidates_checked+=1
            print('BOOTSTRAP_CANDIDATE',xy,'accepted',report['probe_accepted'],'/',report['samples'],flush=True)
            if report['samples']>=8 and report['probe_fraction']>=.9:
                BOOT.parent.mkdir(parents=True,exist_ok=True)
                BOOT.write_text(json.dumps(proposal,indent=2)+'\n')
                (Path('results/v7a46_new_bootstrap_empty_replay.json')).write_text(json.dumps(report,indent=2)+'\n')
                first_preview(BOOT,RGB,'results/v7a46_new_bootstrap_preview.png')
                print('BOOTSTRAP_SAVED',BOOT,'point_pixel',xy,'empty_replay',report['probe_accepted'],'/',report['samples'])
                print('BOOTSTRAP_IS_TEMPORARY: Next run anchor-baseline, then make-main-probe')
                return
        raise ValueError(f'NO_VALID_BOOTSTRAP_POINT_ON_NEW_VIEW; checked {candidates_checked} candidate(s).'
                         ' Reinspect anchored tabletop, floor calibration, and new empty samples; do NOT reuse old target.')
    finally:
        trial.unlink(missing_ok=True)


def create_main_probe():
    for p in (ANCHOR,ANCHORED_RUN/'diagnostics.jsonl'):
        if not p.is_file():raise FileNotFoundError(f'MISSING: {p}')
    if FIRST.exists():raise FileExistsError('REFUSING_TO_OVERWRITE_EXISTING_MAIN_PROBE')
    rows=[json.loads(line) for line in (ANCHORED_RUN/'diagnostics.jsonl').read_text().splitlines() if line.strip()]
    valid=[r for r in rows if r.get('stable_candidate_this_frame') and
        r.get('surface_anchor_status')=='MATCHED' and
        (r.get('primary_candidate') or {}).get('candidate_point_camera_m') and
        r.get('rgb_guard_status')=='RGB_COMPARISON_AVAILABLE_UNVERIFIED']
    if len(valid)<8:raise ValueError('INSUFFICIENT_STABLE_ANCHORED_EMPTY_FRAMES')
    # Do not silently accept a drifting baseline: seek a truly tight 8-frame
    # window and independently audit that proposed point on ALL saved raw frames.
    windows=[(0,valid)] if len(valid)>=8 else []
    windows += [(i,valid[i:i+8]) for i in range(len(valid)-8,-1,-1)]
    window_dir=Path('results/.v7a46_newview_probe_window')
    window_dir.mkdir(parents=True,exist_ok=True)
    diagnostics=window_dir/'diagnostics.jsonl'
    trial=Path('results/.v7a46_newview_main_probe.tmp.json')
    attempts=0
    try:
        for i,w in windows:
            attempts+=1
            trial.unlink(missing_ok=True)
            diagnostics.write_text(''.join(json.dumps(row)+'\n' for row in w))
            try:
                result=make_probe(window_dir,ANCHOR,FLOOR,META,trial)
                audit=audit_probe(trial,BASE/'debug_depth',floor_path=FLOOR,
                                 anchor_path=ANCHOR,rgb_path=RGB,meta_path=META)
            except (ValueError,KeyError,IndexError) as ex:
                continue
            if audit['samples']>=8 and audit['probe_fraction']>=.90:
                FIRST.write_text(json.dumps(result,indent=2)+'\n')
                result['probe_window_index']=i
                result['total_stable_frames_available']=len(valid)
                result['saved_empty_sample_probe_accepted']=audit['probe_accepted']
                result['saved_empty_sample_count']=audit['samples']
                (Path('results/v7a46_new_main_empty_replay.json')).write_text(json.dumps(audit,indent=2)+'\n')
                out='results/v7a46_new_original_target_preview.png'
                first_preview(FIRST,RGB,out)
                print('FIRST_PROBE_SAVED',FIRST,'window_stable_frames',result['empty_recording_stable_frames'],
                      'total_stable_frames',len(valid),'empty_replay',audit['probe_accepted'],'/',audit['samples'])
                print('FIRST_POINT_PIXEL',result['reference_pixel_xy'],'preview',out)
                return
        raise ValueError(f'NO_MAIN_POINT_PASSED_STABILITY_AND_EMPTY_REPLAY_CHECKS_ATTEMPTS_{attempts}')
    finally:
        trial.unlink(missing_ok=True)
        diagnostics.unlink(missing_ok=True)
        try:window_dir.rmdir()
        except OSError:pass


def choose_alternate():
    for p in (ANCHOR,FIRST):
        if not p.is_file():raise FileNotFoundError(f'MISSING: {p}')
    if SECOND.exists():raise FileExistsError('REFUSING_TO_OVERWRITE_SECOND_PROBE')
    base=json.loads(FIRST.read_text());a=json.loads(ANCHOR.read_text());xy=base['reference_pixel_xy']
    orig=np.asarray(base['reference_point_camera_m'],float)
    # Candidate offsets are intentionally small and balanced; each point is
    # audited against ALL new-view saved empty depth+RGB samples before selection.
    offsets=[(45,0),(-45,0),(50,-8),(-50,-8),(55,8),(-55,8),(35,20),(-35,20),
             (35,-20),(-35,-20),(60,0),(-60,0),(45,15),(-45,15),(45,-15),(-45,-15)]
    bbox=a['reference_bbox_xyxy'];cam=a['camera']
    trials=[]
    temp=Path('results/.v7a46_new_candidate_probe.tmp.json')
    try:
        for dx,dy in offsets:
            cand=(int(xy[0]+dx),int(xy[1]+dy))
            if not (0<=cand[0]<cam['width'] and 0<=cand[1]<cam['height']):continue
            if not (bbox[0]+8<=cand[0]<=bbox[2]-8 and bbox[1]+8<=cand[1]<=bbox[3]-8):continue
            try:
                xyz=project_pixel_to_anchor_plane(cand,a)
                distance=float(np.linalg.norm(xyz-orig))
                if not (.095<=distance<=.25):continue
                proposal=build_probe(ANCHOR,FIRST,cand)
                temp.write_text(json.dumps(proposal))
                audit=audit_probe(temp,BASE/'debug_depth',floor_path=FLOOR,anchor_path=ANCHOR,rgb_path=RGB,meta_path=META)
                print('CANDIDATE',cand,'distance_m',round(distance,3),'passed',audit['probe_accepted'],'/',audit['samples'],flush=True)
                trials.append((audit['probe_fraction'],audit['probe_accepted'],distance,cand,proposal,audit))
                if audit['probe_fraction']==1. and audit['samples']>=8:break
            except (ValueError,KeyError,IndexError) as ex:
                print('REJECTED_CANDIDATE',cand,str(ex),flush=True)
        if not trials:raise ValueError('NO_SECOND_PROBE_CANDIDATE_IN_VISIBLE_ANCHOR_BBOX')
        best=max(trials,key=lambda z:(z[0],z[1],-abs(z[2]-.13)))
        frac,ok,distance,cand,proposal,audit=best
        if frac<.9:raise ValueError(f'NO_SECOND_PROBE_PASSED_90PCT_EMPTY_REPLAY_BEST_{ok}_OF_{audit["samples"]}')
        SECOND.write_text(json.dumps(proposal,indent=2)+'\n')
        auditfile=Path('results/v7a46_new_alternate_empty_replay.json')
        auditfile.write_text(json.dumps(audit,indent=2)+'\n')
        previewfile=Path('results/v7a46_new_alternate_target_preview.png')
        alternate_preview(RGB,FIRST,SECOND,previewfile)
        print('SECOND_PROBE_SAVED',SECOND,'pixel',cand,'separation_m',round(distance,3),
              'empty_accepted',ok,'/',audit['samples'])
        print('REVIEW_PREVIEW',previewfile,'BEFORE_PLACING_BOTTLE')
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preview-anchor','make-anchor','make-bootstrap','make-main-probe','choose-alternate'])
    parser.add_argument('--confirm-table',action='store_true',help='Human verified proposed green box is the physical empty table')
    args=parser.parse_args()
    if args.action=='preview-anchor':anchor_preview()
    elif args.action=='make-anchor':create_anchor(args.confirm_table)
    elif args.action=='make-bootstrap':create_bootstrap_probe()
    elif args.action=='make-main-probe':create_main_probe()
    else:choose_alternate()
if __name__=='__main__':main()
