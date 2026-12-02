#!/usr/bin/env python3
"""Fixed-camera, read-only tabletop SAMPLE-GRID audit on saved empty D455 frames.

NOT a robot-arm safety map. Does not infer the full physical table boundary,
and does not command a robot. Existing v7A.4.6 perception is unchanged.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from alternate_probe_v7a46 import audit_probe, build_probe, project_pixel_to_anchor_plane
from probe_v7a43 import load_probe
from surface_anchor_v7a42 import load_anchor
from geometry_v7a import Intrinsics

DEFAULTS = {
    'floor': Path('config/floor_v7a46_new.json'),
    'rgb': Path('config/empty_table_v7a46_new.png'),
    'meta': Path('config/empty_table_v7a46_new.json'),
    'anchor': Path('config/operator_table_anchor_v7a46_new.json'),
    'main': Path('config/target_probe_v7a46_new.json'),
    'second': Path('config/alternate_probe_v7a46_new.json'),
    'samples': Path('reference_samples/v7a46_newview_empty'),
    'out': Path('results/v7a47_workspace_audit.json'),
    'preview': Path('results/v7a47_workspace_sample_grid.png'),
    'third': Path('results/v7a47_proposed_third_probe.json'),
}


def passes_criterion(row):
    return row['sample_frames'] >= 8 and row['accepted_fraction'] >= .9


def min_separation_m(point_m, known_points):
    x = np.array(point_m, dtype=float)
    return min(float(np.linalg.norm(x - np.asarray(p, dtype=float))) for p in known_points)


def rank_candidates(rows):
    """Only consider points independently confirmed in >=90% of empty samples.

    Rank by separation from BOTH existing targets; do not claim safe placement.
    """
    valid = [r for r in rows if passes_criterion(r) and r['min_separation_m'] >= .11]
    return sorted(valid, key=lambda r: (r['min_separation_m'], r['accepted_fraction']), reverse=True)


def run(args):
    cfg = {k: Path(getattr(args, k)) for k in DEFAULTS}
    for k in ('floor','rgb','meta','anchor','main','second'):
        if not cfg[k].is_file():
            raise FileNotFoundError(f'MISSING {k}: {cfg[k]}')
    paths = sorted(cfg['samples'].glob('depth_*.npz'))
    if len(paths) < 8:
        raise ValueError('NEED_AT_LEAST_8_SAVED_EMPTY_D455_FRAMES')
    with np.load(paths[0], allow_pickle=False) as f:
        intr = Intrinsics(int(f['k_width']), int(f['k_height']), float(f['fx']),
                          float(f['fy']), float(f['cx']), float(f['cy']), str(f['frame_id']))
    anchor = load_anchor(cfg['anchor'], intr, cfg['floor'], cfg['meta'])
    known = [load_probe(cfg[k], cfg['anchor'], cfg['floor'], cfg['meta'], intr) for k in ('main','second')]
    reference_points = [r['reference_point_camera_m'] for r in known]
    anchor_box = [int(v) for v in anchor['reference_bbox_xyxy']]
    # Explicit SAMPLE grid, never a complete dense safety map.
    # Fixed-size 21-point stratified audit: deliberately sparse for a CPU-only laptop.
    x_values = [anchor_box[0]+d for d in (48,68,108,148,188,228,248)]
    y_values = [anchor_box[1]+d for d in (20,30,40)]
    x_values = [x for x in x_values if x < anchor_box[2]-10]
    y_values = [y for y in y_values if y < anchor_box[3]-10]
    if len(x_values) > 20 or len(y_values) > 10:
        raise ValueError('EXCESSIVE_SAMPLE_GRID_REVIEW_CAMERA_BBOX')
    out = cfg['out'];out.parent.mkdir(parents=True,exist_ok=True)
    temp = out.parent/'.v7a47_current_probe.tmp.json'
    rows = []
    try:
        for y in y_values:
            for x in x_values:
                xy = (x,y)
                # Reuse verified 3D projection, never a guessed depth.
                try:
                    point = project_pixel_to_anchor_plane(xy, anchor)
                    proposal = build_probe(cfg['anchor'], cfg['main'], xy)
                    temp.write_text(json.dumps(proposal)+'\n')
                    audit = audit_probe(temp, cfg['samples'], floor_path=cfg['floor'],
                                        anchor_path=cfg['anchor'], rgb_path=cfg['rgb'],
                                        meta_path=cfg['meta'])
                    row = {
                        'pixel_xy': [x,y], 'point_camera_m': [round(float(v),5) for v in point],
                        'sample_frames': int(audit['samples']),
                        'accepted_frames': int(audit['probe_accepted']),
                        'accepted_fraction': float(audit['probe_fraction']),
                        'min_separation_m': round(min_separation_m(point, reference_points),4),
                        'rejection_reasons': sorted(set(r['reason'] for r in audit['rows'] if not r['eligible'])),
                        'passes_90pct_empty_test': bool(audit['passes_90pct_empty_replay']),
                    }
                    rows.append(row)
                    print('SAMPLE',xy, f"accepted={row['accepted_frames']}/{row['sample_frames']}",
                          f"distance_from_nearest_existing={row['min_separation_m']:.3f}m", flush=True)
                except (ValueError,KeyError,IndexError) as e:
                    rows.append({'pixel_xy':[x,y], 'error': str(e), 'sample_frames':0,
                                 'accepted_frames':0, 'accepted_fraction':0.,
                                 'min_separation_m':0.})
    finally:
        temp.unlink(missing_ok=True)
    candidates=rank_candidates(rows)
    selection=candidates[0] if candidates else None
    result={
        'schema':'v7a47_fixed_view_sampled_coverage',
        'status':'PROVISIONAL_GRID_AUDIT_NOT_PLACEMENT_READY',
        'camera_fixed_required': True,
        'only_empty_table_frames':True,
        'all_supported_frames_operator_assumed_empty':True,
        'not_robot_reachable':True,
        'not_complete_table_boundary':True,
        'not_physical_safety_coverage':True,
        'not_transparent_object_validation':True,
        'table_anchor_bbox_pixels':anchor_box,
        'known_points_pixels':[p['reference_pixel_xy'] for p in known],
        'known_points_camera_m':reference_points,
        'sample_count':len(rows),
        'sampled_points_passing_90pct':sum(passes_criterion(x) for x in rows),
        'candidate_third_points_separated_11cm':len(candidates),
        'recommended_third_point':selection,
        'sampled_point_results':rows,
        'notes':'Eligibility is geometry+RGB-reference replay only. The grid is coarse; report counts, not a verified safe area percentage.'
    }
    out.write_text(json.dumps(result,indent=2)+'\n')
    image=cv2.imread(str(cfg['rgb']))
    if image is None:raise ValueError('CANNOT_OPEN_RGB_REFERENCE')
    a,b,c,d=anchor_box
    cv2.rectangle(image,(a,b),(c,d),(0,180,0),2)
    for row in rows:
        xy=tuple(row['pixel_xy']);fr=row['accepted_fraction']
        color=(80,200,70) if fr>=.9 else (0,220,255) if fr>=.5 else (0,65,210)
        cv2.circle(image,xy,4,color,-1)
    for point,label,color in [(known[0]['reference_pixel_xy'],'MAIN',(255,255,0)),
                              (known[1]['reference_pixel_xy'],'SECOND',(255,170,0))]:
        p=tuple(map(int,point));cv2.drawMarker(image,p,color,cv2.MARKER_TILTED_CROSS,20,2)
        cv2.putText(image,label,(p[0]-15,p[1]-15),cv2.FONT_HERSHEY_SIMPLEX,.35,color,1)
    if selection:
        xy=tuple(selection['pixel_xy']);cv2.circle(image,xy,12,(255,0,255),2)
        cv2.drawMarker(image,xy,(255,0,255),cv2.MARKER_CROSS,20,2)
        probe=build_probe(cfg['anchor'],cfg['main'],xy)
        probe['development_label']='PROPOSED_THIRD_POINT_FOR_OPERATOR_INSPECTION_ONLY'
        probe['proof']='SAVED_EMPTY_FRAMES_ONLY_NOT_OBJECT_BLOCKING'
        probe['source_audit_json']=str(out)
        cfg['third'].parent.mkdir(parents=True,exist_ok=True)
        if cfg['third'].exists():
            # Do not silently overwrite an operator-approved probe.
            print('THIRD_PROBE_EXISTS_NOT_OVERWRITTEN',cfg['third'])
        else:
            cfg['third'].write_text(json.dumps(probe,indent=2)+'\n')
    cv2.rectangle(image,(0,0),(image.shape[1],110),(15,15,15),-1)
    for i,line in enumerate([
        'v7A.4.7 SAMPLE-GRID (EMPTY TABLE OFFLINE ONLY)',
        'GREEN >=90% accepted / YELLOW partial / RED mostly rejected',
        'CYAN=main, ORANGE=second, MAGENTA=proposed third',
        'Operator must verify all markers are on the REAL table',
    ]):
        cv2.putText(image,line,(8,20+i*23),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
    cfg['preview'].parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(cfg['preview']),image):raise OSError('CANNOT_SAVE_PREVIEW')
    print('AUDIT_SAVED',out)
    print('GRID_RESULT',result['sampled_points_passing_90pct'],'/',result['sample_count'],
          'sampled points accepted >=90%; do NOT read as area coverage')
    if selection:
        print('THIRD_PROPOSAL',selection['pixel_xy'],
              'distance_from_nearest_existing_m',selection['min_separation_m'],
              'empty_frames',f"{selection['accepted_frames']}/{selection['sample_frames']}")
    else:print('NO_THIRD_PROPOSAL: improve camera coverage before expanding tests')
    print('PREVIEW_SAVED',cfg['preview'])
    return result


def make_parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key,path in DEFAULTS.items():
        p.add_argument('--'+key, type=str, default=str(path))
    return p

if __name__=='__main__':
    run(make_parser().parse_args())
