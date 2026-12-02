#!/usr/bin/env python3
"""Print source-separated RGB-depth pairing and placement statistics from a v7A.4.2 run."""
from __future__ import annotations
import argparse,json,statistics
from pathlib import Path

def inspect(path):
    root=Path(path).expanduser()
    summary=json.loads((root/'summary.json').read_text())
    rows=[]
    diag=root/'diagnostics.jsonl'
    if diag.exists():
        rows=[json.loads(line) for line in diag.read_text().splitlines() if line.strip()]
    pairs=[x for x in rows if x.get('rgb_pairing_status')=='PAIRED_RGB_DEPTH']
    gaps=[float(x['rgb_depth_gap_ms']) for x in pairs if x.get('rgb_depth_gap_ms') is not None]
    p=summary.get('pairing',{}).get('stats',{})
    s=summary.get('stats',{})
    anchored=[r for r in pairs if r.get('surface_anchor_status')=='MATCHED']
    primaries=[r['primary_candidate'] for r in pairs if r.get('primary_candidate')]
    result={
        'run':str(root.resolve()),
        'camera_depth_received':s.get('depth_received',0),
        'camera_rgb_received':s.get('rgb_received',0),
        'camera_pairs_formed':p.get('paired',0),
        'geometry_ticks_using_matched_pairs':s.get('paired_inputs_processed',0),
        'no_matched_pair_ticks':s.get('NO_MATCHED_RGB_DEPTH_PAIR',0),
        'missing_camera_info_ticks':s.get('STALE_OR_MISSING_CAMERA_INFO',0),
        'rgb_scene_change_or_invalid_rejections':s.get('rgb_guard_rejections',0),
        'geometry_no_safe_candidate':sum(1 for x in pairs if x.get('status')=='NO_SAFE_CANDIDATE'),
        'free_patch_candidates':sum(1 for x in pairs if x.get('status')=='FREE_PATCH_CANDIDATE_UNVERIFIED'),
        'stable_candidate_frames':s.get('stable_candidate_frames',0),
        'pair_stamp_gap_median_ms':round(statistics.median(gaps),3) if gaps else None,
        'pair_stamp_gap_max_ms':round(max(gaps),3) if gaps else None,
        'unmatched_depth_timeouts':p.get('depth_unmatched_timeout',0),
        'unmatched_rgb_timeouts':p.get('rgb_unmatched_timeout',0),
        'buffer_overflow_depth':p.get('depth_buffer_overflow',0),
        'buffer_overflow_rgb':p.get('rgb_buffer_overflow',0),
        'anchored_surface_matched_frames':len(anchored),
        'background_surfaces_explicitly_rejected':sum(
            a.get('status')=='REJECTED_NON_TARGET_SURFACE'
            for r in pairs for a in r.get('surface_assessments',[])),
        'frames_with_rgb_table_obstacle_cells':sum(
            p.get('rgb_changed_obstacle_cells',0)>0 for p in primaries),
        'frames_with_rgb_near_edge_contact_components':sum(
            p.get('rgb_contact_components_associated',0)>0 for p in primaries),
        'median_rgb_table_obstacle_cells':(statistics.median(
            [p.get('rgb_changed_obstacle_cells',0) for p in primaries]) if primaries else None),
        'still_read_only':summary.get('read_only'),
    }
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',help='v7A.4.2 results folder containing summary.json')
    args=ap.parse_args()
    print(json.dumps(inspect(args.run),indent=2))
