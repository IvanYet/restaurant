#!/usr/bin/env python3
"""Offline reproducible probe analysis using saved synchronized *raw* RGB+depth NPZ.

For evaluation only: does not change robot state and does not command hardware.
"""
import argparse,json,statistics,sys
from collections import Counter
from pathlib import Path
import numpy as np,cv2
from geometry_v7a import Intrinsics
from placement_v7a42 import analyze_placement,PlacementParams
from rgb_guard_v7a4 import change_mask,ConservativeObstacleMemory,load_reference
from surface_anchor_v7a42 import load_anchor
from probe_v7a43 import load_probe,roi_rgb_changed
from rgb_probe_v7a44 import probe_rgb_differences

CASES={'empty':'v7a43_empty_01','opaque':'v7a43_opaque-on-point_01',
       'transparent':'v7a43_transparent-on-point_01','restored':'v7a43_restored_01'}

def audit(recording_root,config_dir,delta):
    folder=Path(config_dir)
    floor_path=folder/'floor_v7a41_02.json'
    anchor_path=folder/'operator_table_anchor_05.json'
    rgb_path=folder/'empty_table_rgb_v7a41_05.png'
    meta_path=folder/'empty_table_rgb_v7a41_05.json'
    probe_path=folder/'target_probe_v7a43_05.json'
    floor=json.loads(floor_path.read_text())
    results={}
    for scenario,rundir in CASES.items():
        memory=ConservativeObstacleMemory(4)
        samples=sorted((Path(recording_root)/rundir/'debug_depth').glob('depth_*.npz'))
        if not samples:raise FileNotFoundError('NO_SAVED_RGB_DEPTH_SAMPLES_'+str(Path(recording_root)/rundir))
        diag=[]
        for path in samples:
            with np.load(path,allow_pickle=False) as n:
                k=Intrinsics(int(n['k_width']),int(n['k_height']),float(n['fx']),float(n['fy']),float(n['cx']),float(n['cy']),str(n['frame_id']))
                depth=np.asarray(n['depth_m']);rgb=np.asarray(n['rgb_bgr'])
            ref,_=load_reference(rgb_path,meta_path,k,floor_path)
            anchor=load_anchor(anchor_path,k,floor_path,meta_path)
            probe=load_probe(probe_path,anchor_path,floor_path,meta_path,k)
            mask,status=change_mask(rgb,ref,delta=delta)
            d=analyze_placement(depth,k,floor,params=PlacementParams(),height_min=.66,height_max=.82,
                additional_blocked_image_mask=memory.update(mask),surface_anchor=anchor,
                probe_point_camera_m=probe['reference_point_camera_m'])
            evidence=probe_rgb_differences(rgb,ref,probe['reference_pixel_xy'],30)
            pr=d.get('reference_probe',{})
            matched=[a for a in d.get('surface_assessments',[]) if a.get('anchor_match',{}).get('accepted')]
            diag.append({
                'status':d['status'],'reason':d['reason'],
                'anchor_match':d.get('surface_anchor_status'),
                'probe_evaluated':pr.get('evaluated',False),
                'probe_passes':pr.get('probe_passes_current_clearance'),
                'anchor_methods':[a['anchor_match'].get('match_method') for a in matched],
                'standard28_mask_pixels_in_probe':roi_rgb_changed(mask,probe['reference_pixel_xy']),
                'weak_rgb20_pixels_in_probe':evidence['probe_rgb_weak20_pixels_30px'],
                'raw_rgb28_pixels_in_probe':evidence['probe_rgb_standard28_pixels_30px'],
            })
        checked=[r for r in diag if r['probe_evaluated']]
        weak=[r['weak_rgb20_pixels_in_probe'] for r in diag]
        results[scenario]={
            'samples':len(diag),
            'probe_evaluated':len(checked),
            'probe_eligible':sum(r['probe_passes'] is True for r in checked),
            'probe_rejected':sum(r['probe_passes'] is False for r in checked),
            'no_safe_candidate_frames':sum(r['status']=='NO_SAFE_CANDIDATE' for r in diag),
            'anchor_matched_frames':sum(r['anchor_match']=='MATCHED' for r in diag),
            'coplanar_footprint_match_frames':sum('OVERLAPPING_COPLANAR_FOOTPRINT' in r['anchor_methods'] for r in diag),
            'weak20_pixel_count_median':statistics.median(weak),
            'weak20_pixel_count_min':min(weak),
            'weak20_pixel_count_max':max(weak),
            'frames_with_150plus_weak20_pixels':sum(v>=150 for v in weak),
            'standard_rgb_mask_frames_with_40plus_probe_pixels':sum(r['standard28_mask_pixels_in_probe']>=40 for r in diag),
            'frame_details':diag,
        }
    return {'schema':'restaurant_v7a44_offline_probe_audit',
            'rgb_guard_threshold_used_for_placement':delta,
            'weak20_rgb_counts_are_diagnostics_only':True,
            'samples_are_first_saved_frames_not_complete_35s_live_runs':True,
            'arm_safe':False,'placement_ready':False,'conditions':results}

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--recording-root',required=True,help='Folder containing v7a43_empty_01, ...')
    ap.add_argument('--config-dir',default='config')
    ap.add_argument('--rgb-change-threshold',type=int,default=28)
    ap.add_argument('--out',default='results/v7a44_replay_audit.json')
    a=ap.parse_args()
    result=audit(a.recording_root,a.config_dir,a.rgb_change_threshold)
    dest=Path(a.out);dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print('SAVED',dest)
    for key,r in result['conditions'].items():
        print(f"{key}: samples={r['samples']} anchor_matches={r['anchor_matched_frames']} "
              f"probe_rejected={r['probe_rejected']}/{r['probe_evaluated']} "
              f"probe_eligible={r['probe_eligible']} "
              f"weak20_median_pixels={r['weak20_pixel_count_median']} "
              f"strong_mask_frames={r['standard_rgb_mask_frames_with_40plus_probe_pixels']}")
