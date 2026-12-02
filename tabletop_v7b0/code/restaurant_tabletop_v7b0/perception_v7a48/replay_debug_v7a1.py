#!/usr/bin/env python3
"""Reproduce instrumented tabletop geometry from raw captured D455 depth.

Offline, read-only. It never starts ROS or commands a robot.
"""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
from geometry_v7a import Intrinsics, analyze


def run(samples, floor_reference, output):
    samples=Path(samples); ref=json.loads(Path(floor_reference).read_text())
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    paths=sorted(samples.glob('depth_*.npz'))
    if not paths:raise ValueError(f'No depth_*.npz files in {samples}')
    rows=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as z:
            k=Intrinsics(int(z['k_width']),int(z['k_height']),float(z['fx']),
                         float(z['fy']),float(z['cx']),float(z['cy']),
                         str(z['frame_id'].item()))
            d=z['depth_m']
            stamp=float(z['capture_stamp_s'])
        base=analyze(d,k,ref,stratified_fallback=False)
        improved=analyze(d,k,ref,stratified_fallback=True)
        rows.append({'file':path.name,'capture_stamp_s':stamp,
                     'original_strategy':{'reason':base['reason'],'num_surfaces':len(base['surface_candidates']),
                                          'geometry_debug':base['geometry_debug']},
                     'with_height_band_fallback':{'reason':improved['reason'],'num_surfaces':len(improved['surface_candidates']),
                                                  'geometry_debug':improved['geometry_debug'],
                                                  'surface_candidates':improved['surface_candidates']}})
        print(path.name,'original:',base['reason'],'fallback:',improved['reason'])
        print('  elevated:',improved['geometry_debug'].get('elevated_samples'),
              'fit successes:',improved['geometry_debug']['fit_successes'],
              'largest component:',improved['geometry_debug']['largest_component_points'])
        print('  rejections:',improved['geometry_debug']['rejection_counts'])
    result={'schema':'restaurant_v7a1_offline_replay','camera_frame_only':True,
            'navigation_ready':False,'placement_ready':False,'samples':rows}
    path=output/'replay_report.json';path.write_text(json.dumps(result,indent=2)+'\n')
    print('Saved:',path)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',required=True,help='Directory with debug_depth/depth_*.npz')
    p.add_argument('--floor-reference',required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    run(a.samples,a.floor_reference,a.out)
if __name__=='__main__':main()
