#!/usr/bin/env python3
"""Analyze extra read-only visibility diagnostics from Restaurant v3.1."""
import argparse
import json
from pathlib import Path
from pose_quality_v31 import summarize_jsonl

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dir',required=True,help='Run folder containing pose_quality_v31.jsonl')
    p.add_argument('--top',type=int,default=12)
    args=p.parse_args()
    data=summarize_jsonl(Path(args.dir)/'pose_quality_v31.jsonl')
    for tr in data['tracks'][:args.top]:
        print('\nT{tracklet_id}: {observations} frames; eligible raised-hand frames={eligible_raised_hand_frames}; '
              'eligible with other wrist unreliable={eligible_with_other_wrist_unreliable}'.format(**tr))
        print('  States:',tr['states'])
        print('  Keypoint issues:',tr['quality_issues'])
        print('  Maximum wave history samples:',tr['max_wave_history_samples'],
              'max amplitude:',tr['max_wave_amplitude_shoulder_widths'],
              'max reversals:',tr['max_wave_reversals'])
    (Path(args.dir)/'pose_quality_summary_v31.json').write_text(json.dumps(data,indent=2))
    print('\nSaved: ',Path(args.dir)/'pose_quality_summary_v31.json')
