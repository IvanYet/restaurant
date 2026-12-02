#!/usr/bin/env python3
"""Compact read-only report for a v4a table-audit run. No ROS needed."""
import argparse
import json
import statistics
from collections import Counter,defaultdict
from pathlib import Path


def generate(folder):
    folder=Path(folder)
    summary=json.loads((folder/'table_summary.json').read_text())
    filepath=folder/'table_observations.jsonl'
    if not filepath.exists():
        raise FileNotFoundError('No table_observations.jsonl (2D-only image mode?)')
    snapshots=sorted((folder/'previews').glob('*.jpg')) if (folder/'previews').exists() else []
    bywindow=defaultdict(lambda:Counter())
    planes=[]; reasons=Counter();frames=0
    for line in filepath.read_text().splitlines():
        if not line.strip():continue
        r=json.loads(line);frames+=1
        t=int(float(r.get('elapsed_s',0))//10)*10
        bywindow[t]['frames']+=1
        bywindow[t]['rois']+=len(r.get('candidates',[]))
        for c in r.get('candidates',[]):
            if c.get('plane_valid'):
                bywindow[t]['plane_hypotheses']+=1
                planes.append(c)
            else:reasons[c.get('reason','UNKNOWN')]+=1
    text=[]
    text.append('====== RESTAURANT V4a TABLE AUDIT ======')
    text.append('Run: '+str(folder))
    s=summary['stats']
    for key in ('rgb_received','frames_processed','table_rois_detected',
                'frames_no_table_roi','horizontal_plane_hypotheses',
                'paired_rgbd','latest_rgb_replaced','stale_after_inference',
                'stale_after_geometry','frame_errors'):
        text.append(f'{key}: {s.get(key,0)}')
    text.append('p95_model_ms: '+str(summary.get('p95_model_ms')))
    text.append('Preview screenshots: '+str(len(snapshots)))
    text.append('\nTime(s)   Frames   TableROIs   HorizontalPlaneHypotheses')
    for t,v in sorted(bywindow.items()):
        text.append(f'{t:02d}-{t+10:02d}      {v["frames"]:4}     {v["rois"]:4}          {v["plane_hypotheses"]:4}')
    if planes:
        text.append('Candidate plane Z depth median (NOT verified tables): %.2f m'%(
            statistics.median(float(p['plane_xyz_camera_m'][2]) for p in planes)))
    text.append('ROI rejection reasons: '+json.dumps(dict(reasons.most_common(8))))
    text.append('Frame pairing failures: '+json.dumps(summary.get('reasons',{})))
    text.append('Safety: camera-frame hypotheses only; no verified tables/nav/placement goals.')
    return '\n'.join(text)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',required=True)
    args=p.parse_args()
    print(generate(args.dir))
