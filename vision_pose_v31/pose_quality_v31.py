#!/usr/bin/env python3
"""Read-only per-track pose & gesture visibility diagnostics.

This module must never modify WaveDetector tracks or decision thresholds.
All reports are temporary tracklet observations, not person identities.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import median
from wave_logic_v2 import valid_raised_sides, swing_stats


def _num(x):
    try:
        val = float(x)
    except (ValueError, TypeError):
        return None
    return round(val, 4) if math.isfinite(val) else None


def quality_of(track, state, detector):
    """Return per-track, current-frame quality; no state changes, no mutation."""
    k = track.keypoints
    result = {
        'tracklet_id': int(track.tid),
        'display_state': state,
        'person_box_confidence': _num(track.confidence),
        'shoulder_width_px': None,
        'keypoint_confidence': {},
        'ui_both_wrists_trustworthy': False,
        'raised_sides_eligible': [],
        'wave_history': {},
        'quality_issues': [],
        'tracking_identity_verified': False,
    }
    if len(k) < 17:
        result['quality_issues'].append('KEYPOINTS_MISSING')
        return result
    ids = {'left_shoulder':5, 'right_shoulder':6, 'left_wrist':9, 'right_wrist':10}
    for name, idx in ids.items():
        p=k[idx]
        result['keypoint_confidence'][name]=_num(p[2])
        if not all(math.isfinite(v) for v in p):
            result['quality_issues'].append(name.upper() + '_NONFINITE')
        elif p[2]<detector.min_kp_conf:
            result['quality_issues'].append(name.upper()+'_LOW_CONFIDENCE')
    ls, rs=k[5], k[6]
    if all(math.isfinite(v) for p in (ls,rs) for v in p):
        span=math.hypot(ls[0]-rs[0],ls[1]-rs[1])
        result['shoulder_width_px']=round(span,2)
        if span<15.0:
            result['quality_issues'].append('SHOULDERS_TOO_CLOSE')
    result['ui_both_wrists_trustworthy'] = (
        len(result['quality_issues']) == 0)
    sides=valid_raised_sides(k,min_conf=detector.min_kp_conf)
    result['raised_sides_eligible']=sorted(sides)
    for side in ('left','right'):
        h=list(track.history[side])
        amp, rev=0.0, 0
        if h:
            rev,amp=swing_stats([v.x for v in h],detector.reversal_threshold)
        elapsed=(h[-1].t-h[0].t) if len(h)>1 else 0.0
        result['wave_history'][side]={
            'observations': len(h),
            'span_s': round(elapsed,3),
            'amplitude_shoulder_widths': round(amp,3),
            'reversals': rev,
            'enough_samples': len(h)>=detector.wave_min_samples,
            'enough_duration': elapsed>=detector.wave_min_duration_s,
            'enough_amplitude': amp>=detector.wave_amplitude,
            'enough_reversals': rev>=detector.min_reversals,
            'eligible_current_frame': side in sides,
        }
    result['one_hand_eligible_with_other_wrist_unreliable']=(
        bool(sides) and any(name.endswith('WRIST_LOW_CONFIDENCE') or name.endswith('WRIST_NONFINITE')
                            for name in result['quality_issues']))
    return result


def summarize_jsonl(path):
    import json
    from pathlib import Path
    by_track=defaultdict(lambda:{'frames':0, 'states':Counter(), 'issues':Counter(),
                                  'eligible_frames':0, 'eligible_with_other_wrist_unreliable':0,
                                  'max_wave_samples':0, 'max_amplitude':0.0,
                                  'max_reversals':0})
    rows=0
    with Path(path).expanduser().open() as f:
        for line in f:
            if not line.strip():continue
            frame=json.loads(line)
            rows+=1
            for track in frame.get('tracks',[]):
                d=by_track[int(track['tracklet_id'])]
                d['frames']+=1
                d['states'][track['display_state']]+=1
                d['issues'].update(track['quality_issues'])
                d['eligible_frames']+=int(bool(track['raised_sides_eligible']))
                d['eligible_with_other_wrist_unreliable']+=int(track['one_hand_eligible_with_other_wrist_unreliable'])
                for hist in track['wave_history'].values():
                    d['max_wave_samples']=max(d['max_wave_samples'],hist['observations'])
                    d['max_amplitude']=max(d['max_amplitude'],hist['amplitude_shoulder_widths'])
                    d['max_reversals']=max(d['max_reversals'],hist['reversals'])
    records=[]
    for tid, d in sorted(by_track.items(),key=lambda a:-a[1]['frames']):
        records.append({'tracklet_id':tid,'observations':d['frames'],
                        'states':dict(d['states']),'quality_issues':dict(d['issues']),
                        'eligible_raised_hand_frames':d['eligible_frames'],
                        'eligible_with_other_wrist_unreliable':d['eligible_with_other_wrist_unreliable'],
                        'max_wave_history_samples':d['max_wave_samples'],
                        'max_wave_amplitude_shoulder_widths':d['max_amplitude'],
                        'max_wave_reversals':d['max_reversals']})
    return {'frames_logged':rows,'tracks':records,
            'note':'Tracklets are temporary, not verified customer identities; maxima are not necessarily from the same instant.'}
