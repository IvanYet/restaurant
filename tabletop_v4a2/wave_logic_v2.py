#!/usr/bin/env python3
"""Conservative, dependency-free candidate detector for COCO-17 human poses (v2).

Events are *candidates*, not an identity claim or a navigation command.
Track IDs are temporary IoU tracklets; ambiguity fails closed.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import hypot, isfinite
from statistics import median
from typing import Dict, List, Optional, Tuple

BBox = Tuple[float, float, float, float]
KPoint = Tuple[float, float, float]
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_WRIST, RIGHT_WRIST = 9, 10


@dataclass
class Detection:
    bbox: BBox
    keypoints: List[KPoint]
    confidence: float


@dataclass
class Event:
    tracklet_id: int
    event_type: str
    side: str
    timestamp_s: float
    bbox_xyxy: BBox
    confidence: float
    wrist_xy: Tuple[float, float]
    shoulder_xy: Tuple[float, float]
    normalized_motion: float = 0.0
    reversals: int = 0


@dataclass
class Observation:
    t: float
    x: float


@dataclass
class Track:
    tid: int
    bbox: BBox
    last_seen: float
    confidence: float
    keypoints: List[KPoint]
    history: Dict[str, deque] = field(default_factory=lambda: {"left": deque(), "right": deque()})
    raise_started: Dict[str, Optional[float]] = field(default_factory=lambda: {"left": None, "right": None})
    raise_count: Dict[str, int] = field(default_factory=lambda: {"left": 0, "right": 0})
    raised_emitted: bool = False
    wave_emitted: bool = False
    wave_side: Optional[str] = None
    no_raise_since: Optional[float] = None


def iou(a: BBox, b: BBox) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0., x2 - x1) * max(0., y2 - y1)
    area_a = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
    area_b = max(0., b[2] - b[0]) * max(0., b[3] - b[1])
    denom = area_a + area_b - intersection
    return intersection / denom if denom > 0 else 0.


def valid_raised_sides(keypoints: List[KPoint], min_conf=0.48, min_span=15.0):
    """Return per-hand normalized shoulder-relative x, with relevant pixel positions."""
    if len(keypoints) < 17:
        return {}
    ls, rs = keypoints[LEFT_SHOULDER], keypoints[RIGHT_SHOULDER]
    if any(not all(isfinite(v) for v in p) for p in (ls, rs)):
        return {}
    if ls[2] < min_conf or rs[2] < min_conf:
        return {}
    span = hypot(ls[0] - rs[0], ls[1] - rs[1])
    if span < min_span:
        return {}
    center_x = (ls[0] + rs[0]) * .5
    margin = max(7.0, 0.13 * span)
    selected = {}
    for side, s, wrist_idx in (("left", ls, LEFT_WRIST), ("right", rs, RIGHT_WRIST)):
        wrist = keypoints[wrist_idx]
        if not all(isfinite(v) for v in wrist) or wrist[2] < min_conf:
            continue
        if wrist[1] > s[1] - margin:
            continue
        rel_x = (wrist[0] - center_x) / span
        selected[side] = (rel_x, (wrist[0], wrist[1]), (s[0], s[1]), min(ls[2], rs[2], wrist[2]))
    return selected


def swing_stats(xs: List[float], reversal_threshold=0.25):
    """Count significant wrist direction reversals, ignoring small tracking jitter.

    A 3-sample median suppresses single-frame keypoint spikes. Reversal
    threshold is normalized by shoulder width, not pixel count.
    """
    if len(xs) < 5:
        return 0, 0.0
    smoothed = [median(xs[max(0, i-1):min(len(xs), i+2)])
                for i in range(len(xs))]
    total_span = max(smoothed) - min(smoothed)
    direction = 0
    anchor = smoothed[0]
    extremum = anchor
    reversals = 0
    for x in smoothed[1:]:
        if direction == 0:
            if x - anchor >= reversal_threshold:
                direction = 1
                extremum = x
            elif anchor - x >= reversal_threshold:
                direction = -1
                extremum = x
        elif direction == 1:
            if x > extremum:
                extremum = x
            elif extremum - x >= reversal_threshold:
                reversals += 1
                direction = -1
                extremum = x
        else:
            if x < extremum:
                extremum = x
            elif x - extremum >= reversal_threshold:
                reversals += 1
                direction = 1
                extremum = x
    return reversals, total_span


class WaveDetector:
    """Short-horizon gesture candidates with fail-closed multi-person association.

    Time must be increasing and represent capture time, not processing completion.
    The caller must reset the detector after prolonged camera stalls.
    """
    def __init__(self, min_box_conf=0.35, min_kp_conf=0.48,
                 min_iou=0.30, max_gap_s=0.50, max_sample_gap_s=0.32,
                 hold_s=0.55, hold_samples=5, window_s=1.8,
                 wave_min_samples=8, wave_min_duration_s=0.65,
                 wave_amplitude=0.62, reversal_threshold=0.25,
                 min_reversals=2, rearm_down_s=0.50):
        self.min_box_conf = min_box_conf
        self.min_kp_conf = min_kp_conf
        self.min_iou = min_iou
        self.max_gap_s = max_gap_s
        self.max_sample_gap_s = max_sample_gap_s
        self.hold_s = hold_s
        self.hold_samples = hold_samples
        self.window_s = window_s
        self.wave_min_samples = wave_min_samples
        self.wave_min_duration_s = wave_min_duration_s
        self.wave_amplitude = wave_amplitude
        self.reversal_threshold = reversal_threshold
        self.min_reversals = min_reversals
        self.rearm_down_s = rearm_down_s
        self.tracks: Dict[int, Track] = {}
        self.next_id = 1
        self.ambiguous_associations = 0
        self.last_timestamp: Optional[float] = None

    def reset(self):
        self.tracks.clear()
        self.last_timestamp = None

    def current_states(self, timestamp_s):
        """Only currently matched, unambiguous people. No guessed/recovered identities.

        Returns display-only diagnostics. Neither a customer identity nor navigation target.
        """
        result = []
        for tid, tr in self.tracks.items():
            if abs(tr.last_seen - timestamp_s) > 1e-5:
                continue
            raised = valid_raised_sides(tr.keypoints, min_conf=self.min_kp_conf)
            active_side = None
            # Do NOT report IDLE when the wrist is actually occluded or the
            # shoulder keypoints are missing: that is POSE_UNCERTAIN.
            k = tr.keypoints
            trustworthy = (len(k) >= 17 and
                           all(isfinite(v) for j in (5, 6, 9, 10) for v in k[j]) and
                           all(k[j][2] >= self.min_kp_conf for j in (5, 6, 9, 10)) and
                           hypot(k[5][0]-k[6][0], k[5][1]-k[6][1]) >= 15.0)
            state = 'IDLE' if trustworthy else 'POSE_UNCERTAIN'
            if raised:
                active_side = max(raised, key=lambda s: raised[s][3])
                state = 'RAISING'
                confirmed = any(tr.raise_count[side] >= self.hold_samples and
                                tr.raise_started[side] is not None and
                                timestamp_s - tr.raise_started[side] >= self.hold_s
                                for side in raised)
                if confirmed:
                    state = 'HAND_RAISED'
                if tr.wave_emitted and tr.wave_side in raised:
                    state = 'WAVE_CONFIRMED'
                    active_side = tr.wave_side
            result.append({
                'tracklet_id': tid, 'state': state, 'side': active_side,
                'bbox_xyxy': [round(float(v), 1) for v in tr.bbox],
                'confidence': round(float(tr.confidence), 3),
                'timestamp_s': round(float(timestamp_s), 6),
                'navigation_ready': False,
            })
        return sorted(result, key=lambda d: d['tracklet_id'])

    def update(self, detections: List[Detection], timestamp_s: float) -> List[Event]:
        if not isfinite(timestamp_s):
            raise ValueError("timestamp must be finite")
        if self.last_timestamp is not None and timestamp_s <= self.last_timestamp:
            raise ValueError("capture timestamps must be strictly increasing")
        self.last_timestamp = timestamp_s
        self.tracks = {tid: track for tid, track in self.tracks.items()
                       if timestamp_s - track.last_seen <= self.max_gap_s}
        detections = [d for d in detections if d.confidence >= self.min_box_conf
                      and d.bbox[2] > d.bbox[0] and d.bbox[3] > d.bbox[1]]
        # Reject overlapping detections and track-to-detection ambiguity, rather
        # than falsely identifying a different customer as the original caller.
        candidates = {}
        blocked = set()
        invalidate = set()
        for j, d in enumerate(detections):
            if any(iou(d.bbox, other.bbox) > 0.55 for k, other in enumerate(detections) if k != j):
                blocked.add(j)
                invalidate.update(tid for tid, tr in self.tracks.items()
                                  if iou(d.bbox, tr.bbox) >= self.min_iou)
                self.ambiguous_associations += 1
                continue
            matches = sorted(((iou(d.bbox, tr.bbox), tid) for tid, tr in self.tracks.items()), reverse=True)
            matches = [(score, tid) for score, tid in matches if score >= self.min_iou]
            if len(matches) > 1 and matches[1][0] >= matches[0][0] * 0.75:
                blocked.add(j)
                invalidate.update(tid for _, tid in matches)
                self.ambiguous_associations += 1
            elif matches:
                candidates[j] = matches[0][1]
        reverse = {}
        for j, tid in candidates.items():
            reverse.setdefault(tid, []).append(j)
        for tid, indices in reverse.items():
            if len(indices) > 1:
                blocked.update(indices)
                invalidate.add(tid)
                self.ambiguous_associations += 1
        # A detection that was initially assigned to a track that became invalid
        # due to another ambiguous detection must also be blocked, otherwise it
        # might attempt to access a track that we delete below.
        blocked.update(j for j, tid in candidates.items() if tid in invalidate)
        # A crossing invalidates *history*, not merely this frame. This prevents
        # an old gesture from being completed by the other person after overlap.
        for tid in invalidate:
            self.tracks.pop(tid, None)
        events = []
        for j, d in enumerate(detections):
            if j in blocked:
                continue
            tid = candidates.get(j)
            if tid is None:
                if any(iou(d.bbox, tr.bbox) >= self.min_iou for tr in self.tracks.values()):
                    continue
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = Track(tid, d.bbox, timestamp_s, d.confidence, d.keypoints)
            tr = self.tracks[tid]
            gap = timestamp_s - tr.last_seen
            if gap > self.max_sample_gap_s:
                for side in ("left", "right"):
                    tr.history[side].clear()
                    tr.raise_started[side] = None
                    tr.raise_count[side] = 0
                # A kept track ID is not evidence of uninterrupted motion.
            tr.bbox, tr.last_seen, tr.confidence, tr.keypoints = d.bbox, timestamp_s, d.confidence, d.keypoints
            sides = valid_raised_sides(d.keypoints, min_conf=self.min_kp_conf)
            if not sides:
                for side in ("left", "right"):
                    tr.history[side].clear()
                    tr.raise_started[side] = None
                    tr.raise_count[side] = 0
                if tr.no_raise_since is None:
                    tr.no_raise_since = timestamp_s
                elif timestamp_s - tr.no_raise_since >= self.rearm_down_s:
                    tr.raised_emitted = False
                    tr.wave_emitted = False
                    tr.wave_side = None
                continue
            tr.no_raise_since = None
            for side in ("left", "right"):
                if side not in sides:
                    tr.history[side].clear()
                    tr.raise_started[side] = None
                    tr.raise_count[side] = 0
                    continue
                x_rel, wrist, shoulder, kp_conf = sides[side]
                hist = tr.history[side]
                if not hist or tr.raise_started[side] is None:
                    tr.raise_started[side] = timestamp_s
                    tr.raise_count[side] = 0
                tr.raise_count[side] += 1
                hist.append(Observation(timestamp_s, x_rel))
                while hist and timestamp_s - hist[0].t > self.window_s:
                    hist.popleft()
                if (not tr.raised_emitted and
                        tr.raise_count[side] >= self.hold_samples and
                        timestamp_s - tr.raise_started[side] >= self.hold_s):
                    tr.raised_emitted = True
                    events.append(Event(tid, "RAISED_HAND_CANDIDATE", side, timestamp_s,
                                        d.bbox, kp_conf, wrist, shoulder))
                if not tr.wave_emitted and len(hist) >= self.wave_min_samples:
                    duration = hist[-1].t - hist[0].t
                    reversals, amp = swing_stats([sample.x for sample in hist], self.reversal_threshold)
                    if (duration >= self.wave_min_duration_s and
                            amp >= self.wave_amplitude and
                            reversals >= self.min_reversals):
                        tr.wave_emitted = True
                        tr.wave_side = side
                        events.append(Event(tid, "WAVING_CANDIDATE", side, timestamp_s,
                                            d.bbox, kp_conf, wrist, shoulder,
                                            round(amp, 3), reversals))
        return events
