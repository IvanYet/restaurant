#!/usr/bin/env python3
"""Bounded, metadata-checked RGB/aligned-depth timestamp pairing at callback time.

Pure Python; supports synthetic testing without ROS.  Never interpolates images,
substitutes unmatched RGB, or calls a vision/robot command API.
"""
from __future__ import annotations
from collections import Counter, deque
from dataclasses import dataclass
import math
import time
from typing import Any


@dataclass(frozen=True)
class SensorFrame:
    stamp_s: float
    frame_id: str
    width: int
    height: int
    msg: Any
    arrival_s: float

    def valid(self):
        return (math.isfinite(self.stamp_s) and self.stamp_s > 0 and
                isinstance(self.frame_id, str) and bool(self.frame_id) and
                isinstance(self.width, int) and isinstance(self.height, int) and
                self.width > 0 and self.height > 0 and
                math.isfinite(self.arrival_s))


@dataclass(frozen=True)
class FramePair:
    depth: SensorFrame
    rgb: SensorFrame
    gap_ms: float
    paired_at_s: float


class CallbackTimePairer:
    """Matching performed at arrival, not at the slow detector's sampling time.

    The timestamp gap must be within max_gap_ms and metadata must match.  Each
    image may participate in at most one pair.  Pending queues and ready pairs
    are strictly bounded, and pending images time out conservatively.  When the
    detector is slow, take_latest returns only the newest *already paired* frame.
    """
    def __init__(self, *, max_gap_ms=15.0, timeout_ms=350.0,
                 buffer_frames=48, ready_frames=12, clock=time.monotonic):
        if not (1 <= max_gap_ms <= 100 and 50 <= timeout_ms <= 3000 and
                4 <= buffer_frames <= 256 and 1 <= ready_frames <= 64):
            raise ValueError('INVALID_PAIRING_CONFIGURATION')
        self.max_gap_s=max_gap_ms/1000.
        self.timeout_s=timeout_ms/1000.
        self.buffer_frames=buffer_frames
        self.ready_frames=ready_frames
        self.clock=clock
        self.depth=[]
        self.rgb=[]
        self.ready=deque()
        self.stats=Counter()
        self.last_gap_ms=None
        self.last_nearest_rejected_gap_ms=None

    @staticmethod
    def compatible(x,y):
        return (x.frame_id==y.frame_id and x.width==y.width and x.height==y.height)

    def add_depth(self,frame):return self._add(frame,'depth')
    def add_rgb(self,frame):return self._add(frame,'rgb')

    def _add(self, frame, kind):
        if not isinstance(frame,SensorFrame) or not frame.valid():
            self.stats[f'{kind}_invalid']+=1
            return None
        now=frame.arrival_s
        self.expire(now)
        self.stats[f'{kind}_received']+=1
        own=self.depth if kind=='depth' else self.rgb
        other=self.rgb if kind=='depth' else self.depth
        eligible=[(abs(x.stamp_s-frame.stamp_s),i) for i,x in enumerate(other)
                  if self.compatible(frame,x)]
        if eligible:
            gap,idx=min(eligible)
            if gap <= self.max_gap_s+1e-9:
                partner=other.pop(idx)
                depth,rgb=(frame,partner) if kind=='depth' else (partner,frame)
                pair=FramePair(depth,rgb,abs(depth.stamp_s-rgb.stamp_s)*1000.,now)
                if len(self.ready)>=self.ready_frames:
                    self.ready.popleft();self.stats['ready_overflow']+=1
                self.ready.append(pair)
                self.last_gap_ms=pair.gap_ms
                self.stats['paired']+=1
                return pair
            self.stats[f'{kind}_no_timestamp_match_yet']+=1
            self.last_nearest_rejected_gap_ms=round(gap*1000.,3)
            if gap<=.030:self.stats['nearest_timestamp_gap_15_to_30ms']+=1
            elif gap<=.060:self.stats['nearest_timestamp_gap_30_to_60ms']+=1
            else:self.stats['nearest_timestamp_gap_over_60ms']+=1
        elif other:
            # There is another message, but only with incompatible metadata.
            # Do not silently treat it as a synchronized observation.
            self.stats[f'{kind}_no_compatible_metadata_yet']+=1
        own.append(frame)
        if len(own)>self.buffer_frames:
            own.pop(0)
            self.stats[f'{kind}_buffer_overflow']+=1
        return None

    def expire(self,now=None):
        now=self.clock() if now is None else now
        for kind,pending in [('depth',self.depth),('rgb',self.rgb)]:
            kept=[x for x in pending if now-x.arrival_s<=self.timeout_s]
            self.stats[f'{kind}_unmatched_timeout']+=len(pending)-len(kept)
            pending[:]=kept

    def take_latest(self,*,now=None,max_age_ms=500.0):
        if not 1<=max_age_ms<=3000:raise ValueError('INVALID_READY_AGE')
        now=self.clock() if now is None else now
        self.expire(now)
        valid=[p for p in self.ready if 0<=now-p.paired_at_s<=max_age_ms/1000.]
        self.stats['ready_age_rejected']+=len(self.ready)-len(valid)
        self.ready.clear()
        if not valid:
            self.stats['no_ready_pair_ticks']+=1
            return None
        best=valid[-1]
        self.stats['ready_not_selected']+=len(valid)-1
        self.stats['pairs_selected_for_processing']+=1
        return best

    def snapshot(self):
        return dict(stats=dict(self.stats), pending_depth=len(self.depth),
                    pending_rgb=len(self.rgb),ready=len(self.ready),
                    max_gap_ms=self.max_gap_s*1000.,timeout_ms=self.timeout_s*1000.,
                    last_gap_ms=self.last_gap_ms,
                    last_nearest_rejected_gap_ms=self.last_nearest_rejected_gap_ms)
