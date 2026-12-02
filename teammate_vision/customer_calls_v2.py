"""Minimal, auditable, per-session call evidence store.

Not person re-identification. An active record is a visual candidate awaiting an
external confirmation/acknowledgment and is NEVER a navigation goal.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from threading import Lock
from typing import Dict, Optional
from math import hypot


@dataclass
class PendingCall:
    call_id: str
    tracklet_at_detection: int
    created_at_s: float
    frame_id: str
    bbox_xyxy: tuple
    event_type: str
    snapshot_path: str
    acknowledged: bool = False
    acknowledged_at_s: Optional[float] = None
    navigation_ready: bool = False
    identity_verified: bool = False


class CallRegister:
    def __init__(self):
        self.records: Dict[str, PendingCall] = {}
        self.next_id = 1
        self._lock = Lock()
        self.review_records = []
        self.next_review_id = 1

    def add_candidate(self, event, frame_id: str, snapshot_path: str):
        """Only a wave emits a pending call. Same current tracklet cannot spam.

        A NEW tracklet is intentionally not silently merged with an old one;
        without persistent geometry/re-ID that would be an identity assumption.
        """
        if event.event_type != 'WAVING_CANDIDATE':
            return None
        with self._lock:
            for record in self.records.values():
                if not record.acknowledged and record.tracklet_at_detection == event.tracklet_id:
                    return None
            call_id = f'call_{self.next_id:04d}'
            self.next_id += 1
            record = PendingCall(call_id=call_id,
                                 tracklet_at_detection=int(event.tracklet_id),
                                 created_at_s=float(event.timestamp_s),
                                 frame_id=str(frame_id),
                                 bbox_xyxy=tuple(float(x) for x in event.bbox_xyxy),
                                 event_type=event.event_type,
                                 snapshot_path=str(snapshot_path))
            self.records[call_id] = record
            return record

    def triage_candidate(self, event, frame_id: str, snapshot_path: str, stationary_camera: bool = False):
        """Keep all waves as evidence, but quarantine suspected 2D duplicates.

        This is NOT person matching. Spatial similarity is only meaningful while
        the camera viewpoint remains fixed. False quarantines are possible when
        multiple customers overlap; retain them for human examination.
        Returns (new_call_or_none, review_or_none).
        """
        if event.event_type != 'WAVING_CANDIDATE':
            return None, None
        if not stationary_camera:
            return self.add_candidate(event, frame_id, snapshot_path), None
        with self._lock:
            for rec in self.records.values():
                if rec.acknowledged:
                    continue
                if rec.tracklet_at_detection == event.tracklet_id:
                    return None, None
                if rec.frame_id != str(frame_id):
                    continue
                a = tuple(float(x) for x in rec.bbox_xyxy)
                b = tuple(float(x) for x in event.bbox_xyxy)
                if _spatially_similar(a, b):
                    review = {
                        'review_id': f'review_{self.next_review_id:04d}',
                        'reason': 'possible_same_image_region_after_tracklet_change',
                        'prior_call_id': rec.call_id,
                        'prior_tracklet': rec.tracklet_at_detection,
                        'new_tracklet': int(event.tracklet_id),
                        'event_time_s': float(event.timestamp_s),
                        'frame_id': str(frame_id),
                        'bbox_xyxy': list(b),
                        'snapshot_path': str(snapshot_path),
                        'identity_verified': False,
                        'navigation_ready': False,
                        'note': 'Review required; not a verified duplicate and not a new confirmed customer.'
                    }
                    self.next_review_id += 1
                    self.review_records.append(review)
                    return None, review
            call_id = f'call_{self.next_id:04d}'
            self.next_id += 1
            record = PendingCall(call_id=call_id,
                                 tracklet_at_detection=int(event.tracklet_id),
                                 created_at_s=float(event.timestamp_s),
                                 frame_id=str(frame_id),
                                 bbox_xyxy=tuple(float(x) for x in event.bbox_xyxy),
                                 event_type=event.event_type,
                                 snapshot_path=str(snapshot_path))
            self.records[call_id] = record
            return record, None

    def reviews(self):
        with self._lock:
            return list(self.review_records)

    def acknowledge(self, call_id, at_s=None):
        with self._lock:
            record = self.records.get(str(call_id))
            if record is None or record.acknowledged:
                return False
            record.acknowledged = True
            record.acknowledged_at_s = at_s
            return True

    def active(self):
        with self._lock:
            return [asdict(rec) for rec in self.records.values() if not rec.acknowledged]

    def all(self):
        with self._lock:
            return [asdict(rec) for rec in self.records.values()]


def _spatially_similar(a, b):
    """Conservative static-camera proximity gate; NOT a customer identity match."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    aw, ah = ax2-ax1, ay2-ay1
    bw, bh = bx2-bx1, by2-by1
    if min(aw, ah, bw, bh) <= 0:
        return False
    inter = max(0.0, min(ax2,bx2)-max(ax1,bx1))*max(0.0,min(ay2,by2)-max(ay1,by1))
    iou = inter / (aw*ah + bw*bh - inter)
    if iou >= 0.45:
        return True
    # Extremely close centers and similarly-sized boxes despite a changed crop.
    aratio = aw / bw
    hratio = ah / bh
    if not (0.65 <= aratio <= 1.55 and 0.65 <= hratio <= 1.55):
        return False
    acx, acy = (ax1+ax2)/2, (ay1+ay2)/2
    bcx, bcy = (bx1+bx2)/2, (by1+by2)/2
    return (abs(acx-bcx) <= 0.18*min(aw,bw) and
            abs(acy-bcy) <= 0.18*min(ah,bh))
