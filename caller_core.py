"""Pure-Python logic for "spot a waving customer and drive to them" (no ROS).

Plan agreed 28 Nov 2026:
  * The robot watches from the bar. The FIRST waver it sees is served first.
  * A caller is remembered by a fixed MAP position (from the D455 chest point),
    so the robot can drive/turn and still know where the customer is.
  * Parking: on the line robot -> person, STAND_OFF metres before the person,
    facing them. If that spot is not free in the costmap, slide around the
    person in small angle steps.

Everything here is testable offline (tests/test_caller_core.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import median
from typing import Callable, List, Optional, Tuple

XY = Tuple[float, float]


@dataclass
class Pose2D:
    x: float
    y: float
    yaw: float


# ---------------------------------------------------------------- position
class PositionAverager:
    """Collect map points for one caller for a short time, then give a median.

    One bad depth pixel (glass, chair back) must not move the goal, so we take
    the median of several readings and reject a spread-out set.
    """

    def __init__(self, min_points=4, max_spread_m=0.35):
        self.min_points = min_points
        self.max_spread_m = max_spread_m
        self.points: List[XY] = []

    def add(self, xy: XY):
        if all(math.isfinite(v) for v in xy):
            self.points.append((float(xy[0]), float(xy[1])))

    def result(self) -> Optional[XY]:
        """Median point, or None if too few / too spread out."""
        if len(self.points) < self.min_points:
            return None
        mx = median(p[0] for p in self.points)
        my = median(p[1] for p in self.points)
        near = [p for p in self.points if math.hypot(p[0] - mx, p[1] - my) <= self.max_spread_m]
        if len(near) < max(self.min_points, len(self.points) // 2 + 1):
            return None
        return (median(p[0] for p in near), median(p[1] for p in near))


# ---------------------------------------------------------------- callers
@dataclass
class Caller:
    call_id: str
    map_xy: XY
    seen_at: float               # when the robot first saw the wave (s)
    photo: str = ''
    served: bool = False
    attempts: int = 0            # failed trips to this caller
    extra: dict = field(default_factory=dict)


def _locked(fn):
    import functools

    @functools.wraps(fn)
    def wrap(self, *a, **kw):
        with self._lock:
            return fn(self, *a, **kw)
    return wrap


class CallerQueue:
    """Callers in the order the robot SAW them (first seen = first served).

    A new wave within SAME_PERSON_M of an unserved caller is the same customer
    waving again, not a new order.
    """

    SAME_PERSON_M = 0.8
    MAX_ATTEMPTS = 2

    def __init__(self):
        import threading
        self.callers: List[Caller] = []
        self._next = 1
        self._lock = threading.RLock()    # the vision thread adds, the main loop reads

    @_locked
    def add(self, map_xy: XY, seen_at: float, photo: str = '') -> Tuple[Caller, bool]:
        """Returns (caller, is_new)."""
        for c in self.callers:
            if not c.served and math.dist(c.map_xy, map_xy) <= self.SAME_PERSON_M:
                return c, False
        c = Caller('call_%04d' % self._next, (float(map_xy[0]), float(map_xy[1])),
                   float(seen_at), photo)
        self._next += 1
        self.callers.append(c)
        return c, True

    @_locked
    def pending(self) -> List[Caller]:
        return [c for c in self.callers if not c.served and c.attempts < self.MAX_ATTEMPTS]

    @_locked
    def next(self) -> Optional[Caller]:
        """First seen, not served, not given up on. Failed ones go to the back."""
        p = self.pending()
        if not p:
            return None
        return min(p, key=lambda c: (c.attempts, c.seen_at))

    @_locked
    def mark_served(self, call_id: str):
        for c in self.callers:
            if c.call_id == call_id:
                c.served = True

    @_locked
    def mark_failed(self, call_id: str):
        for c in self.callers:
            if c.call_id == call_id:
                c.attempts += 1


# ---------------------------------------------------------------- parking
def facing(frm: XY, to: XY) -> float:
    return math.atan2(to[1] - frm[1], to[0] - frm[0])


def approach_candidates(robot_xy: XY, person_xy: XY, stand_off=0.9,
                        step_deg=20.0, max_deg=100.0) -> List[Pose2D]:
    """Parking poses around the person, best first.

    First the spot straight on the robot->person line, then alternating left /
    right around the person (+20, -20, +40, -40 ...). Each pose faces the person.
    """
    base = facing(person_xy, robot_xy)     # direction from person back to robot
    out = []
    steps = int(max_deg // step_deg)
    for k in range(0, steps + 1):
        for sign in ((1,) if k == 0 else (1, -1)):
            a = base + sign * math.radians(k * step_deg)
            x = person_xy[0] + stand_off * math.cos(a)
            y = person_xy[1] + stand_off * math.sin(a)
            out.append(Pose2D(x, y, facing((x, y), person_xy)))
    return out


def free_approaches(robot_xy: XY, person_xy: XY, is_free: Callable[[float, float], Optional[bool]],
                    stand_off=0.9, step_deg=20.0, max_deg=100.0) -> List[Pose2D]:
    """All usable parking spots, best first: known-free ones in candidate order
    (straight on the robot->person line first), then unknown ones.
    is_free returns True / False / None (unknown).
    """
    free, unknown = [], []
    for c in approach_candidates(robot_xy, person_xy, stand_off, step_deg, max_deg):
        f = is_free(c.x, c.y)
        if f is True:
            free.append(c)
        elif f is None:
            unknown.append(c)
    return free + unknown


def choose_approach(robot_xy: XY, person_xy: XY, is_free: Callable[[float, float], Optional[bool]],
                    stand_off=0.9, step_deg=20.0, max_deg=100.0) -> Optional[Pose2D]:
    """Best usable parking spot, or None."""
    spots = free_approaches(robot_xy, person_xy, is_free, stand_off, step_deg, max_deg)
    return spots[0] if spots else None


class GridView:
    """Read-only view of a nav_msgs/OccupancyGrid-like costmap (values 0..100, -1 unknown).

    Same idea as Nav2 for a round robot: Nav2 already inflates obstacles by the robot
    radius, so the robot centre is collision-free when the CENTRE cell is below the
    'inscribed' cost (99). We use max_cost 90 for a little margin, plus no lethal (100)
    cell within `radius` (small extra margin for map noise).
    28 Nov: the first rule (any cell >= 50 within 0.30 m) rejected the spots in front
    of the customer and sent the robot to an odd spot beside them.
    """

    def __init__(self, width, height, resolution, origin_x, origin_y, data,
                 radius=0.10, max_cost=90):
        self.w, self.h, self.res = int(width), int(height), float(resolution)
        self.ox, self.oy = float(origin_x), float(origin_y)
        self.data = data
        self.radius = radius
        self.max_cost = max_cost

    @classmethod
    def from_msg(cls, msg, **kw):
        i = msg.info
        return cls(i.width, i.height, i.resolution, i.origin.position.x,
                   i.origin.position.y, msg.data, **kw)

    def cost(self, x, y):
        cx = int(math.floor((x - self.ox) / self.res))
        cy = int(math.floor((y - self.oy) / self.res))
        if not (0 <= cx < self.w and 0 <= cy < self.h):
            return None
        return int(self.data[cy * self.w + cx])

    def is_free(self, x, y) -> Optional[bool]:
        centre = self.cost(x, y)
        if centre is None or centre < 0:
            return None
        if centre >= self.max_cost:
            return False
        r = int(math.ceil(self.radius / self.res))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    c = self.cost(x + dx * self.res, y + dy * self.res)
                    if c is not None and c >= 100:
                        return False
        return True


# ---------------------------------------------------------------- arrival
def customer_present(person_points: List[XY], caller_xy: XY, radius=1.0) -> bool:
    """Arrival check: is any person seen now within `radius` of the saved spot?"""
    return any(math.dist(p, caller_xy) <= radius for p in person_points)
