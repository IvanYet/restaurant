"""Table no-go areas from the D455 tabletop + LiDAR table legs (pure numpy, no ROS).

Why (29 Nov): the robot hit table legs. The 2-D LiDAR at ~0.26 m only sees thin legs as
a few dots (often missed), and never sees the tabletop above it. So we:

  1. TABLETOP (D455 depth, idea from the teammate's v7A geometry: points 0.58-1.15 m
     above the floor, flat horizontal surface). Our robot already knows each depth
     point's height from TF, so no floor calibration is needed. We bin points into 5 cm
     map cells; a cell is "flat top" when its points are in the height band and their
     heights barely differ (walls and people are tall/vertical -> big spread -> rejected).
     Connected flat cells at one height with enough area = a tabletop patch.
  2. LEGS (LiDAR): LiDAR points under / just outside a tabletop patch are its legs.
  3. AREA: fill the convex hull of tabletop cells + leg points -> the whole floor area
     under the table, so legs we did NOT see are inside it too.
  4. MEMORY: a cell becomes a no-go cell after it was seen in `min_hits` updates
     (one noisy frame cannot block the room). Tables do not move: cells are kept.

Everything is in the map frame (x, y on the floor, z up from the floor).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

Cell = Tuple[int, int]


@dataclass
class TableParams:
    cell: float = 0.05            # m, grid resolution (same as the Nav2 costmap)
    z_min: float = 0.55           # tabletop height band above the floor (m)
    z_max: float = 1.15
    max_spread: float = 0.035     # max height difference inside one flat cell (m) near the camera
    spread_per_m: float = 0.015   # ...plus this much per metre of distance (D455 depth noise grows)
    min_cell_points: int = 3
    neighbour_dz: float = 0.04    # neighbouring flat cells must be at the same height
    min_area_m2: float = 0.06     # smaller patches are ignored (noise, a hand, a tray)
    leg_reach: float = 0.40       # LiDAR points this close to a top patch are its legs
                                  # (0.40: half-seen top, far legs ~0.37 m past its edge)
    margin_cells: int = 1         # grow each table area by this many cells
    min_hits: int = 2             # updates a cell must be seen in before it is no-go
    max_range: float = 4.0        # ignore depth further than this from the camera (m)
    # Raised obstacles (29 Nov live test: from 0.95 m the camera sees a 0.75 m table at
    # 1.5-3 m mostly edge-on - its front edge, sides and chairs, hardly the flat top).
    # Anything between these heights is something the robot body can hit.
    raise_min: float = 0.30       # above the LiDAR plane (~0.26 m) and floor noise
    raise_max: float = 1.30       # robot height incl. mast/camera
    raised_min_points: int = 3    # points per 5 cm cell (depth sampled every 4th pixel)
    raised_max_range: float = 3.0 # depth noise beyond this makes false raised points
    self_radius: float = 0.45     # ignore points this close to the robot centre (own body)
    floor_max_z: float = 0.08     # |z| below this = floor
    floor_clear_points: int = 3   # floor points that clear a raised cell (nothing above it)


@dataclass
class TablePatch:
    cells: Set[Cell]
    height: float
    legs: List[Tuple[float, float]] = field(default_factory=list)
    area_cells: Set[Cell] = field(default_factory=set)

    @property
    def confirmed_by_lidar(self) -> bool:
        return len(self.legs) > 0


def to_cell(x: float, y: float, cell: float) -> Cell:
    return (int(math.floor(x / cell)), int(math.floor(y / cell)))


def cell_centre(c: Cell, cell: float) -> Tuple[float, float]:
    return ((c[0] + 0.5) * cell, (c[1] + 0.5) * cell)


def deproject(depth_m: np.ndarray, fx, fy, cx, cy, stride=4, max_range=4.0) -> np.ndarray:
    """Depth image (metres, NaN = no data) -> Nx3 camera optical-frame points."""
    d = depth_m[::stride, ::stride]
    h, w = d.shape
    vs, us = np.mgrid[0:h, 0:w]
    us = us * stride
    vs = vs * stride
    ok = np.isfinite(d) & (d > 0.2) & (d < max_range)
    z = d[ok]
    x = (us[ok] - cx) / fx * z
    y = (vs[ok] - cy) / fy * z
    return np.column_stack((x, y, z))


def transform(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3)
    return points @ T[:3, :3].T + T[:3, 3]


def flat_cells(points_map: np.ndarray, p: TableParams,
               camera_xy: Optional[Tuple[float, float]] = None) -> Dict[Cell, float]:
    """Cells whose points IN THE TABLE HEIGHT BAND form a flat horizontal surface.

    Only band points count (floor seen beside / under a table edge is ignored). A wall or
    a standing person puts points at many heights inside the band -> big spread ->
    rejected; a tabletop puts them all at one height.
    """
    if len(points_map) == 0:
        return {}
    band = (points_map[:, 2] >= p.z_min) & (points_map[:, 2] <= p.z_max)
    points_map = points_map[band]
    if len(points_map) == 0:
        return {}
    cx = np.floor(points_map[:, 0] / p.cell).astype(np.int64)
    cy = np.floor(points_map[:, 1] / p.cell).astype(np.int64)
    z = points_map[:, 2]
    key = cx * 1_000_003 + cy
    order = np.argsort(key, kind='stable')
    key, cx, cy, z = key[order], cx[order], cy[order], z[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]
    out = {}
    for s, e in zip(starts, ends):
        if e - s < p.min_cell_points:
            continue
        zz = z[s:e]
        lo, hi = float(zz.min()), float(zz.max())
        limit = p.max_spread
        if camera_xy is not None:
            x, y = (cx[s] + 0.5) * p.cell, (cy[s] + 0.5) * p.cell
            limit += p.spread_per_m * math.hypot(x - camera_xy[0], y - camera_xy[1])
        if hi - lo > limit or lo < p.z_min or hi > p.z_max:
            continue
        out[(int(cx[s]), int(cy[s]))] = float(np.median(zz))
    return out


def patches(flat: Dict[Cell, float], p: TableParams) -> List[TablePatch]:
    """8-connected groups of flat cells at the same height, big enough to be a table."""
    seen: Set[Cell] = set()
    min_cells = max(1, int(math.ceil(p.min_area_m2 / (p.cell * p.cell))))
    out = []
    for start in flat:
        if start in seen:
            continue
        group, q = {start}, deque([start])
        seen.add(start)
        while q:
            c = q.popleft()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (c[0] + dx, c[1] + dy)
                    if n in flat and n not in seen and abs(flat[n] - flat[c]) <= p.neighbour_dz:
                        seen.add(n)
                        group.add(n)
                        q.append(n)
        if len(group) >= min_cells:
            out.append(TablePatch(group, float(np.median([flat[c] for c in group]))))
    return out


def _hull(points: np.ndarray) -> np.ndarray:
    """Convex hull (monotone chain) of Nx2 points, counter-clockwise."""
    pts = sorted(set(map(tuple, points.tolist())))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def _inside_hull(px, py, hull) -> bool:
    n = len(hull)
    if n < 3:
        return False
    for i in range(n):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % n]
        if (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1) < -1e-9:
            return False
    return True


def fill_area(patch: TablePatch, p: TableParams) -> Set[Cell]:
    """All cells under the table: hull of top cells (+ their corners) and leg points,
    grown by margin_cells."""
    corners = []
    for c in patch.cells:
        for dx in (0, 1):
            for dy in (0, 1):
                corners.append(((c[0] + dx) * p.cell, (c[1] + dy) * p.cell))
    corners.extend(patch.legs)
    hull = _hull(np.array(corners, dtype=float))
    xs, ys = hull[:, 0], hull[:, 1]
    c0 = to_cell(xs.min(), ys.min(), p.cell)
    c1 = to_cell(xs.max(), ys.max(), p.cell)
    area = set(patch.cells)
    for i in range(c0[0], c1[0] + 1):
        for j in range(c0[1], c1[1] + 1):
            x, y = cell_centre((i, j), p.cell)
            if _inside_hull(x, y, hull):
                area.add((i, j))
    m = p.margin_cells
    if m > 0:
        grown = set()
        for (i, j) in area:
            for dx in range(-m, m + 1):
                for dy in range(-m, m + 1):
                    grown.add((i + dx, j + dy))
        area = grown
    return area


def attach_legs(patch: TablePatch, lidar_xy: np.ndarray, p: TableParams):
    """LiDAR points under the top or within leg_reach of its edge belong to the table."""
    if lidar_xy is None or len(lidar_xy) == 0:
        return
    reach = int(math.ceil(p.leg_reach / p.cell))
    near = set()
    for (i, j) in patch.cells:
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                near.add((i + dx, j + dy))
    for x, y in lidar_xy:
        if to_cell(x, y, p.cell) in near:
            patch.legs.append((float(x), float(y)))


def detect_tables(points_map: np.ndarray, lidar_xy: Optional[np.ndarray],
                  p: TableParams, camera_xy: Optional[Tuple[float, float]] = None) -> List[TablePatch]:
    out = []
    for patch in patches(flat_cells(points_map, p, camera_xy), p):
        attach_legs(patch, lidar_xy, p)
        patch.area_cells = fill_area(patch, p)
        out.append(patch)
    return out


def grow(cells: Iterable[Cell], m: int) -> Set[Cell]:
    out = set()
    for (i, j) in cells:
        for dx in range(-m, m + 1):
            for dy in range(-m, m + 1):
                out.add((i + dx, j + dy))
    return out


def _count_cells(points_xy: np.ndarray, cell: float) -> Dict[Cell, int]:
    if len(points_xy) == 0:
        return {}
    c = np.floor(points_xy / cell).astype(np.int64)
    u, n = np.unique(c, axis=0, return_counts=True)
    return {(int(a), int(b)): int(k) for (a, b), k in zip(u, n)}


@dataclass
class Observation:
    tables: List[TablePatch]
    raised: Set[Cell]             # raised-obstacle cells (already grown by margin)
    floor_free: Set[Cell]         # floor seen and nothing above: clears raised cells


def observe(points_map: np.ndarray, lidar_xy: Optional[np.ndarray], p: TableParams,
            camera_xy: Optional[Tuple[float, float]] = None,
            robot_xy: Optional[Tuple[float, float]] = None) -> Observation:
    """One depth frame -> flat tabletop areas + raised-obstacle cells + free floor cells."""
    tables = detect_tables(points_map, lidar_xy, p, camera_xy)
    pts = points_map
    if len(pts) and camera_xy is not None:
        pts = pts[np.hypot(pts[:, 0] - camera_xy[0], pts[:, 1] - camera_xy[1]) <= p.raised_max_range]
    if len(pts) and robot_xy is not None:
        pts = pts[np.hypot(pts[:, 0] - robot_xy[0], pts[:, 1] - robot_xy[1]) > p.self_radius]
    z = pts[:, 2] if len(pts) else np.zeros(0)
    up = _count_cells(pts[(z >= p.raise_min) & (z <= p.raise_max)][:, :2], p.cell) if len(pts) else {}
    raised_raw = {c for c, n in up.items() if n >= p.raised_min_points}
    fl = _count_cells(pts[np.abs(z) <= p.floor_max_z][:, :2], p.cell) if len(pts) else {}
    anything_up = set(up)                     # even 1 raised point: do not clear that cell
    table_cells = set().union(*[t.area_cells for t in tables]) if tables else set()
    floor_free = {c for c, n in fl.items() if n >= p.floor_clear_points} - anything_up - table_cells
    return Observation(tables, grow(raised_raw, p.margin_cells), floor_free)


class TableMemory:
    """Remembers no-go cells for the run.

    * Table areas (flat top + legs): +1 per sighting, never cleared (tables do not move).
    * Raised obstacles: +1 per sighting, -2 when the camera sees floor there with nothing
      above it (a person who walked away). Floor under a tabletop is hidden from the
      camera above it, so tables are not cleared this way.
    A cell is no-go once its count reaches min_hits."""

    def __init__(self, p: TableParams):
        self.p = p
        self.hits: Dict[Cell, int] = {}       # table areas (sticky)
        self.raised: Dict[Cell, int] = {}     # raised obstacles (can be cleared)

    def update(self, obs):
        tables = obs.tables if isinstance(obs, Observation) else list(obs)
        for t in tables:
            for c in t.area_cells:
                self.hits[c] = min(self.hits.get(c, 0) + 1, 1000)
        if isinstance(obs, Observation):
            for c in obs.raised:
                self.raised[c] = min(self.raised.get(c, 0) + 1, 20)
            for c in obs.floor_free:
                if c in self.raised:
                    n = self.raised[c] - 2
                    if n <= 0:
                        del self.raised[c]
                    else:
                        self.raised[c] = n

    def no_go(self) -> List[Cell]:
        cells = {c for c, n in self.hits.items() if n >= self.p.min_hits}
        cells |= {c for c, n in self.raised.items() if n >= self.p.min_hits}
        return list(cells)

    def counts(self):
        return (sum(1 for n in self.hits.values() if n >= self.p.min_hits),
                sum(1 for n in self.raised.values() if n >= self.p.min_hits))

    def no_go_points(self, z=0.30) -> np.ndarray:
        """Cell centres as 3-D points (map frame), for the costmap point cloud."""
        cells = self.no_go()
        if not cells:
            return np.zeros((0, 3))
        a = np.array(cells, dtype=float)
        return np.column_stack(((a[:, 0] + 0.5) * self.p.cell, (a[:, 1] + 0.5) * self.p.cell,
                                np.full(len(a), z)))

    def clear(self):
        self.hits.clear()
        self.raised.clear()
