"""Offline tests for table_core (synthetic scene in the map frame, no ROS)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from table_core import (TableMemory, TableParams, cell_centre, deproject, detect_tables,  # noqa: E402
                        flat_cells, to_cell, transform)

P = TableParams()
rng = np.random.default_rng(0)


def box_top(x0, x1, y0, y1, z, step=0.02, noise=0.004):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    zs = z + rng.normal(0, noise, xs.size)
    return np.column_stack((xs.ravel(), ys.ravel(), zs))


def wall(x, y0, y1, z0=0.0, z1=1.8, step=0.02):
    ys, zs = np.meshgrid(np.arange(y0, y1, step), np.arange(z0, z1, step))
    return np.column_stack((np.full(ys.size, x), ys.ravel(), zs.ravel()))


def person(cx, cy, r=0.18, h=1.7, step=0.02):
    a, zs = np.meshgrid(np.linspace(0, 2 * math.pi, 40), np.arange(0.0, h, step))
    return np.column_stack((cx + r * np.cos(a.ravel()), cy + r * np.sin(a.ravel()), zs.ravel()))


TABLE = (2.0, 2.8, -0.3, 0.3)            # 0.8 m x 0.6 m tabletop at 0.75 m
LEGS = np.array([[2.03, -0.27], [2.03, 0.27], [2.77, -0.27], [2.77, 0.27]])


def scene(with_legs=True, visible_part=1.0):
    x0, x1, y0, y1 = TABLE
    pts = [box_top(x0, x0 + (x1 - x0) * visible_part, y0, y1, 0.75),
           box_top(0.5, 4.0, -1.5, 1.5, 0.0, step=0.05),            # floor
           wall(4.5, -2, 2),                                          # wall behind
           person(1.2, 1.0),                                          # standing person
           box_top(1.0, 1.4, -1.2, -0.8, 0.45)]                       # chair seat (too low)
    return np.vstack(pts), (LEGS if with_legs else None)


def cells_of(xy):
    return {to_cell(x, y, P.cell) for x, y in xy}


def test_table_found_once_at_right_height():
    pts, legs = scene()
    tables = detect_tables(pts, legs, P)
    assert len(tables) == 1
    t = tables[0]
    assert abs(t.height - 0.75) < 0.02
    assert t.confirmed_by_lidar and len(t.legs) == 4


def test_wall_person_floor_chair_are_not_tables():
    pts, _ = scene()
    flat = flat_cells(pts, P)
    for (i, j), z in flat.items():
        x, y = cell_centre((i, j), P.cell)
        assert TABLE[0] - 0.05 <= x <= TABLE[1] + 0.05 and TABLE[2] - 0.05 <= y <= TABLE[3] + 0.05, \
            'flat cell outside the table at (%.2f, %.2f) z=%.2f' % (x, y, z)


def test_area_covers_whole_table_and_all_legs():
    pts, legs = scene()
    area = detect_tables(pts, legs, P)[0].area_cells
    assert cells_of(LEGS) <= area, 'every leg must be inside the no-go area'
    x0, x1, y0, y1 = TABLE
    for x in np.arange(x0 + 0.03, x1, 0.1):
        for y in np.arange(y0 + 0.03, y1, 0.1):
            assert to_cell(x, y, P.cell) in area


def test_half_visible_top_plus_far_legs_still_covers_whole_table():
    """Camera sees only the near half of the top; LiDAR sees the far legs -> fill them in."""
    pts, legs = scene(visible_part=0.5)
    t = detect_tables(pts, legs, P)[0]
    assert cells_of(LEGS) <= t.area_cells
    assert to_cell(2.7, 0.0, P.cell) in t.area_cells          # far half, never seen on camera


def test_without_lidar_the_visible_top_is_still_blocked():
    pts, _ = scene(with_legs=False)
    t = detect_tables(pts, None, P)
    assert len(t) == 1 and not t[0].confirmed_by_lidar
    assert to_cell(2.4, 0.0, P.cell) in t[0].area_cells


def test_far_lidar_points_are_not_legs():
    pts, _ = scene()
    t = detect_tables(pts, np.array([[4.5, 0.0], [1.2, 1.0]]), P)[0]   # wall + person legs
    assert not t.legs


def test_area_has_margin_but_not_huge():
    pts, legs = scene()
    area = detect_tables(pts, legs, P)[0].area_cells
    xs = [cell_centre(c, P.cell)[0] for c in area]
    ys = [cell_centre(c, P.cell)[1] for c in area]
    assert min(xs) < TABLE[0] and max(xs) > TABLE[1] - 0.03          # margin around
    assert min(xs) > TABLE[0] - 0.15 and max(ys) < TABLE[3] + 0.15     # but tight


def test_small_patch_is_ignored():
    tray = box_top(1.0, 1.15, 0.0, 0.15, 0.8)                         # 15 x 15 cm
    assert detect_tables(tray, None, P) == []


def test_memory_needs_two_sightings():
    pts, legs = scene()
    mem = TableMemory(P)
    tables = detect_tables(pts, legs, P)
    mem.update(tables)
    assert mem.no_go() == []
    mem.update(tables)
    assert len(mem.no_go()) == len(tables[0].area_cells)
    p = mem.no_go_points()
    assert p.shape[1] == 3 and np.allclose(p[:, 2], 0.30)


def test_deproject_and_transform_roundtrip():
    """Flat floor seen by a camera 0.95 m up, looking forward: points land at z ~ 0."""
    fx = fy = 380.0
    cx, cy = 320.0, 240.0
    h, w = 480, 640
    v, u = np.mgrid[0:h, 0:w].astype(float)
    ny = (v - cy) / fy
    depth = np.where(ny > 0.05, 0.95 / np.maximum(ny, 1e-6), np.nan)  # optical y down = floor
    pts = deproject(depth, fx, fy, cx, cy, stride=8, max_range=4.0)
    # optical (x right, y down, z fwd) -> map (x fwd, y left, z up), camera at 0.95 m
    T = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0.95], [0, 0, 0, 1]], float)
    m = transform(pts, T)
    assert len(m) > 100 and np.allclose(m[:, 2], 0.0, atol=1e-6)
    assert detect_tables(m, None, P) == []                             # the floor is no table


def test_far_table_with_noisy_depth_is_still_found():
    """3 m away the D455 depth noise is ~4-5 cm: the flatness limit grows with distance."""
    top = box_top(3.0, 3.8, -0.3, 0.3, 0.75, noise=0.012)
    t = detect_tables(top, None, P, camera_xy=(0.0, 0.0))
    assert len(t) == 1 and abs(t[0].height - 0.75) < 0.03


def test_noisy_wall_far_away_is_still_rejected():
    w = wall(3.5, -1.0, 1.0)
    w[:, 2] += rng.normal(0, 0.012, len(w))
    assert detect_tables(w, None, P, camera_xy=(0.0, 0.0)) == []


# ---------------------------------------------------------------- raised obstacles
from table_core import Observation, observe  # noqa: E402


def apron(x, y0, y1, z0=0.60, z1=0.75, step=0.02):
    """A table's front edge seen edge-on from far away: a vertical strip, no flat top."""
    ys, zs = np.meshgrid(np.arange(y0, y1, step), np.arange(z0, z1, step))
    return np.column_stack((np.full(ys.size, x), ys.ravel(), zs.ravel()))


def test_edge_on_table_is_blocked_by_raised_cells():
    pts = np.vstack([apron(2.0, -0.3, 0.3), box_top(0.5, 2.0, -1, 1, 0.0, step=0.05)])
    obs = observe(pts, None, P, camera_xy=(0.0, 0.0), robot_xy=(0.0, 0.0))
    assert obs.tables == []                                    # no flat top visible...
    for y in np.arange(-0.25, 0.3, 0.1):
        assert to_cell(2.0, y, P.cell) in obs.raised           # ...but the edge is no-go


def test_person_who_walks_away_is_cleared_but_table_stays():
    mem = TableMemory(P)
    standing = person(1.5, 0.8)
    table, legs = scene()
    for _ in range(3):
        mem.update(observe(np.vstack([standing, table]), legs, P, (0.0, 0.0), (0.0, 0.0)))
    pc = to_cell(1.5 + 0.18, 0.8, P.cell)
    assert pc in mem.no_go()
    tcell = to_cell(2.4, 0.0, P.cell)
    assert tcell in mem.no_go()
    # person left: the camera now sees floor where they stood, and the table again
    floor_there = box_top(1.2, 1.9, 0.5, 1.1, 0.0, step=0.01)
    for _ in range(12):
        mem.update(observe(np.vstack([floor_there, table]), legs, P, (0.0, 0.0), (0.0, 0.0)))
    assert pc not in mem.no_go(), 'cell should be cleared once floor is seen there'
    assert tcell in mem.no_go(), 'table must stay blocked'


def test_robot_own_body_and_far_noise_are_ignored():
    own = person(0.15, 0.0, r=0.1, h=1.2)                     # mast / arm next to the camera
    far_noise = box_top(3.5, 3.7, -0.1, 0.1, 0.4, step=0.01)   # beyond raised_max_range
    obs = observe(np.vstack([own, far_noise]), None, P, camera_xy=(0.0, 0.0), robot_xy=(0.0, 0.0))
    assert obs.raised == set()


def test_low_floor_noise_is_not_raised():
    noisy_floor = box_top(0.5, 2.5, -1, 1, 0.0, step=0.02, noise=0.05)
    obs = observe(noisy_floor, None, P, (0.0, 0.0), (0.0, 0.0))
    assert len(obs.raised) == 0
