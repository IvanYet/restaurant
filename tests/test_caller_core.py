"""Offline tests for caller_core.py (no ROS, no camera)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teammate_vision'))

from caller_core import (CallerQueue, GridView, PositionAverager, approach_candidates,  # noqa: E402
                         choose_approach, customer_present)


# ---------------------------------------------------------------- averager
def test_averager_needs_enough_points():
    a = PositionAverager(min_points=4)
    for _ in range(3):
        a.add((1.0, 2.0))
    assert a.result() is None
    a.add((1.0, 2.0))
    assert a.result() == (1.0, 2.0)


def test_averager_ignores_one_bad_depth_pixel():
    a = PositionAverager()
    for x in (2.00, 2.02, 1.98, 2.01, 0.40):       # 0.40 = depth hit a glass in front
        a.add((x, 0.0))
    r = a.result()
    assert abs(r[0] - 2.0) < 0.03


def test_averager_rejects_scattered_points():
    a = PositionAverager()
    for x in (0.5, 1.5, 2.5, 3.5, 4.5):
        a.add((x, 0.0))
    assert a.result() is None


def test_averager_skips_nan():
    a = PositionAverager(min_points=2)
    a.add((float('nan'), 0.0))
    a.add((1.0, 1.0))
    assert a.result() is None


# ---------------------------------------------------------------- queue
def test_first_seen_is_served_first():
    q = CallerQueue()
    a, _ = q.add((5.0, 0.0), seen_at=10.0)    # far, seen first
    b, _ = q.add((1.0, 0.0), seen_at=12.0)    # near, seen later
    assert q.next().call_id == a.call_id
    q.mark_served(a.call_id)
    assert q.next().call_id == b.call_id


def test_same_person_waving_again_is_not_a_new_call():
    q = CallerQueue()
    a, new1 = q.add((2.0, 1.0), 1.0)
    b, new2 = q.add((2.3, 1.2), 5.0)
    assert new1 and not new2 and a is b
    assert len(q.callers) == 1


def test_same_spot_after_served_is_a_new_call():
    q = CallerQueue()
    a, _ = q.add((2.0, 1.0), 1.0)
    q.mark_served(a.call_id)
    b, new = q.add((2.0, 1.0), 9.0)
    assert new and b is not a


def test_failed_caller_goes_to_back_then_given_up():
    q = CallerQueue()
    a, _ = q.add((1.0, 0.0), 1.0)
    b, _ = q.add((4.0, 0.0), 2.0)
    q.mark_failed(a.call_id)
    assert q.next().call_id == b.call_id
    q.mark_served(b.call_id)
    assert q.next().call_id == a.call_id      # retried once
    q.mark_failed(a.call_id)
    assert q.next() is None                   # given up after 2 tries


# ---------------------------------------------------------------- parking
def test_first_candidate_is_on_the_line_and_faces_the_person():
    c = approach_candidates((0.0, 0.0), (3.0, 0.0), stand_off=0.9)[0]
    assert abs(c.x - 2.1) < 1e-9 and abs(c.y) < 1e-9
    assert abs(c.yaw) < 1e-9                  # facing +x, toward the person


def test_candidates_alternate_left_right_and_keep_distance():
    cs = approach_candidates((0.0, 0.0), (3.0, 0.0), stand_off=0.9, step_deg=20, max_deg=60)
    assert len(cs) == 7
    for c in cs:
        assert abs(math.dist((c.x, c.y), (3.0, 0.0)) - 0.9) < 1e-9
        # every pose faces the person
        want = math.atan2(0.0 - c.y, 3.0 - c.x)
        assert abs(math.atan2(math.sin(c.yaw - want), math.cos(c.yaw - want))) < 1e-9
    assert cs[1].y * cs[2].y < 0              # one side, then the other side


def test_choose_approach_slides_around_a_blocked_spot():
    # Table straight between robot and person: block x in (1.8, 2.4) near y=0.
    def is_free(x, y):
        return not (1.8 < x < 2.4 and abs(y) < 0.25)
    g = choose_approach((0.0, 0.0), (3.0, 0.0), is_free)
    assert g is not None and abs(g.y) > 0.25
    assert abs(math.dist((g.x, g.y), (3.0, 0.0)) - 0.9) < 1e-9


def test_choose_approach_prefers_known_free_over_unknown():
    calls = []

    def is_free(x, y):
        calls.append((x, y))
        return None if len(calls) == 1 else True
    g = choose_approach((0.0, 0.0), (3.0, 0.0), is_free)
    assert (g.x, g.y) == calls[1]


def test_choose_approach_none_when_everything_blocked():
    assert choose_approach((0, 0), (3, 0), lambda x, y: False) is None


# ---------------------------------------------------------------- grid
def _grid(value_at):
    w = h = 100                                # 5 m x 5 m, 5 cm cells, origin (0,0)
    data = [value_at((cx + 0.5) * 0.05, (cy + 0.5) * 0.05) for cy in range(h) for cx in range(w)]
    return GridView(w, h, 0.05, 0.0, 0.0, data)


def _wall_with_inflation(x, y):
    """Lethal wall at x 2.0-2.2, Nav2-like inflation falling off over 0.5 m, unknown x >= 4."""
    if x >= 4.0:
        return -1
    d = 0.0 if 2.0 <= x <= 2.2 else min(abs(x - 2.0), abs(x - 2.2))
    if d == 0.0:
        return 100
    if d <= 0.25:
        return 99                              # inscribed: robot centre here = collision
    return max(0, int(98 - (d - 0.25) * 180))  # decaying inflation


def test_grid_free_blocked_unknown():
    g = _grid(_wall_with_inflation)
    assert g.is_free(1.0, 2.5) is True
    assert g.is_free(2.1, 2.5) is False        # in the wall
    assert g.is_free(1.85, 2.5) is False       # within the robot radius (inscribed)
    assert g.is_free(1.65, 2.5) is True        # inflated but safe: the OLD rule rejected this
    assert g.is_free(4.5, 2.5) is None         # unknown space
    assert g.is_free(-3.0, 0.0) is None        # outside the map = unknown


def test_grid_lethal_speck_next_to_centre_is_rejected():
    g = _grid(lambda x, y: 100 if (abs(x - 1.075) < 0.03 and abs(y - 1.025) < 0.03) else 0)
    assert g.is_free(1.025, 1.025) is False    # lethal cell 5 cm away, inside the 0.10 m margin
    assert g.is_free(1.025, 1.4) is True


def test_free_approaches_order_free_first_then_unknown():
    from caller_core import free_approaches
    # straight spot unknown, side spots free, everything left of y=-0.5 blocked
    def is_free(x, y):
        if abs(y) < 0.05:
            return None
        return False if y < -0.5 else True
    spots = free_approaches((0.0, 0.0), (3.0, 0.0), is_free)
    assert spots, 'some spots must be usable'
    assert abs(spots[-1].y) < 0.05             # the unknown straight spot comes last
    assert all(abs(s.y) >= 0.05 and s.y >= -0.5 for s in spots[:-1])


# ---------------------------------------------------------------- arrival
def test_customer_present():
    assert customer_present([(5, 5), (2.3, 1.1)], (2.0, 1.0))
    assert not customer_present([(5, 5)], (2.0, 1.0))
    assert not customer_present([], (2.0, 1.0))
