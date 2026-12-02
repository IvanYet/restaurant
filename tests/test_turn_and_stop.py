"""Offline tests of the slow turn and the safe stop (fake robot, no ROS running)."""
import math
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import caller_watch as cw                                  # noqa: E402


class Twist:
    def __init__(self):
        self.angular = types.SimpleNamespace(z=0.0)
        self.linear = types.SimpleNamespace(x=0.0)


class FakeRobot:
    """Integrates the commanded turn rate into a yaw, like a real base would."""

    def __init__(self, obstacle=float('inf'), obstacle_until=0.0):
        self.Twist = Twist
        self.yaw = 0.3
        self.w = 0.0
        self.t = time.monotonic()
        self.cmds = []
        self.obstacle, self.obstacle_until = obstacle, obstacle_until
        self.cmd = types.SimpleNamespace(publish=self._publish)
        self.idle = lambda: time.sleep(0.05)
        self.odom_alive = True

    def check_wheels(self):
        if not self.odom_alive:
            raise cw.WheelsDown('test: odometry stopped')

    def _publish(self, tw):
        self._advance()
        self.w = tw.angular.z
        self.cmds.append(tw.angular.z)

    def _advance(self):
        now = time.monotonic()
        self.yaw += self.w * (now - self.t)
        self.t = now

    def _odom_yaw(self):
        self._advance()
        return math.atan2(math.sin(self.yaw), math.cos(self.yaw))

    def nearest_obstacle(self):
        return self.obstacle if time.monotonic() < self.obstacle_until else float('inf')

    def stop_base(self):
        self._publish(Twist())


def test_turn_reaches_angle_gently_and_stops():
    r = FakeRobot()
    start = r.yaw
    assert cw.RosIO.turn(r, math.radians(30), max_w=0.30) is True
    assert abs((r.yaw - start) - math.radians(30)) < math.radians(4)
    assert max(abs(c) for c in r.cmds) <= 0.30 + 1e-9      # never faster than 0.3 rad/s
    assert abs(r.cmds[0]) < 0.30                           # starts gently (ramp)
    assert r.cmds[-1] == 0.0                               # ends with a stop


def test_turn_negative_direction():
    r = FakeRobot()
    start = r.yaw
    assert cw.RosIO.turn(r, math.radians(-20), max_w=0.30) is True
    assert (r.yaw - start) < 0


def test_turn_pauses_while_someone_is_close_then_continues():
    r = FakeRobot(obstacle=0.2, obstacle_until=time.monotonic() + 1.0)
    t0 = time.monotonic()
    assert cw.RosIO.turn(r, math.radians(15), max_w=0.30) is True
    assert time.monotonic() - t0 >= 1.0                    # waited for the person to step back


def test_turn_gives_up_if_blocked_too_long():
    r = FakeRobot(obstacle=0.2, obstacle_until=time.monotonic() + 60)
    start = r.yaw
    assert cw.RosIO.turn(r, math.radians(15), max_w=0.30) is False
    assert abs(r.yaw - start) < 1e-6                       # never moved
    assert r.cmds[-1] == 0.0


class FakeGoal:
    def __init__(self, delay):
        self.delay = delay
        self.cancel_sent = False

    def cancel_goal_async(self):
        self.cancel_sent = True
        fut = types.SimpleNamespace(t=time.monotonic() + self.delay)
        fut.done = lambda: time.monotonic() >= fut.t
        return fut


def test_cancel_waits_for_nav2_confirmation_then_stops_base():
    r = FakeRobot()
    g = FakeGoal(delay=0.3)
    r._goal = g
    t0 = time.monotonic()
    cw.RosIO.cancel(r)
    assert g.cancel_sent
    assert time.monotonic() - t0 >= 0.3                    # waited for the confirmation
    assert r._goal is None
    assert r.cmds and r.cmds[-1] == 0.0                    # zero command sent


def test_turn_stops_and_raises_when_odometry_dies():
    import pytest
    r = FakeRobot()
    r.odom_alive = False
    with pytest.raises(cw.WheelsDown):
        cw.RosIO.turn(r, math.radians(30), max_w=0.30)
    assert not any(abs(c) > 0 for c in r.cmds)             # never sent a turn command


def test_turn_raises_midway_and_still_sends_stop():
    import pytest, threading
    r = FakeRobot()
    threading.Timer(0.5, lambda: setattr(r, 'odom_alive', False)).start()
    with pytest.raises(cw.WheelsDown):
        cw.RosIO.turn(r, math.radians(60), max_w=0.30)
    assert r.cmds[-1] == 0.0                               # finally: zero command sent
