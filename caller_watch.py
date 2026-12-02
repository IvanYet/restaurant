#!/usr/bin/env python3
"""Restaurant part B+C: spot a waving customer, find them on the map, drive to them.

Two modes
  watch only (default)  the robot does NOT move. Detects waves, finds each caller's
                        map position, saves a photo card, prints/publishes it.
  --go                  also moves the base: looks around from the bar in 60 deg
                        steps, drives (Nav2) to the FIRST caller it saw, checks the
                        customer is there, then returns to the bar and watches again.

Needs the Help Me Carry robot stack (online SLAM + Nav2 + D455, domain 42):
  source ".../task2_with_nav/ros_env.sh"
  python3 caller_watch.py --view            # step 1: robot still
  python3 caller_watch.py --view --go       # step 2+: robot moves (stay at the E-stop)

Wave detection and the chest depth point are the teammate's unchanged code
(teammate_vision/). Parking, queue and arrival logic: caller_core.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'teammate_vision'))
sys.path.insert(0, str(HERE))

from wave_logic_v2 import Detection, WaveDetector                       # noqa: E402
from depth_localizer_v3 import AlignedDepthCache, decode_depth_m, stamp_s, torso_xyz  # noqa: E402
from caller_core import (CallerQueue, GridView, Pose2D, PositionAverager, free_approaches,  # noqa: E402
                         customer_present)

HELP_ME_CARRY = Path('/home/hao/Desktop/help me carry/task2_with_nav/task2_with_nav')

LINES = dict(
    ready='Hello, I am ready to serve. Please wave if you need me.',
    seen='I see you waving. I am coming.',
    arrived='Hello! I am here to take your order.',
    wave_again='Could you please wave again, so I can find you?',
    later='Sorry, I cannot reach you right now. I will come back to you.',
    fault='I have a problem with my wheels. I have stopped.',
)


class WheelsDown(RuntimeError):
    """Odometry stopped: the robot cannot move or know where it is. Stop everything."""


def say(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


class Voice:
    """Piper voice from the Help Me Carry copy (read only). Silent if unavailable."""

    def __init__(self, enabled=True):
        import queue
        self.q = queue.Queue()
        self.mouth = None
        if enabled:
            try:
                sys.path.insert(0, str(HELP_ME_CARRY))
                from robo_cup_robot.speech.mouth import Mouth
                self.mouth = Mouth()
            except Exception as exc:
                say('voice not available (%r): text only' % exc)
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text):
        say('SAY: ' + text)
        if self.mouth is not None:
            self.q.put(text)

    def _run(self):
        while True:
            text = self.q.get()
            try:
                self.mouth.speak(text)
            except Exception as exc:
                say('voice error: %r' % exc)


def to_bgr(msg):
    ch = 3 if msg.encoding in ('rgb8', 'bgr8') else 4
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)   # step = bytes per row
    img = rows[:, :msg.width * ch].reshape(msg.height, msg.width, ch)[:, :, :3]
    if msg.encoding.startswith('rgb'):
        img = img[:, :, ::-1]
    return np.ascontiguousarray(img)


def parse_detections(result):
    if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
        return []
    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    kpts = result.keypoints.data.cpu().numpy()
    return [Detection(tuple(map(float, b)), [tuple(map(float, p)) for p in k], float(c))
            for b, k, c in zip(boxes, kpts, confs)]


# ======================================================================= ROS side
class RosIO:
    def __init__(self, args):
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.duration import Duration
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        from nav_msgs.msg import OccupancyGrid
        from std_msgs.msg import String
        from nav2_msgs.action import NavigateToPose, Spin
        from tf2_ros import Buffer, TransformListener

        # NO ROS signal handler: by default rclpy shuts ROS down on Ctrl+C BEFORE our
        # cleanup runs, so the stop command could not be sent (28 Nov 23:57).
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.idle = lambda: time.sleep(0.05)    # replaced by CallerWatch to keep the window alive
        self.rclpy, self.Duration = rclpy, Duration
        self.node = Node('restaurant_caller_watch')
        self.tf = Buffer(cache_time=Duration(seconds=10))
        self.tf_listener = TransformListener(self.tf, self.node)
        self.depth_cache = AlignedDepthCache()
        self.color = None
        self.grid = None
        self._lock = threading.Lock()
        n = self.node
        n.create_subscription(Image, args.image_topic, self._on_color, 2)
        n.create_subscription(Image, args.depth_topic,
                              lambda m: self.depth_cache.add_depth(m), 5)
        n.create_subscription(CameraInfo, args.info_topic,
                              lambda m: self.depth_cache.set_info(m), 2)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        n.create_subscription(OccupancyGrid, args.costmap_topic,
                              lambda m: setattr(self, 'grid', m), latched)
        self.pub = n.create_publisher(String, '/restaurant/callers', latched)
        self.String = String
        self.NavigateToPose, self.Spin = NavigateToPose, Spin
        self.nav = ActionClient(n, NavigateToPose, '/navigate_to_pose')
        self.spin_client = ActionClient(n, Spin, '/spin')
        from geometry_msgs.msg import Twist
        from sensor_msgs.msg import LaserScan
        self.Twist = Twist
        self.cmd = n.create_publisher(Twist, '/cmd_vel', 10)
        self.scan = None
        n.create_subscription(LaserScan, '/scan', lambda m: setattr(self, 'scan', m),
                              qos_profile_sensor_data)
        from nav_msgs.msg import Odometry
        self.last_odom = None
        n.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self._goal = None
        self.exe = MultiThreadedExecutor(num_threads=3)
        self.exe.add_node(n)
        threading.Thread(target=self.exe.spin, daemon=True).start()

    def _on_color(self, m):
        with self._lock:
            self.color = (m, time.monotonic())      # message + when it ARRIVED (stale check)

    def latest_color(self):
        with self._lock:
            return self.color

    def _on_odom(self, m):
        self.last_odom = time.monotonic()

    def wheels_ok(self, max_age=1.5):
        """False when the wheel bridge stopped publishing odometry (USB drop / crash)."""
        return self.last_odom is not None and time.monotonic() - self.last_odom < max_age

    def check_wheels(self):
        if not self.wheels_ok():
            raise WheelsDown('no odometry for 1.5 s - wheel ESP32 or bridge is down')

    def publish(self, obj):
        self.pub.publish(self.String(data=json.dumps(obj)))

    # ---- TF
    def cam_to_map(self, xyz, frame, stamp):
        from geometry_msgs.msg import PointStamped
        from tf2_geometry_msgs import do_transform_point
        pt = PointStamped()
        pt.header.frame_id, pt.header.stamp = frame, stamp
        pt.point.x, pt.point.y, pt.point.z = (float(v) for v in xyz)
        try:
            tr = self.tf.lookup_transform('map', frame, stamp, timeout=self.Duration(seconds=0.15))
        except Exception:
            return None
        p = do_transform_point(pt, tr).point
        return (p.x, p.y)

    def cam_to_map_matrix(self, frame, stamp):
        """4x4 camera->map transform for this image, WITHOUT waiting: the exact image time
        if TF already has it, else the newest one (we only locate people while the base is
        still, so the newest is the same pose). 28 Nov: a 0.15 s wait per person per frame
        made the live view lag."""
        tr = None
        for when in (stamp, self.rclpy.time.Time()):
            try:
                tr = self.tf.lookup_transform('map', frame, when)
                break
            except Exception:
                continue
        if tr is None:
            return None
        q, t = tr.transform.rotation, tr.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        T = np.eye(4)
        T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        T[:3, 3] = (t.x, t.y, t.z)
        return T

    def robot_pose(self):
        try:
            tr = self.tf.lookup_transform('map', 'base_footprint', self.rclpy.time.Time())
        except Exception:
            return None
        q = tr.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return Pose2D(tr.transform.translation.x, tr.transform.translation.y, yaw)

    # ---- motion (only used with --go)
    def _run_action(self, client, goal, timeout):
        if not client.wait_for_server(timeout_sec=5.0):
            say('action server not available')
            return False
        fut = client.send_goal_async(goal)
        end = time.monotonic() + timeout
        while not fut.done():
            if time.monotonic() > end:
                return False
            self.idle()
        handle = fut.result()
        if not handle.accepted:
            return False
        self._goal = handle
        res = handle.get_result_async()
        while not res.done():
            if time.monotonic() > end:
                say('Nav2 goal timed out after %.0f s - cancelling' % timeout)
                self.cancel()
                return False
            self.check_wheels()
            self.idle()
        self._goal = None
        from action_msgs.msg import GoalStatus
        return res.result().status == GoalStatus.STATUS_SUCCEEDED

    def navigate(self, pose: Pose2D, timeout=90.0):
        from geometry_msgs.msg import PoseStamped
        g = self.NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = 'map'
        ps.header.stamp = self.node.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = pose.x, pose.y
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(pose.yaw / 2), math.cos(pose.yaw / 2)
        g.pose = ps
        return self._run_action(self.nav, g, timeout)

    def _odom_yaw(self):
        try:
            tr = self.tf.lookup_transform('odom', 'base_footprint', self.rclpy.time.Time())
        except Exception:
            return None
        q = tr.transform.rotation
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def nearest_obstacle(self):
        """Closest LiDAR return (m), any direction. The scan is already self-filtered."""
        s = self.scan
        if s is None:
            return None
        good = [r for r in s.ranges if math.isfinite(r) and s.range_min < r < s.range_max]
        return min(good) if good else float('inf')

    def turn(self, angle, max_w=0.30, ramp_s=1.0, clear_m=0.35, tol=math.radians(3)):
        """Turn in place by `angle` with our OWN gentle command (28 Nov: Nav2's spin went at
        1.0 rad/s, refused with 'Collision Ahead', and the hard start came just before a USB drop).

        Ramps up over ramp_s, slows near the end, pauses while anything is within clear_m
        of the LiDAR (a person close to the corners), gives up after a timeout.
        """
        self.check_wheels()
        start = self._odom_yaw()
        if start is None:
            say('turn: no odom TF')
            return False
        t0 = time.monotonic()
        timeout = abs(angle) / max_w * 2.5 + 5.0
        blocked_since = None
        try:
            while time.monotonic() - t0 < timeout:
                self.check_wheels()
                yaw = self._odom_yaw()
                if yaw is None:
                    break
                done = math.atan2(math.sin(yaw - start), math.cos(yaw - start))
                left = angle - done
                if abs(left) <= tol:
                    return True
                near = self.nearest_obstacle()
                if near is not None and near < clear_m:
                    self.cmd.publish(self.Twist())
                    blocked_since = blocked_since or time.monotonic()
                    if time.monotonic() - blocked_since > 5.0:
                        say('turn: something within %.2f m for 5 s - not turning' % near)
                        return False
                    self.idle()
                    continue
                blocked_since = None
                ramp = min(1.0, (time.monotonic() - t0) / ramp_s)
                w = max_w * max(0.35, ramp) * min(1.0, abs(left) / math.radians(20) + 0.3)
                tw = self.Twist()
                tw.angular.z = math.copysign(min(max_w, w), left)
                self.cmd.publish(tw)
                self.idle()
            say('turn: timed out')
            return False
        finally:
            self.stop_base()

    def stop_base(self):
        for _ in range(5):
            self.cmd.publish(self.Twist())
            time.sleep(0.03)

    def cancel(self):
        """Cancel OUR goal and WAIT for Nav2 to confirm (28 Nov: an async cancel followed by
        an immediate shutdown never reached Nav2 and the robot kept driving)."""
        g, self._goal = self._goal, None
        if g is not None:
            try:
                fut = g.cancel_goal_async()
                end = time.monotonic() + 2.0
                while not fut.done() and time.monotonic() < end:
                    time.sleep(0.02)
            except Exception as exc:
                say('cancel error: %r' % exc)
        self.stop_base()

    def cancel_all_nav(self):
        """Belt and braces at exit: cancel EVERY goal on the Nav2 action servers we use."""
        from action_msgs.srv import CancelGoal
        for name in ('/navigate_to_pose/_action/cancel_goal', '/follow_path/_action/cancel_goal'):
            try:
                c = self.node.create_client(CancelGoal, name)
                if c.wait_for_service(timeout_sec=1.0):
                    fut = c.call_async(CancelGoal.Request())     # empty request = cancel all
                    end = time.monotonic() + 2.0
                    while not fut.done() and time.monotonic() < end:
                        time.sleep(0.02)
            except Exception as exc:
                say('cancel-all error on %s: %r' % (name, exc))
        self.stop_base()

    def shutdown(self):
        self.cancel()
        self.cancel_all_nav()
        say('Nav2 goals cancelled, base stopped')
        try:
            self.exe.shutdown()
            self.node.destroy_node()
            self.rclpy.shutdown()
        except Exception:
            pass


# ======================================================================= watcher
class CallerWatch:
    """Vision part, split so the live view stays smooth (29 Nov lag fix).

    * A background WORKER thread: newest camera frame -> pose (GPU) -> wave logic ->
      (only when needed) depth + ONE map transform per frame.
    * The main thread only DRAWS: newest camera frame + newest pose overlay, at camera
      rate, from watch() and while the base moves (io.idle). Slow processing can no longer
      freeze the picture.
    Wave rules are the teammate's unchanged v3.1 code; from their v3.1 node we also take
    the skeleton overlay, the 0.4 s stale-frame reset and strict colour/depth pairing.
    """

    MODES = ('WATCH', 'CHECK', 'MOVING')   # WATCH: find waves; CHECK: who is here; MOVING: view only

    def __init__(self, args, io: RosIO):
        from ultralytics import YOLO
        self.args, self.io = args, io
        self.model = YOLO(args.model)
        self.device = args.device
        self.detector = WaveDetector()
        self.queue = CallerQueue()
        self.voice = Voice(not args.no_voice)
        self.lock = threading.RLock()
        self.collecting = {}          # tracklet id -> dict(avg, event, frame, t0)
        self.mode = 'WATCH'
        self._reset_request = True
        self.people_seen = []         # map xy of people seen since the last watch() started
        self.people_max = 0
        self.card = None
        self.overlay = None           # newest processing result for drawing
        self.stats = dict(processed=0, stale=0, no_depth=0, no_tf=0)
        self._proc_times = []
        self._shown_stamp = None
        self._stop = threading.Event()
        run = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.out = Path(args.out).expanduser() / run
        self.out.mkdir(parents=True, exist_ok=True)
        say('saving to %s  (pose on %s)' % (self.out, 'GPU' if str(self.device) != 'cpu' else 'CPU'))
        io.idle = self._idle
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def close(self):
        """Stop the vision thread and WAIT for it: exiting while it is inside the GPU
        model aborts Python ('terminate called without an active exception')."""
        self._stop.set()
        if self.worker.is_alive() and threading.current_thread() is not self.worker:
            self.worker.join(timeout=2.0)

    # ================================================================ worker thread
    def _work(self):
        last_stamp = None
        while not self._stop.is_set():
            got = self.io.latest_color()
            if got is None:
                time.sleep(0.005)
                continue
            msg, arrival = got
            t = stamp_s(msg)
            if last_stamp is not None and t <= last_stamp:
                time.sleep(0.003)        # nothing new yet
                continue
            last_stamp = t
            if time.monotonic() - arrival > self.args.max_age:
                # v3.1 rule: a frame this old must not feed the wave logic.
                with self.lock:
                    self.stats['stale'] += 1
                    self._reset_request = True
                continue
            try:
                self._process(msg, t)
            except Exception as exc:     # never let one bad frame kill the vision thread
                now = time.monotonic()
                if now - getattr(self, '_last_err', 0.0) > 2.0:     # don't flood the terminal
                    self._last_err = now
                    say('vision error: %r' % exc)
                time.sleep(0.05)

    def _process(self, msg, t):
        t0 = time.perf_counter()
        frame = to_bgr(msg)
        res = self.model.predict(frame, imgsz=self.args.imgsz, conf=0.35,
                                 device=self.device, verbose=False)[0]
        dets = parse_detections(res)
        infer_ms = (time.perf_counter() - t0) * 1000
        with self.lock:
            mode = self.mode
            if self._reset_request:
                self.detector.reset()
                self._reset_request = False
            events, states = [], []
            if mode != 'MOVING':
                try:
                    events = self.detector.update(dets, t)
                except ValueError:       # out-of-order stamp
                    self.detector.reset()
                    events = []
                states = self.detector.current_states(t)
                if mode != 'WATCH':
                    events = []
                for ev in events:
                    if ev.event_type == 'WAVING_CANDIDATE' and ev.tracklet_id not in self.collecting:
                        say('wave seen (track %d, %s hand)' % (ev.tracklet_id, ev.side))
                        self.collecting[ev.tracklet_id] = dict(avg=PositionAverager(), event=ev,
                                                               frame=frame.copy(), t0=time.monotonic())
                need_xyz = bool(self.collecting) or mode == 'CHECK' or self.args.always_locate
                tracks = [tr for tr in self.detector.tracks.values() if abs(tr.last_seen - t) < 1e-5]
                self.people_max = max(self.people_max, len(tracks))
            else:
                need_xyz, tracks = False, []

        people = {}
        if need_xyz and tracks:
            people = self._locate(msg, t, tracks)

        with self.lock:
            for tid, xy in people.items():
                self.people_seen.append(xy)
                if tid in self.collecting:
                    self.collecting[tid]['avg'].add(xy)
            self._finish_collecting()
            self.stats['processed'] += 1
            total_ms = (time.perf_counter() - t0) * 1000
            self._proc_times = (self._proc_times + [time.monotonic()])[-30:]
            self.overlay = dict(stamp=t, dets=dets, states=states, events=events,
                                infer_ms=infer_ms, total_ms=total_ms, mode=mode,
                                located=people)

    def _locate(self, msg, t, tracks):
        """Chest point of every current person -> map. ONE depth decode and ONE
        transform lookup per frame, never a blocking wait (that was the lag)."""
        matched, why = self.io.depth_cache.match(t, msg.header.frame_id, msg.width, msg.height,
                                                 tolerance_s=self.args.max_depth_gap,
                                                 max_reception_age_s=self.args.max_age)
        if matched is None:
            self.stats['no_depth'] += 1
            return {}
        depth = decode_depth_m(matched.depth_msg)
        T = self.io.cam_to_map_matrix(msg.header.frame_id, msg.header.stamp)
        if T is None:
            self.stats['no_tf'] += 1
            return {}
        out = {}
        for tr in tracks:
            ob = torso_xyz(tr, depth, matched.info_msg, msg.header.frame_id)
            if ob['xyz_valid']:
                p = T @ np.array(list(ob['xyz_camera_m']) + [1.0])
                out[tr.tid] = (float(p[0]), float(p[1]))
        return out

    def _finish_collecting(self):
        now = time.monotonic()
        for tid, c in list(self.collecting.items()):
            age = now - c['t0']
            xy = c['avg'].result()
            if xy is not None and age >= 0.6:
                del self.collecting[tid]
                caller, new = self.queue.add(xy, c['event'].timestamp_s)
                if new:
                    caller.photo = self._save_card(caller, c)
                    say('NEW CALLER %s at map (%.2f, %.2f)  photo %s'
                        % (caller.call_id, xy[0], xy[1], caller.photo))
                    self.voice.say(LINES['seen'])
                else:
                    say('%s waved again (same spot)' % caller.call_id)
                self._publish()
            elif age > 2.5:
                del self.collecting[tid]
                # Still save the photo: it is proof of detection for the referee.
                path = self._save_card(None, c)
                say('wave seen but could not locate the person on the map '
                    '(depth/TF). Photo kept: %s' % path)

    def _save_card(self, caller, c):
        import cv2
        img = c['frame'].copy()
        x1, y1, x2, y2 = (int(v) for v in c['event'].bbox_xyxy)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        name = caller.call_id if caller else 'unlocated_%d' % c['event'].tracklet_id
        label = name + ('  map (%.2f, %.2f)' % caller.map_xy if caller else '  (no map position)')
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(img, 'I SAW YOU WAVING  ' + label, (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        path = self.out / (name + '.jpg')
        cv2.imwrite(str(path), img)
        self.card = img
        return str(path)

    def _publish(self):
        data = [dict(call_id=c.call_id, map_xy=[round(v, 3) for v in c.map_xy],
                     seen_at=c.seen_at, photo=c.photo, served=c.served, attempts=c.attempts)
                for c in self.queue.callers]
        self.io.publish(dict(callers=data))
        (self.out / 'callers.json').write_text(json.dumps(data, indent=2))

    # ================================================================ drawing (main thread)
    def ui_tick(self, wait_ms=10):
        """Draw the NEWEST camera frame with the newest pose overlay. Cheap; call often."""
        if not self.args.view:
            time.sleep(wait_ms / 1000.0)
            return
        import cv2
        got = self.io.latest_color()
        if got is not None and stamp_s(got[0]) != self._shown_stamp:
            msg = got[0]
            self._shown_stamp = stamp_s(msg)
            with self.lock:
                ov = self.overlay
                pending = len(self.queue.pending())
                fps = (len(self._proc_times) - 1) / (self._proc_times[-1] - self._proc_times[0]) \
                    if len(self._proc_times) > 1 and self._proc_times[-1] > self._proc_times[0] else 0.0
            cv2.imshow('restaurant: live', draw_overlay(to_bgr(msg), ov, pending, fps,
                                                       self.args.kp_conf, self.mode))
            if self.card is not None:
                cv2.imshow('restaurant: caller (shown to referee)', self.card)
        if cv2.waitKey(max(1, int(wait_ms))) & 0xFF == ord('q'):
            raise KeyboardInterrupt

    def _idle(self):
        """Called while Nav2 drives or the base turns: keep the live view running."""
        self.set_mode('MOVING')
        self.ui_tick(wait_ms=30)

    def set_mode(self, mode):
        with self.lock:
            if mode != self.mode:
                self.mode = mode
                self._reset_request = True      # camera view changed: old wave history invalid

    # ================================================================ go-loop helpers
    def watch(self, seconds, detect=True):
        """Look for `seconds` with the base still. Returns the most people seen at once."""
        with self.lock:
            self.people_seen = []
            self.people_max = 0
        self.set_mode('WATCH' if detect else 'CHECK')
        with self.lock:
            self._reset_request = True
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.ui_tick()
            if detect:
                with self.lock:
                    found = self.queue.next() is not None and not self.collecting
                if found:
                    break
        with self.lock:
            return self.people_max

    @property
    def last_people_map(self):
        with self.lock:
            return list(self.people_seen)


# Arms + shoulders, as in the teammate's v3.1 view, plus hips/legs thinly for context.
ARM_LINES = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6))
BODY_LINES = ((5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
STATE_COLOUR = dict(WAVE_CONFIRMED=(0, 0, 255), HAND_RAISED=(0, 165, 255),
                    RAISING=(0, 165, 255), IDLE=(30, 220, 30), POSE_UNCERTAIN=(160, 160, 160))


def draw_overlay(img, ov, pending, fps, kp_conf=0.48, mode='WATCH'):
    """Live view: newest frame + latest pose results (boxes, skeleton, wave state)."""
    import cv2
    out = img if img.flags.writeable else img.copy()
    if ov is not None:
        for d in ov['dets']:
            x1, y1, x2, y2 = (int(z) for z in d.bbox)
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 220, 0), 2)
            for lines, col, th in ((BODY_LINES, (140, 140, 140), 1), (ARM_LINES, (40, 220, 40), 2)):
                for i, j in lines:
                    pi, pj = d.keypoints[i], d.keypoints[j]
                    if pi[2] >= kp_conf and pj[2] >= kp_conf:
                        cv2.line(out, (int(pi[0]), int(pi[1])), (int(pj[0]), int(pj[1])), col, th)
            for j in (5, 6, 7, 8, 9, 10):
                p = d.keypoints[j]
                if p[2] >= kp_conf:
                    cv2.circle(out, (int(p[0]), int(p[1])), 4, (0, 180, 255), -1)
        for st in ov['states']:
            x1, y1, x2, y2 = (int(z) for z in st['bbox_xyxy'])
            col = STATE_COLOUR.get(st['state'], (255, 255, 255))
            txt = 'T%d %s' % (st['tracklet_id'], st['state'])
            xy = ov['located'].get(st['tracklet_id'])
            if xy:
                txt += '  map(%.1f,%.1f)' % xy
            cv2.putText(out, txt, (max(4, x1), max(100, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        for e in ov['events']:
            cv2.circle(out, (int(e.wrist_xy[0]), int(e.wrist_xy[1])), 14, (0, 0, 255), 3)
    cv2.rectangle(out, (0, 0), (out.shape[1], 64), (0, 0, 0), -1)
    head = {'WATCH': 'WATCHING FOR WAVES', 'CHECK': 'CHECKING WHO IS HERE',
            'MOVING': 'MOVING - not looking for waves (Q = stop)'}.get(mode, mode)
    cv2.putText(out, head, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 200, 255) if mode == 'MOVING' else (0, 255, 0), 2)
    info = 'pose %.0f ms | vision %.1f fps | pending callers %d' % (
        ov['infer_ms'] if ov else 0, fps, pending)
    cv2.putText(out, info, (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 2)
    return out


# ======================================================================= --go loop
def go_loop(w: CallerWatch, io: RosIO, args):
    t0 = time.monotonic()
    while io.robot_pose() is None or not io.wheels_ok():
        if time.monotonic() - t0 > 20:
            raise WheelsDown('no map TF or no odometry after 20 s - is the robot stack running?')
        say('waiting for map TF and odometry ...')
        w.ui_tick(wait_ms=1000)
    bar = io.robot_pose()
    say('bar (start) pose: (%.2f, %.2f) yaw %.0f deg' % (bar.x, bar.y, math.degrees(bar.yaw)))
    w.voice.say(LINES['ready'])

    # 1) Look around once: find the watch direction (where most people are).
    #    A wave seen during this look-around is served straight away.
    step = math.radians(args.turn_deg)
    best_yaw, best_count = bar.yaw, -1
    for _ in range(int(round(2 * math.pi / step))):
        count = w.watch(args.watch_s)
        p = io.robot_pose()
        if p and count > best_count:
            best_yaw, best_count = p.yaw, count
        if w.queue.next() is not None:
            break
        io.turn(step)
    watch_yaw = best_yaw
    say('watch direction %.0f deg (%d people seen there)' % (math.degrees(watch_yaw), best_count))

    while True:
        caller = w.queue.next()
        if caller is None:
            # 2) Nobody waiting: watch; if no waver, turn one step and watch again.
            p = io.robot_pose()
            if p is not None and abs(_wrap(watch_yaw - p.yaw)) > math.radians(10):
                io.turn(_wrap(watch_yaw - p.yaw))
            for _ in range(int(round(2 * math.pi / step))):
                w.watch(args.watch_s)
                if w.queue.next() is not None:
                    break
                io.turn(step)
            continue

        # 3) Drive to the first caller seen.
        robot = io.robot_pose()
        grid = GridView.from_msg(io.grid) if io.grid is not None else None
        spots = free_approaches((robot.x, robot.y), caller.map_xy,
                                grid.is_free if grid else (lambda x, y: None),
                                stand_off=args.stand_off)[:args.max_spots]
        if not spots:
            say('%s: no free parking spot near them' % caller.call_id)
            w.queue.mark_failed(caller.call_id)
            w.voice.say(LINES['later'])
            continue
        reached = False
        for i, goal in enumerate(spots, 1):
            say('%s: spot %d/%d (%.2f, %.2f), %.2f m from the customer'
                % (caller.call_id, i, len(spots), goal.x, goal.y, args.stand_off))
            if io.navigate(goal):
                reached = True
                break
            say('%s: Nav2 could not reach spot %d' % (caller.call_id, i))
            io.cancel()
        if not reached:
            w.queue.mark_failed(caller.call_id)
            w.voice.say(LINES['later'])
            io.navigate(Pose2D(bar.x, bar.y, watch_yaw))
            continue

        # 4) Arrival check: is a person at the saved spot?
        w.watch(2.0, detect=False)
        if customer_present(w.last_people_map, caller.map_xy):
            say('%s: customer found' % caller.call_id)
            w.voice.say(LINES['arrived'])
            w.queue.mark_served(caller.call_id)
            w._publish()
            time.sleep(args.order_wait_s)        # placeholder for part A (taking the order)
        else:
            say('%s: nobody at the saved spot' % caller.call_id)
            w.voice.say(LINES['wave_again'])
            before = len(w.queue.callers)
            w.watch(args.watch_s)
            w.queue.mark_failed(caller.call_id)
            if len(w.queue.callers) > before:
                continue                          # they waved again: go to the new spot

        # 5) Back to the bar, facing the watch direction.
        say('returning to the bar')
        io.navigate(Pose2D(bar.x, bar.y, watch_yaw))


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--go', action='store_true', help='move the base (look around, drive to callers)')
    ap.add_argument('--view', action='store_true', help='show live view + caller card windows')
    ap.add_argument('--no-voice', action='store_true')
    ap.add_argument('--model', default=str(HERE / 'models' / 'yolo11n-pose.pt'))
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default=None, help="pose device: 0 = GPU (default if present), cpu")
    ap.add_argument('--kp-conf', type=float, default=0.48, help='keypoint confidence to draw (v3.1)')
    ap.add_argument('--max-age', type=float, default=0.4,
                    help='drop camera frames older than this (s) - v3.1 stale rule')
    ap.add_argument('--max-depth-gap', type=float, default=0.02,
                    help='max colour/depth capture-time gap (s); v3.1 used 0.015 with enable_sync')
    ap.add_argument('--always-locate', action='store_true',
                    help='show every person\'s map position in the view (more work per frame)')
    ap.add_argument('--watch-s', type=float, default=6.0, help='watch time before turning')
    ap.add_argument('--turn-deg', type=float, default=60.0)
    ap.add_argument('--stand-off', type=float, default=0.9, help='park this far before the customer (m)')
    ap.add_argument('--order-wait-s', type=float, default=5.0)
    ap.add_argument('--max-spots', type=int, default=3, help='parking spots to try before giving up')
    ap.add_argument('--out', default='~/.ros/restaurant')
    ap.add_argument('--image-topic', default='/camera/camera/color/image_raw')
    ap.add_argument('--depth-topic', default='/camera/camera/aligned_depth_to_color/image_raw')
    ap.add_argument('--info-topic', default='/camera/camera/aligned_depth_to_color/camera_info')
    ap.add_argument('--costmap-topic', default='/global_costmap/costmap')
    args = ap.parse_args()
    if args.device is None:
        try:
            import torch
            args.device = 0 if torch.cuda.is_available() else 'cpu'
        except Exception:
            args.device = 'cpu'

    # Terminal closed (SIGHUP) or kill (SIGTERM) must stop the robot like Ctrl+C does.
    import signal

    def _stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGHUP, _stop)

    io = RosIO(args)
    w = CallerWatch(args, io)
    say('running: %s' % ('GO mode - the base WILL move' if args.go else 'watch only - the base will not move'))
    try:
        if args.go:
            go_loop(w, io, args)
        else:
            while True:
                w.ui_tick()
    except KeyboardInterrupt:
        say('stopping')
    except WheelsDown as exc:
        say('FAULT: %s. Stopping. Check the wheel ESP32 USB, then restart the robot stack.' % exc)
        w.voice.say(LINES['fault'])
        time.sleep(3.0)
    except Exception:
        import traceback
        traceback.print_exc()
        say('CRASHED - stopping the robot')
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # a second Ctrl+C must not skip the cancel
        w.close()
        io.shutdown()                                   # cancels Nav2 (confirmed) + zero cmd_vel


if __name__ == '__main__':
    main()
