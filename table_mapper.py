#!/usr/bin/env python3
"""Restaurant table no-go areas -> Nav2 costmap (runs beside the robot stack).

D455 aligned depth (tabletop) + LiDAR (legs) -> table_core -> a point cloud of no-go
cells on /restaurant/table_cloud. The RESTAURANT Nav2 settings
(config/nav2_restaurant_params.yaml) have an extra 'table_layer' that reads this cloud,
so the planner and controller keep the robot out from under tables.
The follow-me Nav2 settings are NOT changed.

The cloud is published in base_footprint (the costmap measures range from the cloud's
frame origin), re-computed from the remembered map cells every cycle.

Run (started automatically by launch/restaurant_nav.launch.py):
  source ".../task2_with_nav/ros_env.sh"
  python3 table_mapper.py [--rate 3] [--min-hits 2] [--debug]
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'teammate_vision'))
sys.path.insert(0, str(HERE))

from depth_localizer_v3 import AlignedDepthCache, decode_depth_m, stamp_s   # noqa: E402
from table_core import (TableMemory, TableParams, deproject, observe,  # noqa: E402
                        transform)


def say(msg):
    print('[%s] [tables] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


def tf_matrix(tr):
    q, t = tr.transform.rotation, tr.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = (t.x, t.y, t.z)
    return T


def make_cloud(points, frame, stamp):
    from sensor_msgs.msg import PointCloud2, PointField
    msg = PointCloud2()
    msg.header.frame_id, msg.header.stamp = frame, stamp
    msg.height, msg.width = 1, len(points)
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate('xyz')]
    msg.is_bigendian, msg.point_step = False, 12
    msg.row_step, msg.is_dense = 12 * len(points), True
    msg.data = np.asarray(points, dtype=np.float32).tobytes()
    return msg


class TableMapper:
    def __init__(self, args):
        import rclpy
        from rclpy.duration import Duration
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import CameraInfo, Image, LaserScan, PointCloud2
        from tf2_ros import Buffer, TransformListener

        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.rclpy, self.Duration, self.args = rclpy, Duration, args
        self.p = TableParams(min_hits=args.min_hits, z_min=args.z_min, z_max=args.z_max)
        self.memory = TableMemory(self.p)
        self.node = Node('restaurant_table_mapper')
        self.tf = Buffer(cache_time=Duration(seconds=10))
        TransformListener(self.tf, self.node)
        self.depth = AlignedDepthCache(capacity=6)
        self.scan = None
        self._color_stamp = None
        n = self.node
        n.create_subscription(Image, args.depth_topic, lambda m: self.depth.add_depth(m), 3)
        n.create_subscription(CameraInfo, args.info_topic, lambda m: self.depth.set_info(m), 2)
        n.create_subscription(LaserScan, '/scan', lambda m: setattr(self, 'scan', m),
                              qos_profile_sensor_data)
        self.pub = n.create_publisher(PointCloud2, args.cloud_topic, 2)
        self.exe = MultiThreadedExecutor(num_threads=2)
        self.exe.add_node(n)
        threading.Thread(target=self.exe.spin, daemon=True).start()
        self.stats = dict(updates=0, no_depth=0, no_tf=0, tables_seen=0)

    def lookup(self, target, source, stamp):
        try:
            return tf_matrix(self.tf.lookup_transform(target, source, stamp,
                                                      timeout=self.Duration(seconds=0.1)))
        except Exception:
            return None

    def newest_depth(self):
        with self.depth._lock:
            items = list(self.depth._depth)
            info = self.depth._info
        if not items or info is None:
            return None, None
        msg, _ = max(items, key=lambda it: stamp_s(it[0]))
        return msg, info

    def lidar_xy(self):
        s = self.scan
        if s is None:
            return None
        T = self.lookup('map', s.header.frame_id, s.header.stamp)
        if T is None:
            return None
        r = np.asarray(s.ranges, dtype=float)
        a = s.angle_min + np.arange(len(r)) * s.angle_increment
        ok = np.isfinite(r) & (r > s.range_min) & (r < min(s.range_max, 4.0))
        pts = np.column_stack((r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok]), np.zeros(ok.sum())))
        return transform(pts, T)[:, :2]

    def update(self):
        msg, info = self.newest_depth()
        if msg is None:
            self.stats['no_depth'] += 1
            return
        if stamp_s(msg) == self._color_stamp:
            return                                   # nothing new
        self._color_stamp = stamp_s(msg)
        T = self.lookup('map', msg.header.frame_id, msg.header.stamp)
        if T is None:
            self.stats['no_tf'] += 1
            return
        depth = decode_depth_m(msg)
        k = info.k
        pts = deproject(depth, k[0], k[4], k[2], k[5], stride=4, max_range=self.p.max_range)
        R = self.lookup('map', 'base_footprint', msg.header.stamp)
        obs = observe(transform(pts, T), self.lidar_xy(), self.p,
                      camera_xy=(float(T[0, 3]), float(T[1, 3])),
                      robot_xy=(float(R[0, 3]), float(R[1, 3])) if R is not None else None)
        tables = obs.tables
        self.memory.update(obs)
        self.stats['updates'] += 1
        self.stats['tables_seen'] += len(tables)
        if self.args.debug and tables:
            say('%d table patch(es): %s' % (len(tables), ', '.join(
                '%.2f m high, %d top cells, %d leg points' % (t.height, len(t.cells), len(t.legs))
                for t in tables)))

    def publish(self):
        pts_map = self.memory.no_go_points()
        T = self.lookup('base_footprint', 'map', self.rclpy.time.Time())
        if T is None:
            return
        pts = transform(pts_map, T) if len(pts_map) else pts_map
        if len(pts):
            pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < self.args.publish_range]
            pts[:, 2] = 0.30                         # inside the costmap's height window
        self.pub.publish(make_cloud(pts, 'base_footprint', self.node.get_clock().now().to_msg()))

    def run(self):
        period = 1.0 / self.args.rate
        last_report = time.monotonic()
        say('running: tabletop band %.2f-%.2f m, no-go after %d sightings -> %s'
            % (self.p.z_min, self.p.z_max, self.p.min_hits, self.args.cloud_topic))
        while True:
            t0 = time.monotonic()
            try:
                self.update()
                self.publish()
            except Exception as exc:
                say('error: %r' % exc)
            if time.monotonic() - last_report > 10:
                last_report = time.monotonic()
                nt, nr = self.memory.counts()
                say('no-go: %d cells (%.2f m2) = table areas %d + raised obstacles %d | '
                    'updates %d, no depth %d, no TF %d'
                    % (len(self.memory.no_go()), len(self.memory.no_go()) * self.p.cell ** 2, nt, nr,
                       self.stats['updates'], self.stats['no_depth'], self.stats['no_tf']))
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def shutdown(self):
        try:
            self.exe.shutdown()
            self.node.destroy_node()
            self.rclpy.shutdown()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rate', type=float, default=3.0, help='updates per second')
    ap.add_argument('--min-hits', type=int, default=2, help='sightings before a cell is no-go')
    ap.add_argument('--z-min', type=float, default=0.55, help='lowest tabletop height (m)')
    ap.add_argument('--z-max', type=float, default=1.15, help='highest tabletop height (m)')
    ap.add_argument('--publish-range', type=float, default=6.0, help='only publish cells this close (m)')
    ap.add_argument('--debug', action='store_true', help='print every detected table patch')
    ap.add_argument('--depth-topic', default='/camera/camera/aligned_depth_to_color/image_raw')
    ap.add_argument('--info-topic', default='/camera/camera/aligned_depth_to_color/camera_info')
    ap.add_argument('--cloud-topic', default='/restaurant/table_cloud')
    args = ap.parse_args()
    m = TableMapper(args)
    try:
        m.run()
    except KeyboardInterrupt:
        say('stopping')
    finally:
        m.shutdown()


if __name__ == '__main__':
    main()
