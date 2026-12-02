"""End-to-end test of the threaded vision part with a fake camera and a fake pose model.

Checks: a waving person becomes a caller, the live view can be drawn at any time,
old frames are dropped (v3.1 rule), and only ONE map lookup happens per frame.
"""
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import caller_watch as cw                                  # noqa: E402


class Arr:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


def person(x_wrist, raised=True, shift=0.0):
    kp = np.zeros((17, 3), np.float32)
    kp[5] = (300 + shift, 200, 0.99)     # left shoulder
    kp[6] = (360 + shift, 200, 0.99)     # right shoulder
    kp[9] = (290 + shift, 300, 0.99)     # left wrist (down)
    kp[10] = (380 + shift + x_wrist * 60, 140 if raised else 300, 0.99)
    for j in (7, 8, 11, 12):
        kp[j] = (330 + shift, 260, 0.99)
    return kp, (250 + shift, 120, 420 + shift, 470)


class FakeModel:
    """Returns a person whose right hand waves side to side over time."""

    def __init__(self):
        self.calls = 0

    def predict(self, frame, **kw):
        self.calls += 1
        x = np.sin(self.calls * 1.3) * 1.2
        kp, box = person(x)
        return [types.SimpleNamespace(boxes=Boxes(xyxy=Arr([box]), conf=Arr([0.9])),
                                      keypoints=types.SimpleNamespace(data=Arr([kp])))]


class Boxes(types.SimpleNamespace):
    def __len__(self):
        return 1


class FakeIO:
    """Camera at 30 Hz; TF counts lookups."""

    def __init__(self):
        self.lock = threading.Lock()
        self.msg = None
        self.tf_calls = 0
        self.published = []
        self.idle = lambda: time.sleep(0.03)
        self.depth_cache = None
        self.stop = threading.Event()
        threading.Thread(target=self._camera, daemon=True).start()

    def _camera(self):
        t = 1000.0
        img = np.zeros((480, 640, 3), np.uint8)
        while not self.stop.is_set():
            t += 1 / 30
            m = types.SimpleNamespace(encoding='bgr8', height=480, width=640, step=640 * 3,
                                      data=img.tobytes(),
                                      header=types.SimpleNamespace(
                                          frame_id='camera_color_optical_frame',
                                          stamp=types.SimpleNamespace(sec=int(t), nanosec=int((t % 1) * 1e9))))
            with self.lock:
                self.msg = (m, time.monotonic())
            time.sleep(1 / 30)

    def latest_color(self):
        with self.lock:
            return self.msg

    def publish(self, obj):
        self.published.append(obj)


def make_watch(io, tmp_path, locate=None):
    args = types.SimpleNamespace(model='unused', device='cpu', no_voice=True, out=str(tmp_path),
                                 imgsz=640, view=False, kp_conf=0.48, max_age=0.4,
                                 max_depth_gap=0.02, always_locate=False)
    real = sys.modules.get('ultralytics')
    sys.modules['ultralytics'] = types.SimpleNamespace(YOLO=lambda path: FakeModel())
    try:
        w = cw.CallerWatch(args, io)
    finally:
        if real is None:
            del sys.modules['ultralytics']
        else:
            sys.modules['ultralytics'] = real
    if locate is not None:
        w._locate = locate
    return w


def test_waving_person_becomes_a_caller(tmp_path):
    io = FakeIO()
    seen = []

    def locate(msg, t, tracks):
        seen.append(len(tracks))
        return {tr.tid: (2.0, 1.0) for tr in tracks}
    w = make_watch(io, tmp_path, locate)
    try:
        w.watch(6.0)
        assert w.queue.next() is not None, 'wave should have produced a caller'
        c = w.queue.next()
        assert c.map_xy == (2.0, 1.0)
        assert Path(c.photo).exists()
        assert io.published, 'caller list must be published'
    finally:
        w.close()
        io.stop.set()


def test_live_view_can_be_drawn_any_time(tmp_path):
    io = FakeIO()
    w = make_watch(io, tmp_path, lambda m, t, tr: {})
    try:
        time.sleep(0.8)
        img = cw.to_bgr(io.latest_color()[0])
        with w.lock:
            ov = w.overlay
        assert ov is not None and ov['dets'], 'worker should have processed frames'
        out = cw.draw_overlay(img, ov, pending=0, fps=12.0, mode='WATCH')
        assert out.shape == (480, 640, 3)
        assert out.any(), 'something must be drawn (skeleton, header)'
        cw.draw_overlay(img, None, 0, 0.0, mode='MOVING')     # no results yet: must not crash
    finally:
        w.close()
        io.stop.set()


def test_old_frames_are_dropped(tmp_path):
    io = FakeIO()
    while io.latest_color() is None:
        time.sleep(0.01)
    io.stop.set()                                          # camera stops: frames go stale
    time.sleep(0.1)
    m, _ = io.latest_color()
    with io.lock:
        io.msg = (m, time.monotonic() - 5.0)               # 5 s old
    w = make_watch(io, tmp_path, lambda m, t, tr: {})
    try:
        time.sleep(0.5)
        assert w.stats['stale'] >= 1
        assert w.stats['processed'] == 0
    finally:
        w.close()


def test_one_map_lookup_per_frame_and_no_waiting(tmp_path):
    """The real _locate: depth + ONE transform lookup per frame, even with 3 people."""
    calls = []

    class Cache:
        def match(self, *a, **kw):
            info = types.SimpleNamespace(width=640, height=480, k=[600, 0, 320, 0, 600, 240, 0, 0, 1],
                                         d=[], distortion_model='', header=types.SimpleNamespace(
                                             frame_id='camera_color_optical_frame'))
            depth = types.SimpleNamespace(encoding='16UC1', width=640, height=480, step=1280,
                                          is_bigendian=0, data=np.full((480, 640), 2000, np.uint16).tobytes())
            return types.SimpleNamespace(depth_msg=depth, info_msg=info), 'OK'
    io = FakeIO()
    while io.latest_color() is None:
        time.sleep(0.01)
    io.stop.set()
    io.depth_cache = Cache()

    def matrix(frame, stamp):
        calls.append(1)
        return np.eye(4)
    io.cam_to_map_matrix = matrix
    w = make_watch(io, tmp_path)
    w.close()
    try:
        tracks = []
        for i, shift in enumerate((0, 150, -200)):
            kp, box = person(0.0, raised=False, shift=shift)
            tracks.append(types.SimpleNamespace(tid=i + 1, keypoints=[tuple(p) for p in kp], bbox=box))
        m, _ = io.latest_color()
        t0 = time.perf_counter()
        out = w._locate(m, 1000.0, tracks)
        assert time.perf_counter() - t0 < 0.1
        assert len(calls) == 1, 'exactly one transform lookup for 3 people'
        assert len(out) == 3 and all(abs(xy[0]) < 5 for xy in out.values())
    finally:
        pass
