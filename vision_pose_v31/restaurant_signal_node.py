#!/usr/bin/env python3
"""Restaurant Vision v2.1 — v2 baseline plus optional stationary-camera call review.

No depth, robot movement, navigation targets, TF positions, or arms.

Offline: python restaurant_signal_node.py --video ~/restaurant_datasets/scene02_waving.avi --model ... --out results/offline02
Live:    python restaurant_signal_node.py --ros --model ... --out results/live02 --view
"""
import argparse
import csv
import json
import math
import queue
import statistics
import threading
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from wave_logic_v2 import Detection, WaveDetector
from customer_calls_v2 import CallRegister
from pose_quality_v31 import quality_of


def timestamp_from_ros_msg(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def image_to_bgr(msg):
    """Convert ROS RGB Image respecting stride; no cv_bridge dependency."""
    import cv2
    import numpy as np
    enc = str(msg.encoding).lower()
    ch = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}.get(enc)
    if ch is None:
        raise ValueError('Unsupported RGB encoding: ' + str(msg.encoding))
    if msg.width <= 0 or msg.height <= 0 or msg.step < msg.width * ch:
        raise ValueError('Invalid image dimensions / stride')
    data = np.frombuffer(msg.data, dtype=np.uint8)
    if data.size < msg.height * msg.step:
        raise ValueError('Truncated image data')
    img = data[:msg.height * msg.step].reshape(msg.height, msg.step)
    img = img[:, :msg.width * ch].reshape(msg.height, msg.width, ch)
    if enc == 'rgb8':
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == 'bgr8':
        return img.copy()
    if enc == 'rgba8':
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if enc == 'bgra8':
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def parse_detections(result):
    if result.boxes is None or len(result.boxes) == 0:
        return []
    if result.keypoints is None:
        raise RuntimeError('Expected a pose model; no keypoints were returned')
    box = result.boxes.xyxy.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy()
    kpts = result.keypoints.data.cpu().numpy()
    if len(kpts) != len(box) or kpts.ndim != 3 or kpts.shape[1:] != (17, 3):
        raise RuntimeError(f'Expected COCO17 keypoints (x,y,confidence); got {kpts.shape}')
    return [Detection(tuple(map(float, b)), [tuple(map(float, p)) for p in k], float(c))
            for b, category, c, k in zip(box, cls, conf, kpts) if int(category) == 0]


def recorder_timestamps(path):
    p = Path(path).with_suffix('.timestamps.csv')
    if not p.is_file():
        return None
    result = []
    with p.open(newline='') as f:
        for i, row in enumerate(csv.DictReader(f)):
            if int(row['written_index']) != i:
                raise ValueError(f'Nonconsecutive timestamps: {p}')
            result.append(float(row['wall_elapsed_s']))
    if not result or any(not math.isfinite(x) for x in result) or any(b <= a for a, b in zip(result, result[1:])):
        raise ValueError(f'Missing/nonmonotonic timestamps: {p}')
    return result


class Processor:
    def __init__(self, args, event_publish=None, status_publish=None, preview_queue=None):
        from ultralytics import YOLO
        import cv2
        self.cv2 = cv2
        self.args = args
        self.model = YOLO(args.model)
        if getattr(self.model, 'task', None) != 'pose' or str(self.model.names.get(0, '')).lower() != 'person':
            raise RuntimeError('Only person COCO pose models supported, e.g. yolo11n-pose.pt')
        self.detector = WaveDetector(min_box_conf=args.conf, min_kp_conf=args.kp_conf)
        self.calls = CallRegister()
        self.out = Path(args.out).expanduser().resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.snap_dir = self.out / 'snapshots'
        self.snap_dir.mkdir(exist_ok=True)
        self.events_f = (self.out / 'events.jsonl').open('w', buffering=1)
        self.status_f = (self.out / 'status.jsonl').open('w', buffering=1)
        self.quality_f = (self.out / 'pose_quality_v31.jsonl').open('w', buffering=1)
        self.frames_f = (self.out / 'frames.csv').open('w', newline='', buffering=1)
        self.frames_csv = csv.writer(self.frames_f)
        self.frames_csv.writerow(['frame','capture_time_s','model_ms','people','states','new_events','pending_calls'])
        self.event_publish, self.status_publish = event_publish, status_publish
        self.preview_queue = preview_queue
        self.video_writer = None
        self.frame_number = 0
        self.event_number = 0
        self.latencies = []
        self.counts = Counter()
        self.ambiguous_frames = 0
        self.last_status_pub = None
        self.last_health = time.monotonic()
        print(f'VISION V2 using model={args.model} classes={self.model.names}', flush=True)
        print('SAFE: no XYZ, no navigation output. Call IDs and tracklets are temporary hypotheses.', flush=True)

    def reset(self, reason):
        self.detector.reset()
        self.counts['resets_' + reason] += 1
        # Pending calls deliberately survive a tracking reset; they are just
        # stored evidence, NOT valid positions or verified customer identities.

    def acknowledge(self, call_id, at_s=None):
        if self.calls.acknowledge(call_id, at_s):
            self.counts['acknowledgments'] += 1
            print(f'ACK {call_id}: removed from pending call list', flush=True)
            return True
        print(f'ACK IGNORED: unknown/already acknowledged {call_id}', flush=True)
        return False

    def draw(self, frame, detections, states, events, infer_ms):
        cv2 = self.cv2
        out = frame.copy()
        state_by_box = []
        for st in states:
            state_by_box.append(st)
            x1, y1, _, _ = [int(z) for z in st['bbox_xyxy']]
            clr = ((30, 220, 30) if st['state'] == 'IDLE' else
                   (0, 165, 255) if st['state'] in ('RAISING','HAND_RAISED') else (0, 0, 255))
            cv2.putText(out, f"T{st['tracklet_id']} {st['state']}",
                        (max(8,x1), max(105,y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.56, clr, 2)
        for d in detections:
            x1,y1,x2,y2 = [int(z) for z in d.bbox]
            cv2.rectangle(out, (x1,y1),(x2,y2),(255,220,0),2)
            for i,j in ((5,7),(7,9),(6,8),(8,10),(5,6)):
                pi,pj=d.keypoints[i],d.keypoints[j]
                if pi[2] >= self.args.kp_conf and pj[2] >= self.args.kp_conf:
                    cv2.line(out,(int(pi[0]),int(pi[1])),(int(pj[0]),int(pj[1])),(40,220,40),2)
            for j in (5,6,7,8,9,10):
                p=d.keypoints[j]
                if p[2] >= self.args.kp_conf:
                    cv2.circle(out,(int(p[0]),int(p[1])),4,(0,180,255),-1)
        active = self.calls.active()
        readable = ', '.join(f"T{x['tracklet_id']}:{x['state']}" for x in states[:3]) or 'NO VALID TRACK'
        if len(states)>3:
            readable += ' ...'
        cv2.putText(out,f'RESTAURANT V2 | {readable}',(12,30),cv2.FONT_HERSHEY_SIMPLEX,0.63,(0,240,255),2)
        cv2.putText(out,f'New events={len(events)} | PENDING CALLS={len(active)} | infer={infer_ms:.0f}ms',
                    (12,57),cv2.FONT_HERSHEY_SIMPLEX,0.57,(240,240,240),2)
        cv2.putText(out,'GESTURE CANDIDATES ONLY | NO NAV / NO XYZ',
                    (12,83),cv2.FONT_HERSHEY_SIMPLEX,0.53,(200,200,200),2)
        for e in events:
            cv2.circle(out,(int(e.wrist_xy[0]),int(e.wrist_xy[1])),14,(0,0,255),3)
        return out

    def annotated_video(self, frame, fps):
        if self.video_writer is None:
            h,w=frame.shape[:2]
            dest=str(self.out/'annotated.avi')
            self.video_writer=self.cv2.VideoWriter(dest,self.cv2.VideoWriter_fourcc(*'MJPG'),
                                                    max(1.,min(float(fps),30.)),(w,h))
            if not self.video_writer.isOpened():
                raise RuntimeError('Could not open video writer: ' + dest)
        self.video_writer.write(frame)

    def process(self, frame, t, ros_stamp=None, frame_id='offline_video', arrival_mono=None,
                write_video=False, fps=10.):
        if arrival_mono is not None and time.monotonic()-arrival_mono>self.args.max_age:
            self.counts['stale_before_inference']+=1
            self.reset('stale')
            return False
        start=time.perf_counter()
        result=self.model.predict(frame,imgsz=self.args.imgsz,conf=self.args.conf,
                                  device=self.args.device,verbose=False)[0]
        elapsed_ms=(time.perf_counter()-start)*1000
        self.latencies.append(elapsed_ms)
        if arrival_mono is not None and time.monotonic()-arrival_mono>self.args.max_age:
            self.counts['stale_after_inference']+=1
            self.reset('stale')
            return False
        detections=parse_detections(result)
        before_ambiguous=self.detector.ambiguous_associations
        try:
            events=self.detector.update(detections,t)
        except ValueError:
            self.counts['out_of_order_timestamps']+=1
            self.reset('timestamp')
            return False
        if self.detector.ambiguous_associations > before_ambiguous:
            self.ambiguous_frames += 1
        states=self.detector.current_states(t)
        # Additional diagnostic output only. No changes to tracker, gesture
        # decisions, ROS schemas, or v5 compatibility.
        diagnostics = []
        for st in states:
            tr=self.detector.tracks.get(st['tracklet_id'])
            if tr is not None:
                diagnostics.append(quality_of(tr,st['state'],self.detector))
        self.quality_f.write(json.dumps({
            'schema':'restaurant_pose_quality_v31',
            'frame_capture_time_s':round(float(t),6),
            'source_header_stamp_sec':ros_stamp,
            'tracks':diagnostics,
            'ambiguous_associations_cumulative':self.detector.ambiguous_associations,
        })+'\n')
        self.frame_number+=1
        self.counts['processed']+=1
        self.frames_csv.writerow([self.frame_number,round(t,6),round(elapsed_ms,2),len(detections),
                                  '|'.join(f"{s['tracklet_id']}:{s['state']}" for s in states),
                                  len(events),len(self.calls.active())])
        annotated=self.draw(frame,detections,states,events,elapsed_ms)
        for event in events:
            self.event_number+=1
            self.counts[event.event_type]+=1
            fname=f'event_{self.event_number:04d}_{event.event_type}_t{event.tracklet_id}.jpg'
            saved=self.snap_dir/fname
            if not self.cv2.imwrite(str(saved),annotated):
                print('WARNING: unable to save event image',saved,flush=True)
            item=asdict(event)
            item.update({'schema':'restaurant_vision_v2_event','source_header_stamp_sec':ros_stamp,
                         'frame_id':frame_id,'snapshot_path':str(saved),'xyz_valid':False,
                         'xyz_camera':None,'navigation_ready':False,
                         'warning':'candidate only, no verified customer identity or 3D location'})
            pending, review = self.calls.triage_candidate(
                event,frame_id,str(saved),stationary_camera=getattr(self.args,'stationary_camera',False))
            if review is not None:
                item['review_required'] = review
                self.counts['review_required'] += 1
                print(f"REVIEW REQUIRED {review['review_id']} near {review['prior_call_id']} "
                      f"(different tracklets; identity unknown)",flush=True)
            if pending is not None:
                item['new_pending_call_id']=pending.call_id
                self.counts['new_pending_calls']+=1
                print(f'PENDING CALL CREATED {pending.call_id} by tracklet={event.tracklet_id}',flush=True)
            self.events_f.write(json.dumps(item)+'\n')
            if self.event_publish:
                self.event_publish(json.dumps(item))
            print(f'[{self.event_number}] {event.event_type} T{event.tracklet_id} '
                  f'{event.side} amp={event.normalized_motion:.2f} reversals={event.reversals}',flush=True)
        # Re-render header after call registration, so the new pending count appears this frame.
        if events:
            annotated=self.draw(frame,detections,states,events,elapsed_ms)
        if write_video:
            self.annotated_video(annotated,fps)
        if self.preview_queue is not None:
            if self.preview_queue.full():
                try:self.preview_queue.get_nowait()
                except queue.Empty:pass
            try:self.preview_queue.put_nowait((annotated,time.monotonic()))
            except queue.Full:pass
        if self.last_status_pub is None or t-self.last_status_pub>=.25:
            payload={'schema':'restaurant_vision_v2_status','time_s':round(t,6),
                     'source_header_stamp_sec':ros_stamp,'frame_id':frame_id,
                     'tracked_people':states,'pending_call_ids':[c['call_id'] for c in self.calls.active()],
                     'fresh':True, 'navigation_ready':False,
                     'note':'Continuously observed states. An event is only a state transition.'}
            js=json.dumps(payload)
            self.status_f.write(js+'\n')
            if self.status_publish:
                self.status_publish(js)
            self.last_status_pub=t
        if time.monotonic()-self.last_health>=5.:
            self.last_health=time.monotonic()
            print(f'HEALTH frames={self.frame_number} states={len(states)} '
                  f'events={self.event_number} pending={len(self.calls.active())} '
                  f'ambiguous={self.detector.ambiguous_associations} model={elapsed_ms:.1f}ms',flush=True)
        return True

    def close(self, extra=None):
        if self.video_writer is not None:
            self.video_writer.release()
        self.frames_f.close()
        self.events_f.close()
        self.status_f.close()
        self.quality_f.close()
        (self.out/'calls.json').write_text(json.dumps(self.calls.all(),indent=2))
        (self.out/'reviews.json').write_text(json.dumps(self.calls.reviews(),indent=2))
        lat=sorted(self.latencies)
        summary={'schema':'restaurant_vision_v2_summary','model':self.args.model,
                 'frames_processed':self.frame_number,'events':self.event_number,
                 'raised_hand_candidates':self.counts['RAISED_HAND_CANDIDATE'],
                 'waving_candidates':self.counts['WAVING_CANDIDATE'],
                 'pending_calls':len(self.calls.active()),
                 'ambiguous_associations':self.detector.ambiguous_associations,
                 'frames_with_ambiguity':self.ambiguous_frames,
                 'review_required':len(self.calls.reviews()),
                 'stationary_camera_review_mode':bool(getattr(self.args,'stationary_camera',False)),
                 'mean_inference_ms':round(statistics.mean(lat),1) if lat else None,
                 'p95_inference_ms':round(lat[int((len(lat)-1)*.95)],1) if lat else None,
                 'max_inference_ms':round(max(lat),1) if lat else None,
                 'counters':dict(self.counts),
                 'disclaimer':'No verified customer identity, XYZ, navigation or robot motion.'}
        if extra: summary.update(extra)
        (self.out/'summary.json').write_text(json.dumps(summary,indent=2))
        print('\nFINAL SUMMARY:\n'+json.dumps(summary,indent=2),flush=True)


def run_video(args):
    import cv2
    path=Path(args.video).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'Video does not exist: {path}')
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot decode video: {path}')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not 1<=fps<=240:
        fps=10.
        print('WARNING: invalid AVI FPS, using 10 for playback')
    times=recorder_timestamps(path)
    if times is not None:
        print(f'Using {len(times)} real recorder elapsed timestamps',flush=True)
    else:
        print('WARNING: no timestamp CSV; gesture timing uses nominal AVI FPS',flush=True)
    proc=Processor(args)
    frames=0
    try:
        while not args.max_frames or frames<args.max_frames:
            ok,frame=cap.read()
            if not ok:
                break
            if times is not None and frames>=len(times):
                raise RuntimeError('Video has more frames than capture-time CSV')
            t=times[frames] if times is not None else frames/fps
            proc.process(frame,t,write_video=True,fps=fps)
            frames+=1
        if times is not None and not args.max_frames and len(times)!=frames:
            raise RuntimeError(f'Frame count mismatch: decoded={frames}; CSV={len(times)}')
    finally:
        cap.release()
        proc.close({'source_video':str(path),'video_frames_decoded':frames,
                    'used_recorder_timestamps':times is not None})


def run_ros(args):
    import rclpy
    import cv2
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    rclpy.init()
    frames=queue.Queue(maxsize=1)
    preview=queue.Queue(maxsize=1) if args.view else None
    shutdown=threading.Event()
    stats=Counter()
    proc=None

    class RGBNode(Node):
        def __init__(self):
            super().__init__('restaurant_vision_v2_read_only')
            self.event_pub=self.create_publisher(String,args.event_topic,10)
            self.status_pub=self.create_publisher(String,args.status_topic,10)
            self.create_subscription(Image,args.topic,self.on_rgb,qos_profile_sensor_data)
            self.create_subscription(String,args.ack_topic,self.on_ack,10)
            self.last_header=None

        def on_rgb(self, msg):
            stamp=timestamp_from_ros_msg(msg)
            if stamp<=0 or (self.last_header is not None and stamp<=self.last_header):
                stats['bad_or_duplicate_stamp']+=1
                return
            self.last_header=stamp
            packet=(msg,time.monotonic(),stamp,str(msg.header.frame_id))
            stats['rgb_received']+=1
            if frames.full():
                try:
                    frames.get_nowait()
                    stats['latest_replaced']+=1
                except queue.Empty:pass
            try:frames.put_nowait(packet)
            except queue.Full:stats['latest_replaced']+=1

        def on_ack(self,msg):
            # Only a call ID. No remote motion command or fake identity merging.
            call_id=str(msg.data).strip()
            if not (call_id.startswith('call_') and len(call_id)==9 and call_id[5:].isdigit()):
                print('IGNORING malformed ACK; expected call_0001 etc.',flush=True)
                return
            if proc is not None:
                proc.acknowledge(call_id,time.monotonic())

        def publish_event(self,s):
            self.event_pub.publish(String(data=s))

        def publish_status(self,s):
            self.status_pub.publish(String(data=s))

    node=RGBNode()
    try:
        proc=Processor(args, event_publish=node.publish_event,
                       status_publish=node.publish_status,preview_queue=preview)
        def worker():
            while not shutdown.is_set():
                try:msg,arrival,stamp,fid=frames.get(timeout=.2)
                except queue.Empty:continue
                try:
                    bgr=image_to_bgr(msg)
                    proc.process(bgr,arrival,ros_stamp=stamp,frame_id=fid,arrival_mono=arrival)
                except Exception as ex:
                    stats['frame_errors']+=1
                    proc.reset('frame_error')
                    print(f'FRAME ERROR {type(ex).__name__}: {ex}',flush=True)
                    if stats['frame_errors']>=10:
                        shutdown.set()
                        print('Stopping after 10 processing errors',flush=True)
        worker_thread=threading.Thread(target=worker,name='restaurant_v2_pose',daemon=False)
        worker_thread.start()
        print('RGB topic:',args.topic,flush=True)
        print('Events:',args.event_topic,'Statuses:',args.status_topic,'ACK:',args.ack_topic,flush=True)
        print('Read-only ROS; q=close preview; Ctrl+C=stop',flush=True)
        start=time.monotonic()
        last_preview=None
        last_preview_ts=0.
        while rclpy.ok() and not shutdown.is_set():
            rclpy.spin_once(node,timeout_sec=.04)
            if args.view:
                try:
                    last_preview,last_preview_ts=preview.get_nowait()
                except queue.Empty:pass
                if last_preview is not None:
                    shown=last_preview.copy()
                    if time.monotonic()-last_preview_ts>args.max_age:
                        cv2.putText(shown,'NO FRESH FRAME - TARGETS INVALID',
                                    (15,115),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,255),3)
                    cv2.imshow('Restaurant V2 - no navigation commands',shown)
                    if cv2.waitKey(1)&255==ord('q'):
                        args.view=False
                        cv2.destroyAllWindows()
            if args.seconds>0 and time.monotonic()-start>=args.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        shutdown.set()
        if 'worker_thread' in locals():worker_thread.join()
        if proc is not None:
            proc.close({'ros_read_only':True,'rgb_topic':args.topic,
                        'event_topic':args.event_topic,'status_topic':args.status_topic,
                        'ack_topic':args.ack_topic,'ros_stats':dict(stats)})
        if args.view:
            try:cv2.destroyAllWindows()
            except cv2.error:pass
        node.destroy_node()
        rclpy.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--video',help='AVI or MP4 input (uses matching .timestamps.csv if present)')
    source.add_argument('--ros',action='store_true',help='Read-only live ROS2 camera subscriber')
    p.add_argument('--model',default='yolo11n-pose.pt')
    p.add_argument('--device',default='cpu')
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--conf',type=float,default=.35)
    p.add_argument('--kp-conf',type=float,default=.48)
    p.add_argument('--max-age',type=float,default=.4)
    p.add_argument('--out',default='results/restaurant_v2')
    p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--seconds',type=float,default=90.)
    p.add_argument('--topic',default='/camera/camera/color/image_raw')
    p.add_argument('--event-topic',default='/restaurant/calling_customers')
    p.add_argument('--status-topic',default='/restaurant/gesture_status')
    p.add_argument('--ack-topic',default='/restaurant/ack_customer')
    p.add_argument('--view',action='store_true')
    p.add_argument('--stationary-camera',action='store_true',
                   help='Test mode ONLY: quarantine spatially overlapping wave calls after track ID changes; never use on a moving robot')
    args=p.parse_args()
    if args.imgsz<128 or not 0<args.conf<=1 or not 0<args.kp_conf<=1 or args.max_age<=0:
        p.error('Invalid imgsz/conf/kp-conf/max-age')
    if args.video:
        run_video(args)
    else:
        run_ros(args)

if __name__=='__main__':
    main()
