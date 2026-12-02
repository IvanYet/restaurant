#!/usr/bin/env python3
"""Restaurant Vision v3: v2.1 gestures + independent read-only RGB-D torso observations.

Run ONLY on a machine where ROS 2 and D455 are already working. Do not feed
this diagnostic output to Nav2: torso depth is not a map goal, person center,
verified person identity or table location.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import statistics
import threading
import time
from collections import Counter
from pathlib import Path

from customer_calls_v2 import CallRegister  # v2.1 unchanged
from depth_localizer_v3 import (AlignedDepthCache, decode_depth_m, stamp_s,
                                torso_xyz)
from restaurant_signal_node import Processor, image_to_bgr


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ros',action='store_true',required=True)
    p.add_argument('--seconds',type=float,default=90.0)
    p.add_argument('--model',default='yolo11n-pose.pt')
    p.add_argument('--device',default='cpu')
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--conf',type=float,default=.35)
    p.add_argument('--kp-conf',type=float,default=.48)
    p.add_argument('--max-age',type=float,default=.40,
                   help='Maximum RGB/depth message reception age (s)')
    p.add_argument('--max-depth-gap',type=float,default=.015,
                   help='Maximum capture-header delta RGB vs aligned depth (s)')
    p.add_argument('--depth-scale',type=float,default=.001,
                   help='16UC1 depth raw-unit to metres; verify against measured distance')
    p.add_argument('--min-depth',type=float,default=.35)
    p.add_argument('--max-depth',type=float,default=5.5)
    p.add_argument('--topic',default='/camera/camera/color/image_raw')
    p.add_argument('--depth-topic',default='/camera/camera/aligned_depth_to_color/image_raw')
    p.add_argument('--info-topic',default='/camera/camera/aligned_depth_to_color/camera_info')
    p.add_argument('--output-topic',default='/restaurant/customer_depth_observations')
    p.add_argument('--event-topic',default='/restaurant/calling_customers')
    p.add_argument('--status-topic',default='/restaurant/gesture_status')
    p.add_argument('--ack-topic',default='/restaurant/ack_customer')
    p.add_argument('--out',default='results/live_rgbd_v3_01')
    p.add_argument('--view',action='store_true')
    p.add_argument('--stationary-camera',action='store_true',
                   help='Optional v2.1 image-region call-review mode: fixed camera only')
    args=p.parse_args()
    if args.seconds<0 or args.imgsz<128 or not 0<args.conf<=1 or not 0<args.kp_conf<=1:
        p.error('Bad seconds/imgsz/conf/kp-conf')
    if any(not math.isfinite(x) or x<=0 for x in
           (args.max_age,args.max_depth_gap,args.depth_scale,args.min_depth,args.max_depth)):
        p.error('Depth thresholds must be finite positive numbers')
    if args.min_depth>=args.max_depth:
        p.error('--min-depth must be smaller than --max-depth')
    return args


def build_observation(track, state, matched, depth_m, rgb_stamp, rgb_frame, *, args):
    """Build a serializable status; no fabricated points when depth is invalid."""
    if matched is None or depth_m is None:
        raise ValueError('Only call for depth-matched frames')
    out=torso_xyz(track,depth_m,matched.info_msg,rgb_frame,kp_conf=args.kp_conf,
                  min_depth=args.min_depth,max_depth=args.max_depth)
    out.update({'state':state,'color_capture_stamp_s':round(rgb_stamp,6),
                'depth_capture_stamp_s':round(stamp_s(matched.depth_msg),6),
                'depth_color_stamp_delta_ms':round(matched.stamp_delta_s*1000,2),
                'frame_id':rgb_frame})
    return out


def run_ros(args):
    import cv2
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, CameraInfo
    from std_msgs.msg import String

    rclpy.init()
    frames=queue.Queue(maxsize=1)
    preview=queue.Queue(maxsize=1) if args.view else None
    cache=AlignedDepthCache(capacity=18)
    exit_flag=threading.Event()
    stats=Counter()
    pair_rejects=Counter()
    xyz_rejects=Counter()
    proc=None
    output=Path(args.out).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    f=(output/'depth_observations.jsonl').open('w',buffering=1)
    last_pub=[float('-inf')]
    last_health=[time.monotonic()]
    depth_delta_ms=[]

    class Vision3Node(Node):
        def __init__(self):
            super().__init__('restaurant_v3_rgbd_read_only')
            self.event_pub=self.create_publisher(String,args.event_topic,10)
            self.status_pub=self.create_publisher(String,args.status_topic,10)
            self.depth_pub=self.create_publisher(String,args.output_topic,10)
            self.create_subscription(Image,args.topic,self.on_rgb,qos_profile_sensor_data)
            self.create_subscription(Image,args.depth_topic,self.on_depth,qos_profile_sensor_data)
            self.create_subscription(CameraInfo,args.info_topic,self.on_info,qos_profile_sensor_data)
            self.create_subscription(String,args.ack_topic,self.on_ack,10)
            self.last_rgb_stamp=None

        def on_rgb(self,msg):
            stamp=stamp_s(msg)
            if not math.isfinite(stamp) or stamp<=0 or (
                self.last_rgb_stamp is not None and stamp<=self.last_rgb_stamp):
                stats['rgb_bad_or_nonmonotonic_stamp']+=1
                return
            self.last_rgb_stamp=stamp
            item=(msg,time.monotonic(),stamp,str(msg.header.frame_id))
            stats['rgb_received']+=1
            if frames.full():
                try:
                    frames.get_nowait()
                    stats['latest_rgb_replaced']+=1
                except queue.Empty:pass
            try:frames.put_nowait(item)
            except queue.Full:stats['latest_rgb_replaced']+=1

        def on_depth(self,msg):
            if cache.add_depth(msg):stats['aligned_depth_received']+=1
            else:stats['depth_bad_or_duplicate_stamp']+=1

        def on_info(self,msg):
            cache.set_info(msg)
            stats['aligned_camera_info_received']+=1

        def on_ack(self,msg):
            cid=str(msg.data).strip()
            if not (cid.startswith('call_') and len(cid)==9 and cid[5:].isdigit()):
                print('Ignoring malformed acknowledgment',flush=True);return
            if proc is not None:
                proc.acknowledge(cid,time.monotonic())

        def event(self,s):self.event_pub.publish(String(data=s))
        def status(self,s):self.status_pub.publish(String(data=s))
        def depth(self,s):self.depth_pub.publish(String(data=s))

    node=Vision3Node()
    worker_thread=None
    try:
        # Preserve v2.1 exactly: same YOLO model, track matching, gesture thresholds,
        # event publishers, and call latching logic. No second detector/inference.
        proc=Processor(args,event_publish=node.event,status_publish=node.status,preview_queue=None)

        def worker():
            while not exit_flag.is_set():
                try:rgb_msg,arrival,rgb_stamp,rgb_fid=frames.get(timeout=.15)
                except queue.Empty:continue
                try:
                    frame=image_to_bgr(rgb_msg)
                    ok=proc.process(frame,arrival,ros_stamp=rgb_stamp,
                                    frame_id=rgb_fid,arrival_mono=arrival)
                    if not ok:
                        stats['pose_frame_rejected']+=1
                        continue
                    now=time.monotonic()
                    if now-arrival>args.max_age:
                        stats['rgb_stale_before_depth']+=1
                        continue
                    matched,why=cache.match(rgb_stamp,rgb_fid,frame.shape[1],frame.shape[0],
                                           now=now,tolerance_s=args.max_depth_gap,
                                           max_reception_age_s=args.max_age)
                    observations=[]
                    depth_m=None
                    if matched is not None:
                        try:
                            depth_m=decode_depth_m(matched.depth_msg,args.depth_scale)
                            stats['rgb_depth_pairs_accepted']+=1
                            depth_delta_ms.append(matched.stamp_delta_s*1000)
                        except (ValueError,TypeError) as ex:
                            why='INVALID_DEPTH_IMAGE_'+type(ex).__name__
                            pair_rejects[why]+=1
                            matched=None
                    else:
                        pair_rejects[why]+=1
                    states=proc.detector.current_states(arrival)
                    for s in states:
                        tid=int(s['tracklet_id'])
                        record={'tracklet_id':tid,'state':s['state'],
                                'color_capture_stamp_s':round(rgb_stamp,6),
                                'frame_id':rgb_fid,'xyz_valid':False,
                                'xyz_camera_m':None,
                                'point_type':'VISIBLE_UPPER_TORSO_SURFACE',
                                'identity_verified':False,'navigation_ready':False}
                        if matched is None:
                            record['reason']=why
                        else:
                            tr=proc.detector.tracks.get(tid)
                            if tr is None:
                                record['reason']='TRACKLET_MISSING'
                            else:
                                record=build_observation(tr,s['state'],matched,depth_m,
                                                         rgb_stamp,rgb_fid,args=args)
                        observations.append(record)
                    if time.monotonic()-arrival>args.max_age:
                        # Even if model inference passed its freshness check,
                        # depth decoding could have pushed the RGB frame over age limit.
                        stats['rgb_stale_after_depth']+=1
                        for ob in observations:
                            ob['xyz_valid']=False
                            ob['xyz_camera_m']=None
                            ob['reason']='STALE_RGB_AFTER_DEPTH'
                        why='STALE_RGB_AFTER_DEPTH'
                        matched=None
                    for record in observations:
                        if record['xyz_valid']:
                            stats['xyz_valid_observations']+=1
                        else:
                            stats['xyz_invalid_observations']+=1
                            xyz_rejects[record['reason']]+=1
                    stats['processed_rgb_frames']+=1
                    # Status is explicitly non-navigable; no world/map-frame position.
                    payload={'schema':'restaurant_v3_depth_diagnostic',
                             'rgb_stamp_s':round(rgb_stamp,6),'frame_id':rgb_fid,
                             'rgb_depth_pair_valid':matched is not None,
                             'pair_reason':why if matched is None else 'OK',
                             'people':observations,'camera_frame_only':True,
                             'identity_verified':False,'navigation_ready':False}
                    # Log on every processed frame; publish at ~4 Hz for readability.
                    f.write(json.dumps(payload,allow_nan=False)+'\n')
                    if now-last_pub[0]>=.25:
                        node.depth(json.dumps(payload,allow_nan=False))
                        last_pub[0]=now
                    if preview is not None:
                        shown=frame.copy()
                        for ob in observations:
                            tr=proc.detector.tracks.get(ob['tracklet_id'])
                            if tr is None:continue
                            x1,y1,x2,y2=[int(v) for v in tr.bbox]
                            color=(0,200,0) if ob['xyz_valid'] else (0,180,255)
                            cv2.rectangle(shown,(x1,y1),(x2,y2),color,2)
                            if ob['xyz_valid']:
                                X,Y,Z=ob['xyz_camera_m']
                                desc=f"T{ob['tracklet_id']} {ob['state']} Z={Z:.2f}m X={X:.2f} Y={Y:.2f}"
                                u,v=ob['anchor_pixel']
                                cv2.circle(shown,(round(u),round(v)),5,(0,0,255),-1)
                            else:
                                desc=f"T{ob['tracklet_id']} {ob['state']} XYZ INVALID: {ob['reason']}"
                            cv2.putText(shown,desc,(max(10,x1),max(100,y1-9)),
                                        cv2.FONT_HERSHEY_SIMPLEX,.52,color,2)
                        msg=f"V3 RGB-D | pairs={stats['rgb_depth_pairs_accepted']} | validXYZ={stats['xyz_valid_observations']} | {why}"
                        cv2.rectangle(shown,(0,0),(shown.shape[1],78),(0,0,0),-1)
                        cv2.putText(shown,msg[:125],(12,30),cv2.FONT_HERSHEY_SIMPLEX,.55,(250,250,250),2)
                        cv2.putText(shown,'TORSO CAMERA XYZ ONLY - NOT A NAV GOAL',
                                    (12,58),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,190,255),2)
                        if preview.full():
                            try:preview.get_nowait()
                            except queue.Empty:pass
                        try:preview.put_nowait((shown,time.monotonic()))
                        except queue.Full:pass
                    if time.monotonic()-last_health[0]>=5:
                        last_health[0]=time.monotonic()
                        print(f"HEALTH RGB={stats['processed_rgb_frames']} paired={stats['rgb_depth_pairs_accepted']} "
                              f"validXYZ={stats['xyz_valid_observations']} invalidXYZ={stats['xyz_invalid_observations']} "
                              f"pending={len(proc.calls.active())} pair={why} "
                              f"latency={proc.latencies[-1]:.1f}ms",flush=True)
                except Exception as ex:
                    stats['frame_errors']+=1
                    proc.reset('v3_frame_error')
                    print(f"FRAME ERROR {type(ex).__name__}: {ex}",flush=True)
                    if stats['frame_errors']>=10:
                        print('STOPPED after 10 errors; fix root cause',flush=True)
                        exit_flag.set()

        worker_thread=threading.Thread(target=worker,name='restaurant_v3_rgbd',daemon=False)
        worker_thread.start()
        print('INPUT RGB:  ',args.topic,flush=True)
        print('INPUT DEPTH:',args.depth_topic,flush=True)
        print('INPUT INFO: ',args.info_topic,flush=True)
        print('OUTPUT diagnostic:',args.output_topic,flush=True)
        print('READ-ONLY, camera-frame torso surface points, never navigation goals',flush=True)
        print('Do not start a second RealSense camera. q=close preview. Ctrl+C=stop.',flush=True)
        start=time.monotonic()
        last_display=None
        last_display_at=0.0
        while rclpy.ok() and not exit_flag.is_set():
            rclpy.spin_once(node,timeout_sec=.025)
            if args.view:
                try:last_display,last_display_at=preview.get_nowait()
                except queue.Empty:pass
                if last_display is not None:
                    show=last_display.copy()
                    if time.monotonic()-last_display_at>args.max_age:
                        cv2.putText(show,'STALE PREVIEW - ALL XYZ INVALID',
                                    (15,125),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,255),3)
                    cv2.imshow('Restaurant v3 - camera-frame diagnostics ONLY',show)
                    if cv2.waitKey(1)&255==ord('q'):
                        args.view=False
                        cv2.destroyAllWindows()
            if args.seconds>0 and time.monotonic()-start>=args.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        exit_flag.set()
        if worker_thread is not None: worker_thread.join()
        if proc is not None:
            proc.close({'ros_read_only':True,'rgb_topic':args.topic,
                        'aligned_depth_topic':args.depth_topic,'info_topic':args.info_topic,
                        'depth_diagnostic_topic':args.output_topic})
        f.close()
        lat=sorted(proc.latencies) if proc is not None else []
        summary={'schema':'restaurant_v3_depth_summary',
                 'rgb_topic':args.topic,'aligned_depth_topic':args.depth_topic,
                 'aligned_info_topic':args.info_topic,
                 'output_topic':args.output_topic,'scale_16uc1_m_per_raw_unit':args.depth_scale,
                 'max_depth_gap_ms':args.max_depth_gap*1000,
                 'stats':dict(stats),'pair_rejection_reasons':dict(pair_rejects),
                 'xyz_rejection_reasons':dict(xyz_rejects),
                 'median_pair_stamp_gap_ms':round(statistics.median(depth_delta_ms),2) if depth_delta_ms else None,
                 'max_pair_stamp_gap_ms':round(max(depth_delta_ms),2) if depth_delta_ms else None,
                 'camera_frame_only':True,'identity_verified':False,'navigation_ready':False,
                 'not_a_robot_target':'Visible upper torso surface only; no map TF, no table ID, no approach pose.'}
        (output/'depth_summary.json').write_text(json.dumps(summary,indent=2))
        print('\nDEPTH SUMMARY:\n'+json.dumps(summary,indent=2),flush=True)
        if args.view:
            try:cv2.destroyAllWindows()
            except cv2.error:pass
        node.destroy_node()
        rclpy.shutdown()


if __name__=='__main__':
    run_ros(parse_args())
