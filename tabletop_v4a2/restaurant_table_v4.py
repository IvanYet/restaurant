#!/usr/bin/env python3
"""Restaurant v4a: read-only dining-table ROI + aligned-depth plane audit.

Independent of v3 customer/gesture process. NEVER a nav/table/placement target.
Use --ros to benchmark live RealSense or --image for 2D image recognition.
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

from depth_localizer_v3 import AlignedDepthCache,decode_depth_m,stamp_s
from restaurant_signal_node import image_to_bgr
from table_geometry_v4 import analyze_roi


def parse_roi(text):
    if text is None:return None
    try: values=[float(v.strip()) for v in text.split(',')]
    except ValueError:raise argparse.ArgumentTypeError('ROI must be x1,y1,x2,y2')
    if len(values)!=4 or not all(math.isfinite(v) for v in values) or not (
            values[0]<values[2] and values[1]<values[3]):
        raise argparse.ArgumentTypeError('ROI must be x1,y1,x2,y2 (x2>x1,y2>y1)')
    return values


def get_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--ros',action='store_true',help='Live aligned RGB-D stream')
    mode.add_argument('--image',help='Single image: 2D detection ONLY, no 3D')
    p.add_argument('--seconds',type=float,default=60)
    p.add_argument('--model',default='yolo11n.pt',help='COCO detection model, not yolo11n-pose.pt')
    p.add_argument('--device',default='cpu')
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--conf',type=float,default=.25)
    p.add_argument('--roi',type=parse_roi,default=None,
                   help='Optional manual candidate region x1,y1,x2,y2 in RGB pixels. Skips YOLO')
    p.add_argument('--select-roi-live',action='store_true',
                   help='Press S in live view to freeze CURRENT RGB frame and select tabletop in same pixel grid. Skips YOLO.')
    p.add_argument('--max-rate',type=float,default=4.,help='Max processed frames/sec')
    p.add_argument('--max-age',type=float,default=.4)
    p.add_argument('--max-depth-gap',type=float,default=.015)
    p.add_argument('--depth-wait',type=float,default=.09,
                   help='Max wall-clock seconds to wait for matching aligned depth (not timestamp tolerance)')
    p.add_argument('--depth-scale',type=float,default=.001)
    p.add_argument('--stride',type=int,default=6)
    p.add_argument('--max-points',type=int,default=2400)
    p.add_argument('--rgb-topic',default='/camera/camera/color/image_raw')
    p.add_argument('--depth-topic',default='/camera/camera/aligned_depth_to_color/image_raw')
    p.add_argument('--info-topic',default='/camera/camera/aligned_depth_to_color/camera_info')
    p.add_argument('--output-topic',default='/restaurant/table_candidate_diagnostics')
    p.add_argument('--save-preview-every',type=float,default=10.)
    p.add_argument('--out',default='results/table_probe_01')
    p.add_argument('--view',action='store_true')
    a=p.parse_args(argv)
    if a.select_roi_live and (not a.ros or not a.view or a.roi is not None):
        p.error('--select-roi-live requires --ros --view and cannot be combined with --roi')
    if (a.seconds<=0 or a.imgsz<128 or not 0<a.conf<=1 or
        a.max_rate<=0 or a.max_age<=0 or a.max_depth_gap<=0 or not 0<=a.depth_wait<=.25 or
        a.depth_scale<=0 or a.stride<1 or a.max_points<30 or
        a.save_preview_every<0):
        p.error('Invalid numeric parameter')
    return a


def match_with_bounded_wait(cache, rgb_stamp, rgb_frame, width, height,
                            *, arrival_monotonic, max_age, tolerance_s, wait_s,
                            now_fn=time.monotonic, sleep_fn=time.sleep):
    """Allow a matching depth callback to arrive, but NEVER widen timestamp tolerance.

    The ROS executor must continue spinning while this worker waits. A distinct
    next-camera-frame timestamp is never accepted when outside tolerance_s.
    Returns (matched, reason, waited_seconds, rescued_from_mismatch).
    """
    start = now_fn()
    deadline = min(start + wait_s, arrival_monotonic + max_age)
    matched, reason = cache.match(rgb_stamp, rgb_frame, width, height,
                                  now=start, tolerance_s=tolerance_s,
                                  max_reception_age_s=max_age)
    needs_wait = matched is None and reason in ('NO_DEPTH_FRAMES','DEPTH_TIMESTAMP_MISMATCH')
    if not needs_wait or wait_s == 0:
        return matched, reason, 0., False
    while matched is None and reason in ('NO_DEPTH_FRAMES','DEPTH_TIMESTAMP_MISMATCH'):
        current = now_fn()
        if current >= deadline:
            break
        sleep_fn(min(0.005, deadline - current))
        matched, reason = cache.match(rgb_stamp, rgb_frame, width, height,
                                      now=now_fn(), tolerance_s=tolerance_s,
                                      max_reception_age_s=max_age)
    return matched, reason, max(0.,now_fn()-start), bool(matched is not None)


def validate_live_roi(rect, frame_shape, *, banner_height=62):
    """Use literal image pixels, NEVER GUI-window/display scaling or old previews.

    cv2.selectROI returns (x,y,width,height) in original supplied image pixels.
    This function converts them to x1,y1,x2,y2 without rescaling.
    """
    if len(frame_shape)<2 or len(rect)!=4:
        raise ValueError('BAD_ROI_SHAPE')
    h,w=frame_shape[:2]
    x,y,rw,rh=[int(v) for v in rect]
    if rw<8 or rh<8:
        raise ValueError('ROI_CANCELLED_OR_TOO_SMALL')
    if x<0 or y<banner_height or x+rw>w or y+rh>h:
        raise ValueError('ROI_OUTSIDE_IMAGE_OR_STATUS_BANNER')
    return (x,y,x+rw,y+rh)


class TableDetector:
    def __init__(self,args):
        self.args=args
        self.model=None
        self.table_ids=[]
        self.live_roi=None
        self.live_roi_shape=None
        self.live_roi_capture_stamp=None
        if args.roi is None and not args.select_roi_live:
            from ultralytics import YOLO
            self.model=YOLO(args.model)
            names=self.model.names
            if getattr(self.model,'task',None)!='detect':
                raise RuntimeError('Use a COCO DETECTION model such as yolo11n.pt, not pose/seg weights')
            self.table_ids=[int(k) for k,name in names.items()
                            if str(name).lower().strip() in ('dining table','dining_table')]
            if not self.table_ids:
                raise RuntimeError('The selected model does not have the COCO dining table class')
            print('Model:',args.model,'table class IDs:',self.table_ids,flush=True)
        else:
            print('MANUAL ROI MODE; no YOLO model loaded; user-selected image rectangle only',flush=True)

    def set_live_roi(self, rect, frame_shape, capture_stamp=None):
        if not self.args.select_roi_live:
            raise RuntimeError('LIVE_ROI_MODE_NOT_ENABLED')
        roi=validate_live_roi(rect,frame_shape)
        h,w=frame_shape[:2]
        self.live_roi_shape=(w,h)
        self.live_roi_capture_stamp=capture_stamp
        self.live_roi=roi
        return roi

    def detect(self,frame):
        if self.args.select_roi_live:
            if self.live_roi is None:
                return []
            if tuple(self.live_roi_shape)!=(frame.shape[1],frame.shape[0]):
                raise RuntimeError('CAMERA_RESOLUTION_CHANGED_AFTER_ROI_SELECTION')
            return [dict(bbox=list(self.live_roi),confidence=None,source='LIVE_SELECTED_ROI')]
        if self.args.roi is not None:
            return [dict(bbox=list(self.args.roi),confidence=None,source='MANUAL_ROI')]
        result=self.model.predict(frame,device=self.args.device,imgsz=self.args.imgsz,
                                  conf=self.args.conf,classes=self.table_ids,
                                  verbose=False)[0]
        if result.boxes is None:return []
        boxes=result.boxes.xyxy.cpu().numpy()
        confs=result.boxes.conf.cpu().numpy()
        return [dict(bbox=[float(x) for x in b],confidence=round(float(c),4),
                     source='PRETRAINED_DINING_TABLE_DETECTION')
                for b,c in zip(boxes,confs)]


def draw(frame, candidates, pairs, *, message='', frame_id=''):
    import cv2
    out=frame.copy()
    for i,item in enumerate(candidates):
        bbox=item['bbox_xyxy']
        x1,y1,x2,y2=[int(round(z)) for z in bbox]
        state='PLANE HYPOTHESIS' if item.get('plane_valid') else item.get('reason','NO DEPTH')
        color=(25,180,40) if item.get('plane_valid') else (0,175,255)
        cv2.rectangle(out,(x1,y1),(x2,y2),color,2)
        y=min(out.shape[0]-20,max(75,y1-8))
        cv2.putText(out,f'ROI{i} {state}'[:72],(max(3,x1),y),
                    cv2.FONT_HERSHEY_SIMPLEX,.5,color,2)
        if item.get('plane_xyz_camera_m'):
            xyz=item['plane_xyz_camera_m']
            cv2.putText(out,f'candidate XYZ={xyz} NOT NAV',
                        (max(3,x1),min(out.shape[0]-6,y+20)),
                        cv2.FONT_HERSHEY_SIMPLEX,.43,color,1)
    cv2.rectangle(out,(0,0),(out.shape[1],62),(0,0,0),-1)
    cv2.putText(out,f'V4a TABLE AUDIT | ROIs={len(candidates)} | depth={message}'[:110],
                (10,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(250,250,250),2)
    cv2.putText(out,'HORIZONTAL PLANE != VERIFIED TABLE / NO NAV OUTPUT',
                (10,48),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,190,255),2)
    return out


def image_mode(args):
    import cv2
    out=Path(args.out).expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    frame=cv2.imread(str(Path(args.image).expanduser()))
    if frame is None:raise RuntimeError('Cannot open image: '+str(args.image))
    detector=TableDetector(args)
    raw=detector.detect(frame)
    items=[{'bbox_xyxy':[round(float(x),1) for x in d['bbox']],
            'model_confidence':d['confidence'],'roi_source':d['source'],
            'plane_valid':False,'reason':'NO_ALIGNED_DEPTH_IN_IMAGE_MODE',
            'table_verified':False,'navigation_ready':False,'placement_ready':False}
           for d in raw]
    cv2.imwrite(str(out/'annotated.jpg'),draw(frame,items,0,message='2D ONLY'))
    (out/'table_summary.json').write_text(json.dumps({'mode':'image_2d_only',
          'detected_table_rois':len(items),'candidates':items,'navigation_ready':False},indent=2))
    print(json.dumps({'detected_table_rois':len(items),'candidates':items},indent=2))
    print('Annotated:',out/'annotated.jpg')


def live_mode(args):
    import cv2
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image,CameraInfo
    from std_msgs.msg import String

    out=Path(args.out).expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    snapshots=out/'previews';snapshots.mkdir(exist_ok=True)
    if (out/'table_observations.jsonl').exists():
        raise RuntimeError('Output folder already contains a previous test. Choose a NEW --out.')
    detector=TableDetector(args)
    cache=AlignedDepthCache(capacity=18)
    frames=queue.Queue(maxsize=1)
    preview=queue.Queue(maxsize=1) if args.view else None
    stop=threading.Event()
    stats=Counter();reasons=Counter();latencies=[]
    clock=time.monotonic()
    last_processed=[float('-inf')]
    last_saved=[float('-inf')]
    first_frame_stamp=[None]
    recent_payload=[None]
    log=(out/'table_observations.jsonl').open('w',buffering=1)

    class Node4(Node):
        def __init__(self):
            super().__init__('restaurant_v4a_table_audit_read_only')
            self.pub=self.create_publisher(String,args.output_topic,10)
            self.create_subscription(Image,args.rgb_topic,self.on_rgb,qos_profile_sensor_data)
            self.create_subscription(Image,args.depth_topic,self.on_depth,qos_profile_sensor_data)
            self.create_subscription(CameraInfo,args.info_topic,self.on_info,qos_profile_sensor_data)
            self.last_stamp=None
        def on_rgb(self,msg):
            t=stamp_s(msg)
            if not math.isfinite(t) or t<=0 or (self.last_stamp is not None and t<=self.last_stamp):
                stats['rgb_bad_stamp']+=1;return
            self.last_stamp=t
            stats['rgb_received']+=1
            item=(msg,t,time.monotonic(),str(msg.header.frame_id))
            if frames.full():
                try:frames.get_nowait();stats['latest_rgb_replaced']+=1
                except queue.Empty:pass
            try:frames.put_nowait(item)
            except queue.Full:stats['latest_rgb_replaced']+=1
        def on_depth(self,msg):
            if cache.add_depth(msg):stats['depth_received']+=1
            else:stats['depth_duplicate_or_bad_stamp']+=1
        def on_info(self,msg):
            cache.set_info(msg);stats['camera_info_received']+=1

    rclpy.init()
    node=Node4()
    last_health=[time.monotonic()]
    def worker():
        while not stop.is_set():
            try:rgb,t,arrival,frame_id=frames.get(timeout=.12)
            except queue.Empty:continue
            now=time.monotonic()
            if now-last_processed[0]<1.0/args.max_rate:
                stats['rate_limited']+=1;continue
            last_processed[0]=now
            if now-arrival>args.max_age:
                stats['stale_before_inference']+=1;continue
            try:
                frame=image_to_bgr(rgb)
                if args.select_roi_live and detector.live_roi is None:
                    stats['frames_awaiting_live_roi_selection']+=1
                    if preview is not None:
                        shown=frame.copy()
                        cv2.rectangle(shown,(0,0),(shown.shape[1],62),(0,0,0),-1)
                        cv2.putText(shown,'LIVE RGB: PRESS S TO FREEZE + SELECT TABLETOP',
                                    (8,26),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
                        cv2.putText(shown,'Keep camera STILL after selection; NO NAV',
                                    (8,50),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,210,255),1)
                        if preview.full():
                            try:preview.get_nowait()
                            except queue.Empty:pass
                        try:preview.put_nowait((shown,time.monotonic(),t))
                        except queue.Full:pass
                    continue
                start=time.monotonic()
                dets=detector.detect(frame)
                elapsed=(time.monotonic()-start)*1000
                latencies.append(elapsed)
                if time.monotonic()-arrival>args.max_age:
                    stats['stale_after_inference']+=1;continue
                matched,reason,waited,rescued=match_with_bounded_wait(
                    cache,t,frame_id,frame.shape[1],frame.shape[0],
                    arrival_monotonic=arrival,max_age=args.max_age,
                    tolerance_s=args.max_depth_gap,wait_s=args.depth_wait)
                if waited>0:
                    stats['depth_wait_attempts']+=1
                    if rescued:stats['depth_wait_rescues']+=1
                    else:stats['depth_wait_unresolved']+=1
                depth_m=None
                if matched is not None:
                    try:
                        depth_m=decode_depth_m(matched.depth_msg,args.depth_scale)
                        stats['paired_rgbd']+=1
                    except (ValueError,TypeError) as exc:
                        reason='DEPTH_DECODING_ERROR_'+type(exc).__name__
                        matched=None
                if matched is None:
                    reasons[reason]+=1
                items=[]
                for d in dets:
                    box=d['bbox']
                    if matched is not None:
                        item=analyze_roi(depth_m,matched.info_msg,frame_id,box,
                                         manual=(args.roi is not None or args.select_roi_live),
                                         stride=args.stride,max_points=args.max_points)
                    else:
                        item={'bbox_xyxy':[round(float(v),1) for v in box],
                              'plane_valid':False,'reason':reason,
                              'plane_xyz_camera_m':None,'normal_camera':None,
                              'table_verified':False,'navigation_ready':False,
                              'placement_ready':False}
                    item['model_confidence']=d['confidence']
                    items.append(item)
                    if not item.get('plane_valid'):reasons[item['reason']]+=1
                # Ensure no stale geometry is emitted after a slow depth calculation.
                if time.monotonic()-arrival>args.max_age:
                    stats['stale_after_geometry']+=1
                    for item in items:
                        item.update({'plane_valid':False,'plane_xyz_camera_m':None,
                                     'normal_camera':None,'reason':'STALE_AFTER_GEOMETRY'})
                for item in items:
                    if item.get('plane_valid'):stats['horizontal_plane_hypotheses']+=1
                if first_frame_stamp[0] is None:first_frame_stamp[0]=t
                payload={'schema':'restaurant_v4a_table_audit',
                         'capture_stamp_s':round(t,6),'elapsed_s':round(t-first_frame_stamp[0],3),
                         'frame_id':frame_id,'rgb_depth_pair_valid':matched is not None,
                         'depth_pair_reason':reason if matched is None else 'OK',
                         'candidates':items,'camera_frame_only':True,
                         'table_verified':False,'navigation_ready':False,
                         'placement_ready':False}
                log.write(json.dumps(payload,allow_nan=False)+'\n')
                stats['frames_processed']+=1
                stats['table_rois_detected']+=len(items)
                if not items:stats['frames_no_table_roi']+=1
                recent_payload[0]=payload
                if stats['frames_processed']%2==0:
                    node.pub.publish(String(data=json.dumps(payload,allow_nan=False)))
                if args.view or args.save_preview_every:
                    shown=draw(frame,items,matched,message=reason if matched is None else 'PAIRED',frame_id=frame_id)
                    current=time.monotonic()
                    if args.save_preview_every and current-last_saved[0]>=args.save_preview_every:
                        stamp=int((current-clock)*10)
                        cv2.imwrite(str(snapshots/f'frame_{stamp:05d}.jpg'),shown)
                        last_saved[0]=current
                        stats['preview_snapshots_saved']+=1
                    if preview is not None:
                        if preview.full():
                            try:preview.get_nowait()
                            except queue.Empty:pass
                        try:preview.put_nowait((shown,current,t))
                        except queue.Full:pass
                if time.monotonic()-last_health[0]>=5:
                    last_health[0]=time.monotonic()
                    print('HEALTH',f"RGB={stats['rgb_received']}",
                          f"processed={stats['frames_processed']}",
                          f"detected_ROIs={stats['table_rois_detected']}",
                          f"horizontal_plane_hypotheses={stats['horizontal_plane_hypotheses']}",
                          f"last_reason={reason}",f"model_ms={elapsed:.1f}",flush=True)
            except Exception as ex:
                stats['frame_errors']+=1
                print('FRAME ERROR',type(ex).__name__,str(ex),flush=True)
                if stats['frame_errors']>=10:
                    stop.set();print('Stopping after 10 frame errors',flush=True)
    thread=threading.Thread(target=worker,daemon=False,name='table_v4a_worker')
    thread.start()
    print('V4a independent TABLE CANDIDATE AUDIT',flush=True)
    print('Input:',args.rgb_topic,'+',args.depth_topic,'+',args.info_topic,flush=True)
    print('Output:',args.output_topic,'JSON diagnostics only; never nav targets',flush=True)
    print('Do NOT run v3 simultaneously on a CPU-only laptop. Press q or Ctrl+C.',flush=True)
    if args.select_roi_live: print('Press S to freeze live RGB and select ROI; evaluation starts AFTER selection.',flush=True)
    print(f'Depth pairing: maximum header gap={args.max_depth_gap*1000:.0f}ms; waits up to {args.depth_wait*1000:.0f}ms for late arrival; no cross-frame substitution',flush=True)
    try:
        start=None if args.select_roi_live else time.monotonic();last_preview=None;last_preview_at=0.;last_preview_capture_stamp=None
        while rclpy.ok() and not stop.is_set():
            rclpy.spin_once(node,timeout_sec=.025)
            if args.view:
                try:last_preview,last_preview_at,last_preview_capture_stamp=preview.get_nowait()
                except queue.Empty:pass
                if last_preview is not None:
                    shown=last_preview.copy()
                    if time.monotonic()-last_preview_at>args.max_age:
                        cv2.putText(shown,'STALE PREVIEW', (12,98),
                                    cv2.FONT_HERSHEY_SIMPLEX,.9,(0,0,255),3)
                    cv2.imshow('V4a Table candidates - NO NAV',shown)
                    key=cv2.waitKey(1)&255
                    if key==ord('q'):
                        break
                    if key==ord('s') and args.select_roi_live and detector.live_roi is None:
                        if time.monotonic()-last_preview_at>args.max_age:
                            print('ROI SELECTION REFUSED: preview is stale; wait for fresh frame.',flush=True)
                        else:
                            # The selection image has EXACTLY the raw RGB frame shape.
                            # This freezes the currently displayed image; no prior
                            # saved screenshot or inferred coordinate scaling is used.
                            frozen=last_preview.copy()
                            try:
                                chosen=cv2.selectROI('FROZEN LIVE FRAME: select tabletop, ENTER=accept',
                                                    frozen,showCrosshair=True,fromCenter=False)
                                roi=detector.set_live_roi(chosen,frozen.shape,last_preview_capture_stamp)
                            except ValueError as e:
                                print('ROI NOT ACCEPTED:',str(e),flush=True)
                            finally:
                                try:cv2.destroyWindow('FROZEN LIVE FRAME: select tabletop, ENTER=accept')
                                except cv2.error:pass
                            if detector.live_roi is not None:
                                h,w=frozen.shape[:2]
                                metadata={'schema':'restaurant_v4a2_live_roi',
                                          'roi_xyxy_rgb_pixels':list(detector.live_roi),
                                          'selection_rgb_width':w,'selection_rgb_height':h,
                                          'coordinate_system':'raw_RGB_image_pixels_no_resize',
                                          'source_capture_stamp_s':last_preview_capture_stamp,
                                          'selected_from_current_live_preview':True,
                                          'camera_must_remain_fixed':True,
                                          'not_a_verified_table':True}
                                (out/'selected_roi.json').write_text(json.dumps(metadata,indent=2))
                                x1,y1,x2,y2=detector.live_roi
                                cv2.rectangle(frozen,(x1,y1),(x2,y2),(0,255,255),2)
                                cv2.imwrite(str(out/'selected_roi_visual_check.jpg'),frozen)
                                # Ignore any RGB captured during the GUI pause.
                                while not frames.empty():
                                    try:frames.get_nowait()
                                    except queue.Empty:break
                                start=time.monotonic()
                                print('LIVE ROI SELECTED:',roi,'from RGB',f'{w}x{h}',flush=True)
                                print('ROI verification image:',out/'selected_roi_visual_check.jpg',flush=True)
                                print('Camera must remain fixed. Starting evaluation now.',flush=True)
            if start is not None and time.monotonic()-start>=args.seconds:break
    except KeyboardInterrupt:pass
    finally:
        stop.set();thread.join();log.close()
        if args.view:
            try:cv2.destroyAllWindows()
            except cv2.error:pass
        node.destroy_node();rclpy.shutdown()
        summary={'schema':'restaurant_v4a_table_summary',
                 'mode':'live_selected_roi' if args.select_roi_live else ('manual_roi' if args.roi is not None else 'pretrained_yolo_dining_table'),
                 'model':None if (args.roi is not None or args.select_roi_live) else args.model,
                 'input_topics':[args.rgb_topic,args.depth_topic,args.info_topic],
                 'output_topic':args.output_topic,'max_rate_hz':args.max_rate,
                 'stats':dict(stats),'reasons':dict(reasons),
                 'mean_model_ms':round(statistics.mean(latencies),2) if latencies else None,
                 'p95_model_ms':round(sorted(latencies)[int((len(latencies)-1)*.95)],2) if latencies else None,
                 'last_observation':recent_payload[0],
                 'selected_roi_rgb_pixels':list(detector.live_roi) if args.select_roi_live and detector.live_roi is not None else None,
                 'selected_roi_frame_size':list(detector.live_roi_shape) if detector.live_roi_shape else None,
                 'horizontal_plane_is_not_verified_table':True,
                 'camera_frame_only':True,'table_verified':False,
                 'navigation_ready':False,'placement_ready':False}
        (out/'table_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
        print('FINAL SUMMARY:\n'+json.dumps(summary,indent=2,allow_nan=False),flush=True)

if __name__=='__main__':
    args=get_args()
    if args.image:image_mode(args)
    else:live_mode(args)
