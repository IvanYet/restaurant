#!/usr/bin/env python3
"""Restaurant v7A.1 instrumented support-surface audit (read-only ROS2 Humble).

TWO MODES: calibrate-floor (with measured camera-to-floor height) and detect.
Requires stationary camera and visible floor; cannot classify table semantics or safely move arm.
"""
from __future__ import annotations
import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path
import time
import cv2
import numpy as np
from geometry_v7a import (Intrinsics,optical_xyz,floor_candidate,
    calibrated_floor_reference,validate_floor_ref,analyze,FixedCameraTemporalGate)


def arguments(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ros',action='store_true',required=True)
    ap.add_argument('--mode',choices=['calibrate-floor','detect'],required=True)
    ap.add_argument('--camera-height-m',type=float,help='Required calibration: measure optical center vertically above floor')
    ap.add_argument('--floor-reference',default='config/floor_reference_v7a.json')
    ap.add_argument('--seconds',type=float,default=45.)
    ap.add_argument('--max-rate',type=float,default=1.5)
    ap.add_argument('--stride',type=int,default=4)
    ap.add_argument('--height-min',type=float,default=.58)
    ap.add_argument('--height-max',type=float,default=1.15)
    ap.add_argument('--min-clearance-m',type=float,default=.105)
    ap.add_argument('--out',default='results/tabletop_v7a_01')
    ap.add_argument('--view',action='store_true',help='Optional OpenCV preview (q closes view only)')
    ap.add_argument('--depth-scale',type=float,default=.001)
    ap.add_argument('--save-debug-depth',type=int,default=0,
                    help='Save up to 5 timestamped depth frames, without RGB, for offline replay')
    ap.add_argument('--depth-topic',default='/camera/camera/aligned_depth_to_color/image_raw')
    ap.add_argument('--info-topic',default='/camera/camera/aligned_depth_to_color/camera_info')
    ap.add_argument('--rgb-topic',default='/camera/camera/color/image_raw')
    ap.add_argument('--diagnostic-topic',default='/restaurant/tabletop_v7a/diagnostic')
    a=ap.parse_args(argv)
    if not (a.seconds>0 and .1<a.max_rate<=5 and 2<=a.stride<=10 and
            .45<=a.height_min<a.height_max<=1.6 and
            .05<=a.min_clearance_m<=.30 and 0<a.depth_scale<=.01 and 0<=a.save_debug_depth<=5):
        ap.error('Invalid numeric argument')
    if a.mode=='calibrate-floor' and (a.camera_height_m is None or not .45<=a.camera_height_m<=2.5):
        ap.error('--camera-height-m between 0.45 and 2.5 is mandatory in calibrate-floor mode')
    if a.mode=='detect' and a.camera_height_m is not None:
        ap.error('Camera height is read from the existing floor reference in detect mode')
    return a


def stamp_s(msg):
    return float(msg.header.stamp.sec)+float(msg.header.stamp.nanosec)*1e-9


def depth_to_m(msg,scale):
    enc=str(msg.encoding).upper()
    if enc not in ('16UC1','32FC1'):raise ValueError('DEPTH_MUST_BE_METRIC_16UC1_OR_32FC1')
    bpp=2 if enc=='16UC1' else 4
    w,h,step=int(msg.width),int(msg.height),int(msg.step)
    if w<1 or h<1 or step<w*bpp or step%bpp or len(msg.data)<step*h:
        raise ValueError('INVALID_DEPTH_IMAGE_BUFFER')
    endian='>' if msg.is_bigendian else '<'
    dt=np.dtype(endian+('u2' if bpp==2 else 'f4'))
    raw=np.ndarray((h,w),dtype=dt,buffer=msg.data,strides=(step,bpp))
    depth=raw.astype(np.float32)
    if enc=='16UC1':depth *= scale
    depth[(~np.isfinite(depth)) | (depth<=0)]=np.nan
    return depth


def rgb_to_bgr(msg):
    enc=str(msg.encoding).lower();w,h,step=int(msg.width),int(msg.height),int(msg.step)
    if enc not in ('rgb8','bgr8') or step<w*3 or len(msg.data)<h*step:
        raise ValueError('UNSUPPORTED_RGB_IMAGE')
    arr=np.ndarray((h,w,3),dtype=np.uint8,buffer=msg.data,strides=(step,3,1))
    return cv2.cvtColor(arr,cv2.COLOR_RGB2BGR) if enc=='rgb8' else arr.copy()


def intrinsics_from_info(info,depth_msg):
    w,h=int(depth_msg.width),int(depth_msg.height)
    if (int(info.width)!=w or int(info.height)!=h or
            str(info.header.frame_id)!=str(depth_msg.header.frame_id)):
        raise ValueError('DEPTH_CAMERAINFO_FRAME_SIZE_MISMATCH')
    if len(info.k)!=9 or str(depth_msg.header.frame_id)=='':
        raise ValueError('BAD_CAMERA_INFO')
    # An already aligned/rectified depth-to-color image must use the corresponding
    # calibrated optical model. This script does not perform image rectification.
    k=Intrinsics(w,h,float(info.k[0]),float(info.k[4]),
                 float(info.k[2]),float(info.k[5]),str(depth_msg.header.frame_id))
    return k.validate()


def annotation_image(rgb,depth,k,diag,normal,d,stride=4):
    if rgb is None:
        z=np.nan_to_num(depth,nan=0,posinf=0,neginf=0)
        img=cv2.applyColorMap((np.clip(z/4,0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO)
    else:img=rgb.copy()
    xyz,ids,shape=optical_xyz(depth,k,stride)
    dist=xyz@normal+d
    floor=np.flatnonzero(np.abs(dist)<.03)[::18]
    candidates=diag.get('surface_candidates',[])
    elevated=np.flatnonzero((dist>.58)&(dist<1.15))[::8]
    for idx in elevated:
        y,x=np.unravel_index(ids[idx],shape)
        cv2.circle(img,(x*stride,y*stride),1,(0,150,255),-1)
    for idx in floor:
        y,x=np.unravel_index(ids[idx],shape)
        cv2.circle(img,(x*stride,y*stride),1,(200,90,20),-1)
    if candidates:
        # Green pixels are ACTUAL measured plane supporters, not an invented ROI.
        for candidate in candidates:
            p=np.asarray(candidate['point_camera_m'],dtype=float)
            n=np.asarray(candidate['surface_normal_camera'],dtype=float)
            predicted_d=-float(p@n)
            close_to_plane=np.abs(xyz@n+predicted_d)<.018
            desired_height=float(candidate['height_above_floor_m'])
            same_height=np.abs(dist-desired_height)<.025
            x1,y1,x2,y2=candidate['observed_image_bbox_xyxy']
            selected=np.flatnonzero(close_to_plane & same_height)
            for idx in selected[::max(1,len(selected)//350)]:
                yy,xx=np.unravel_index(ids[idx],shape)
                px,py=xx*stride,yy*stride
                if x1<=px<x2 and y1<=py<y2:
                    cv2.circle(img,(px,py),1,(20,230,40),-1)
        all_boxes=[tuple(c['observed_image_bbox_xyxy']) for c in candidates]
        for box in all_boxes:
            x1,y1,x2,y2=box;cv2.rectangle(img,(x1,y1),(x2,y2),(30,255,80),2)
        for c in candidates:
            p=np.asarray(c['point_camera_m'],dtype=float)
            if p[2]>.01:
                x=int(round(k.fx*p[0]/p[2]+k.cx));y=int(round(k.fy*p[1]/p[2]+k.cy))
                cv2.drawMarker(img,(x,y),(0,255,255),cv2.MARKER_CROSS,18,2)
    # No manual ROIs, and visible diagnostics are evidence rather than a robot target.
    cv2.rectangle(img,(0,0),(img.shape[1],111),(18,18,18),-1)
    font=cv2.FONT_HERSHEY_SIMPLEX
    for line,s in enumerate(('v7A | READ-ONLY | NO ARM/NAV',
            diag.get('status','')+' / '+diag.get('reason',''),
            'Amber: elevated samples; cyan: floor; green: plane; yellow: point',
            'elevated='+str(diag.get('geometry_debug',{}).get('elevated_samples','?'))+
            ' | max connected plane pts='+str(diag.get('geometry_debug',{}).get('largest_component_points','?')))):
        cv2.putText(img,s[:100],(8,22+line*24),font,.46,(240,240,240),1,cv2.LINE_AA)
    return img


def main(argv=None):
    a=arguments(argv)
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image,CameraInfo
    from std_msgs.msg import String

    out=Path(a.out).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Refusing to overwrite existing run: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    (out/'overlays').mkdir(exist_ok=True)
    (out/'debug_depth').mkdir(exist_ok=True)
    log=(out/'diagnostics.jsonl').open('w',encoding='utf8',buffering=1)
    stats=Counter()
    cal=[];floor_ref=None;last_output=None
    cal_written=False;last_cal=None;last_seen=0.;last_saved=0.
    gate=FixedCameraTemporalGate(needed=5)
    if a.mode=='detect':
        floor_path=Path(a.floor_reference).expanduser()
        if not floor_path.is_file():raise SystemExit('Missing floor reference: '+str(floor_path))
        floor_ref=json.loads(floor_path.read_text(encoding='utf8'))
        (out/'floor_reference_copy.json').write_text(json.dumps(floor_ref,indent=2)+'\n',encoding='utf8')

    class NodeV7A(Node):
        def __init__(self):
            super().__init__('restaurant_tabletop_v7a_read_only')
            self.depth=None;self.depth_time=0.;self.info_msg=None;self.info_time=0.
            self.rgbs=deque(maxlen=20);self.last_rgb_time=0.
            self.publisher=self.create_publisher(String,a.diagnostic_topic,10)
            self.create_subscription(Image,a.depth_topic,self.receive_depth,qos_profile_sensor_data)
            self.create_subscription(Image,a.rgb_topic,self.receive_rgb,qos_profile_sensor_data)
            self.create_subscription(CameraInfo,a.info_topic,self.receive_info,qos_profile_sensor_data)
        def receive_depth(self,msg):
            if stamp_s(msg)>0:
                self.depth=msg;self.depth_time=time.monotonic()
                stats['depth_received']+=1
        def receive_info(self,msg):
            self.info_msg=msg;self.info_time=time.monotonic();stats['info_received']+=1
        def receive_rgb(self,msg):
            if stamp_s(msg)>0:self.rgbs.append(msg);stats['rgb_received']+=1
        def rgb_match(self,stamp,k):
            if not self.rgbs:return None
            best=min(self.rgbs,key=lambda m:abs(stamp_s(m)-stamp))
            gap=abs(stamp_s(best)-stamp)
            if gap>.015 or best.width!=k.width or best.height!=k.height or best.header.frame_id!=k.frame_id:
                stats['rgb_unmatched_to_depth']+=1;return None
            try:return rgb_to_bgr(best)
            except ValueError:stats['rgb_invalid']+=1;return None

    rclpy.init()
    node=NodeV7A();start=time.monotonic();processed_stamp=-1.;last_process=0.;stop=False
    print('V7A',a.mode,'READ ONLY. No YOLO, no identity, no automatic TABLE identity.',flush=True)
    print('Keep D455 completely stationary; floor must remain visible. Ctrl+C to finish.',flush=True)
    if a.mode=='calibrate-floor':
        print('Measured optical-center height above floor:',a.camera_height_m,'m',flush=True)
    try:
        while rclpy.ok() and not stop and time.monotonic()-start<a.seconds:
            rclpy.spin_once(node,timeout_sec=.035)
            now=time.monotonic()
            if now-last_process<1/a.max_rate:continue
            if node.depth is None or node.info_msg is None:continue
            depmsg=node.depth;stamp=stamp_s(depmsg)
            if stamp<=processed_stamp:continue
            processed_stamp=stamp;last_process=now
            if now-node.depth_time>.40 or now-node.info_time>3.0:
                stats['stale_data_rejected']+=1;continue
            try:
                k=intrinsics_from_info(node.info_msg,depmsg)
                depth=depth_to_m(depmsg,a.depth_scale)
                if floor_ref is not None:validate_floor_ref(floor_ref,k)
            except (ValueError,TypeError,KeyError) as ex:
                stats['invalid_camera_data']+=1
                print('REJECTED camera/calibration:',str(ex),flush=True)
                continue
            rgb=node.rgb_match(stamp,k)
            if a.mode=='calibrate-floor':
                xyz,_,_=optical_xyz(depth,k,a.stride)
                floor=floor_candidate(xyz,k,a.camera_height_m,min_inliers=160)
                if floor is None:
                    stats['floor_calibration_frame_rejected']+=1
                    print('FLOOR NOT FOUND: show more real floor; verify camera height and keep D455 fixed.',flush=True)
                    continue
                if last_cal is not None and (np.linalg.norm(floor.normal-last_cal.normal)>.075
                                             or abs(floor.offset-last_cal.offset)>.035):
                    cal=[];stats['unstable_calibration_reset']+=1
                last_cal=floor;cal.append(floor)
                stats['floor_calibration_frame_accepted']+=1
                print(f'FLOOR {len(cal)}/8 d={floor.offset:.3f} m rms={floor.rms_m:.4f}',flush=True)
                if len(cal)>=8:
                    try:ref=calibrated_floor_reference(cal,k,a.camera_height_m)
                    except ValueError as exc:
                        print('FLOOR REJECTED:',str(exc),flush=True);cal=[];continue
                    path=Path(a.floor_reference).expanduser().resolve()
                    if path.exists():raise SystemExit('Refusing to overwrite floor reference: '+str(path))
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_text(json.dumps(ref,indent=2)+'\n',encoding='utf8')
                    floor_ref=ref;cal_written=True
                    (out/'floor_reference_copy.json').write_text(json.dumps(ref,indent=2)+'\n',encoding='utf8')
                    cal_diag={'status':'FLOOR_CALIBRATED','reason':'HEIGHT_AND_PLANE_STABLE',
                              'surface_candidates':[]}
                    frame=annotation_image(rgb,depth,k,cal_diag,np.asarray(ref['normal_camera']),ref['offset_m'],a.stride)
                    cv2.imwrite(str(out/'overlays'/'floor_calibration_evidence.jpg'),frame)
                    print('CALIBRATION SAVED:',path,flush=True)
                    stop=True
            else:
                try:
                    diag=analyze(depth,k,floor_ref,stride=a.stride,
                                 min_height_m=a.height_min,max_height_m=a.height_max,
                                 min_clearance_m=a.min_clearance_m)
                    diag['capture_stamp_s']=round(stamp,6)
                    diag['matching_rgb_frame_available']=rgb is not None
                    diag['floor_reference_file']=str(Path(a.floor_reference).expanduser().resolve())
                    diag['stable_visible_geometry_fixed_camera_only']=gate.update(diag)
                    diag['visual_evidence_only_not_a_placement_command']=True
                    if diag['stable_visible_geometry_fixed_camera_only']:
                        diag['status']='STABLE_GEOMETRIC_CANDIDATE_UNVERIFIED'
                    stats[diag['reason']]+=1;stats['processed']+=1
                    node.publisher.publish(String(data=json.dumps(diag,allow_nan=False)))
                    log.write(json.dumps(diag,allow_nan=False)+'\n')
                    last_output=diag
                    if stats['processed']<=a.save_debug_depth:
                        np.savez_compressed(str(out/'debug_depth'/f'depth_{stats["processed"]:05d}.npz'),
                            depth_m=depth,k_width=k.width,k_height=k.height,fx=k.fx,fy=k.fy,
                            cx=k.cx,cy=k.cy,frame_id=k.frame_id,capture_stamp_s=stamp)
                    if now-last_saved>5:
                        frame=annotation_image(rgb,depth,k,diag,np.asarray(floor_ref['normal_camera']),floor_ref['offset_m'],a.stride)
                        cv2.imwrite(str(out/'overlays'/f'frame_{stats["processed"]:05d}.jpg'),frame)
                        last_saved=now;stats['overlays_saved']+=1
                    if a.view:
                        frame=annotation_image(rgb,depth,k,diag,np.asarray(floor_ref['normal_camera']),floor_ref['offset_m'],a.stride)
                        cv2.imshow('Restaurant tabletop v7A - diagnostic only',frame)
                        if cv2.waitKey(1)&0xff==ord('q'):a.view=False;cv2.destroyAllWindows()
                    dbg=diag.get('geometry_debug',{})
                    print(f'DETECT {diag["status"]} reason={diag["reason"]} surfaces={len(diag["surface_candidates"])} floor={diag["visible_floor_confirmed"]} elevated={dbg.get("elevated_samples","?")} fits={dbg.get("fit_successes",0)} largest_cc={dbg.get("largest_component_points",0)} rejects={dbg.get("rejection_counts",{})}',flush=True)
                except (ValueError,TypeError,KeyError,cv2.error) as ex:
                    stats['geometry_error']+=1
                    print('GEOMETRY ERROR:',type(ex).__name__,str(ex),flush=True)
    except (KeyboardInterrupt,ExternalShutdownException):
        print('ROS stopped - saving the audit',flush=True)
    finally:
        summary=dict(schema='restaurant_v7a_summary',mode=a.mode,
                     stats=dict(stats),calibration_written=cal_written,
                     floor_reference=str(Path(a.floor_reference).expanduser().resolve()),
                     last_status=last_output['status'] if last_output else None,
                     no_yolo=True,automatic_table_recognition=False,
                     navigation_ready=False,placement_ready=False,
                     ros_diagnostic_topic=a.diagnostic_topic,read_only=True)
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
        log.close()
        if a.view:cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()   # safe if ROS already shut down on Ctrl+C
        print('V7A SAVED:',out/'summary.json',flush=True)


if __name__=='__main__':main()
