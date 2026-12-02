#!/usr/bin/env python3
"""Read-only v7A.3 D455 tabletop free-region assessment. No navigation or arm commands."""
from __future__ import annotations
import argparse
from collections import Counter,deque
import json
from pathlib import Path
import time
import cv2
import numpy as np
from geometry_v7a import Intrinsics,optical_xyz,validate_floor_ref
from restaurant_tabletop_v7a import stamp_s,depth_to_m,rgb_to_bgr,intrinsics_from_info
from placement_v7a3 import PlacementParams,analyze_placement,PlacementContinuityTracker


def parse_args(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ros',action='store_true',required=True)
    ap.add_argument('--floor-reference',required=True)
    ap.add_argument('--seconds',type=float,default=40)
    ap.add_argument('--max-rate',type=float,default=1.0)
    ap.add_argument('--out',default='results/empty_table_01')
    ap.add_argument('--view',action='store_true')
    ap.add_argument('--save-debug-depth',type=int,default=3)
    ap.add_argument('--stable-frames',type=int,default=4)
    ap.add_argument('--max-lock-step-m',type=float,default=.06)
    ap.add_argument('--object-radius-m',type=float,default=.045)
    ap.add_argument('--edge-margin-m',type=float,default=.055)
    ap.add_argument('--obstacle-margin-m',type=float,default=.065)
    ap.add_argument('--height-min',type=float,default=.58)
    ap.add_argument('--height-max',type=float,default=1.15)
    ap.add_argument('--depth-scale',type=float,default=.001)
    ap.add_argument('--depth-topic',default='/camera/camera/aligned_depth_to_color/image_raw')
    ap.add_argument('--info-topic',default='/camera/camera/aligned_depth_to_color/camera_info')
    ap.add_argument('--rgb-topic',default='/camera/camera/color/image_raw')
    ap.add_argument('--diagnostic-topic',default='/restaurant/tabletop_v7a2/diagnostic')
    a=ap.parse_args(argv)
    if not (0<a.seconds<=600 and .15<=a.max_rate<=4 and 0<=a.save_debug_depth<=12 and
            .4<=a.height_min<a.height_max<=1.8 and 0<a.depth_scale<=.01 and
            2<=a.stable_frames<=30 and .02<=a.max_lock_step_m<=.15):
        ap.error('Invalid numeric arguments')
    PlacementParams(object_radius_m=a.object_radius_m,
                    edge_margin_m=a.edge_margin_m,
                    obstacle_margin_m=a.obstacle_margin_m).validate()
    return a


def draw_overlay(bgr,depth,k,diag,ref,params):
    if bgr is None:
        image=cv2.applyColorMap((np.clip(np.nan_to_num(depth,nan=0)/3.,0,1)*255).astype('uint8'),cv2.COLORMAP_TURBO)
    else:image=bgr.copy()
    surfaces=diag.get('surface_assessments',[])
    for a in surfaces:
        box=a.get('observed_image_bbox_xyxy')
        if box:
            col=(30,220,50) if a.get('status')=='FREE_PATCH_CANDIDATE_UNVERIFIED' else (0,150,240)
            x0,y0,x1,y1=box;cv2.rectangle(image,(x0,y0),(x1,y1),col,2)
    # Red points mean depth-foreground evidence, not confirmed bottle recognition.
    primary=diag.get('primary_candidate')
    if primary:
        xyz,idx,shape=optical_xyz(depth,k,params.stride)
        p=np.array(primary['source_plane_point_camera_m']);n=np.array(primary['source_surface_normal_camera'])
        height=(xyz-p)@n
        rr,cc=np.unravel_index(idx,shape)
        box=primary.get('observed_image_bbox_xyxy')
        if box:
            mask=(height>=params.foreground_min_height_m)&(height<=params.foreground_max_height_m)&\
                 (cc*params.stride>=box[0])&(cc*params.stride<=box[2])&\
                 (rr*params.stride>=box[1])&(rr*params.stride<=box[3])
            pts=np.flatnonzero(mask)
            for j in pts[::max(1,len(pts)//350)]:
                cv2.circle(image,(int(cc[j]*params.stride),int(rr[j]*params.stride)),2,(0,0,230),-1)
        xy=primary.get('candidate_pixel_xy')
        if xy:cv2.drawMarker(image,tuple(xy),(20,240,240),cv2.MARKER_CROSS,22,2)
    cv2.rectangle(image,(0,0),(image.shape[1],106),(15,15,15),-1)
    lines=['v7A.3  |  READ ONLY / NO ARM / NO NAV',
           diag['status']+' | '+diag['reason'],
           'Green=visible support   Red=foreground   Yellow=VISION-only point',
           'State='+diag.get('selection_state','?')+' / verified_frames='+str(diag.get('consecutive_verified_frames',0))]
    for i,line in enumerate(lines):
        cv2.putText(image,line[:95],(8,22+i*25),cv2.FONT_HERSHEY_SIMPLEX,.45,(240,240,240),1,cv2.LINE_AA)
    return image


def main(argv=None):
    a=parse_args(argv)
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image,CameraInfo
    from std_msgs.msg import String
    out=Path(a.out).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Refusing to overwrite existing run '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    (out/'overlays').mkdir(exist_ok=True)
    (out/'debug_depth').mkdir(exist_ok=True)
    floor_ref_path=Path(a.floor_reference).expanduser().resolve()
    if not floor_ref_path.is_file():raise SystemExit('Floor calibration missing: '+str(floor_ref_path))
    floor_ref=json.loads(floor_ref_path.read_text())
    (out/'floor_reference_copy.json').write_text(json.dumps(floor_ref,indent=2)+'\n')
    log=(out/'diagnostics.jsonl').open('w',buffering=1)
    stats=Counter();params=PlacementParams(object_radius_m=a.object_radius_m,
                                        edge_margin_m=a.edge_margin_m,
                                        obstacle_margin_m=a.obstacle_margin_m).validate()
    gate=PlacementContinuityTracker(required_frames=a.stable_frames,max_step_m=a.max_lock_step_m)
    class CameraNode(Node):
        def __init__(self):
            super().__init__('restaurant_tabletop_v7a2_read_only')
            self.dep=None;self.dep_at=0;self.info=None;self.info_at=0;self.rgb=deque(maxlen=12)
            self.pub=self.create_publisher(String,a.diagnostic_topic,10)
            self.create_subscription(Image,a.depth_topic,self.on_depth,qos_profile_sensor_data)
            self.create_subscription(CameraInfo,a.info_topic,self.on_info,qos_profile_sensor_data)
            self.create_subscription(Image,a.rgb_topic,self.on_rgb,qos_profile_sensor_data)
        def on_depth(self,m):
            if stamp_s(m)>0:self.dep=m;self.dep_at=time.monotonic();stats['depth_received']+=1
        def on_info(self,m):self.info=m;self.info_at=time.monotonic();stats['info_received']+=1
        def on_rgb(self,m):
            if stamp_s(m)>0:self.rgb.append(m);stats['rgb_received']+=1
        def matched_rgb(self,ts,k):
            if not self.rgb:return None
            m=min(self.rgb,key=lambda t:abs(stamp_s(t)-ts))
            if abs(stamp_s(m)-ts)>.015 or m.header.frame_id!=k.frame_id or m.width!=k.width or m.height!=k.height:
                stats['rgb_unmatched']+=1;return None
            try:return rgb_to_bgr(m)
            except ValueError:stats['rgb_invalid']+=1;return None
    rclpy.init();node=CameraNode()
    started=time.monotonic();last_process=0;last_stamp=-1;last_saved=0;last_result=None
    jump_max=0.0
    print('v7A.3 read-only CURRENT-FRAME-revalidated placement region, NOT safe robotic placement.',flush=True)
    print('D455 must remain fixed. Ctrl+C to save.',flush=True)
    try:
        while rclpy.ok() and time.monotonic()-started<a.seconds:
            rclpy.spin_once(node,timeout_sec=.05)
            now=time.monotonic()
            if now-last_process<1./a.max_rate or node.dep is None or node.info is None:continue
            msg=node.dep;ts=stamp_s(msg)
            if ts<=last_stamp:continue
            last_process=now;last_stamp=ts
            if now-node.dep_at>.4 or now-node.info_at>3:
                stats['stale_frame']+=1;continue
            try:
                k=intrinsics_from_info(node.info,msg)
                validate_floor_ref(floor_ref,k)
                d=depth_to_m(msg,a.depth_scale)
                diag=analyze_placement(d,k,floor_ref,params=params,height_min=a.height_min,height_max=a.height_max,
                                       preferred_point_camera_m=gate.preferred_point_camera_m)
                diag['capture_stamp_s']=ts
                diag.update(gate.update(diag))
                diag['temporal_consistency_fixed_camera_only']=diag['stable_candidate_this_frame']
                diag['floor_reference_path']=str(floor_ref_path)
                rgb=node.matched_rgb(ts,k)
                diag['rgb_evidence_available']=rgb is not None
                # Never promote provisional points to safe robot arm commands.
                stats[diag['status']]+=1;stats['processed']+=1
                if diag['temporal_consistency_fixed_camera_only']:stats['stable_candidate_frames']+=1
                cp=diag.get('primary_candidate')
                if cp and cp.get('preferred_point_revalidated'):
                    stats['prior_point_revalidated_frames']+=1
                if diag.get('candidate_moved_m') is not None:
                    jump=float(diag['candidate_moved_m'])
                    jump_max=max(jump_max,jump)
                    if jump>.05:stats['candidate_jumps_gt_5cm']+=1
                    if jump>.10:stats['candidate_jumps_gt_10cm']+=1
                node.pub.publish(String(data=json.dumps(diag,allow_nan=False)))
                log.write(json.dumps(diag,allow_nan=False)+'\n')
                last_result=diag
                if stats['processed']<=a.save_debug_depth:
                    np.savez_compressed(out/'debug_depth'/f'depth_{stats["processed"]:05d}.npz',
                        depth_m=d,k_width=k.width,k_height=k.height,fx=k.fx,fy=k.fy,
                        cx=k.cx,cy=k.cy,frame_id=k.frame_id,capture_stamp_s=ts)
                if now-last_saved>=5:
                    cv2.imwrite(str(out/'overlays'/f'frame_{stats["processed"]:05d}.jpg'),draw_overlay(rgb,d,k,diag,floor_ref,params))
                    stats['overlays_saved']+=1;last_saved=now
                if a.view:
                    cv2.imshow('Restaurant tabletop v7A.3 - vision only',draw_overlay(rgb,d,k,diag,floor_ref,params))
                    if cv2.waitKey(1)&0xff==ord('q'):a.view=False;cv2.destroyAllWindows()
                cp=diag.get('primary_candidate')
                print('V7A3',diag['status'],diag['selection_state'],'surfaces',diag['geometric_surface_count'],
                      'foreground cells',cp['foreground_obstacle_cells'] if cp else '?',
                      'point',cp['candidate_point_camera_m'] if cp else None,flush=True)
            except (ValueError,TypeError,KeyError,cv2.error) as ex:
                stats['rejected_or_error']+=1
                print('REJECTED',type(ex).__name__,str(ex),flush=True)
    except (KeyboardInterrupt,ExternalShutdownException):
        print('Stopping after request',flush=True)
    finally:
        report=dict(schema='restaurant_v7a3_summary',stats=dict(stats),
                    floor_reference=str(floor_ref_path),
                    last_status=last_result['status'] if last_result else None,
                    params=vars(params),
                    stable_frames_required=a.stable_frames,
                    max_lock_step_m=a.max_lock_step_m,
                    maximum_candidate_step_m=round(jump_max,4),
                    no_yolo=True,automatic_table_recognition=False,
                    navigation_ready=False,placement_ready=False,read_only=True)
        (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        log.close()
        if a.view:cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        print('V7A3 SAVED',out/'summary.json',flush=True)


if __name__=='__main__':main()
