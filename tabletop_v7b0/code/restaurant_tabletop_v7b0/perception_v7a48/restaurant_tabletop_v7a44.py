#!/usr/bin/env python3
"""Read-only v7A.4.4 D455 tabletop challenge with audited fixed baseline point."""
from __future__ import annotations
import argparse
from collections import Counter
from threading import Lock, Thread
import json
from pathlib import Path
import time
import cv2
import numpy as np
from geometry_v7a import Intrinsics,optical_xyz,validate_floor_ref
from restaurant_tabletop_v7a import stamp_s,depth_to_m,rgb_to_bgr,intrinsics_from_info
from placement_v7a42 import PlacementParams,analyze_placement,PlacementContinuityTracker
from placement_v7a4 import analyze_placement as legacy_analyze_for_reference
from surface_anchor_v7a42 import load_anchor
from rgb_guard_v7a4 import (save_reference,load_reference,change_mask,ConservativeObstacleMemory)
from frame_pairing_v7a41 import SensorFrame,CallbackTimePairer
from probe_v7a43 import load_probe,roi_rgb_changed
from rgb_probe_v7a44 import probe_rgb_differences


def parse_args(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ros',action='store_true',required=True)
    ap.add_argument('--mode',choices=['capture-reference','detect'],default='detect')
    ap.add_argument('--rgb-reference',required=True,help='PNG from capture-reference; stationary camera')
    ap.add_argument('--rgb-reference-meta',required=True,help='JSON metadata from capture-reference')
    ap.add_argument('--rgb-change-threshold',type=float,default=28.0)
    ap.add_argument('--rgb-memory-frames',type=int,default=4)
    ap.add_argument('--reference-frames',type=int,default=8)
    ap.add_argument('--reference-max-noise-cells',type=int,default=0,
                    help='Capture mode only: tolerate up to this many isolated depth foreground cells; default 0')
    ap.add_argument('--confirm-empty-reference',action='store_true',
                    help='Operator visually confirms table is truly empty before permitting reference noise tolerance')
    ap.add_argument('--pair-max-gap-ms',type=float,default=15.0,help='Maximum ROS header timestamp difference; never silently relaxed')
    ap.add_argument('--pair-timeout-ms',type=float,default=350.0,help='Maximum callback wait for a matching RGB/depth message')
    ap.add_argument('--pair-buffer-frames',type=int,default=48,help='Maximum pending frames per channel')
    ap.add_argument('--paired-max-age-ms',type=float,default=500.0,help='Reject pairs that became stale before processing')
    ap.add_argument('--floor-reference',required=True)
    ap.add_argument('--table-anchor',help='Anchor generated from verified empty-table D455 depth frames; mandatory in detect mode')
    ap.add_argument('--target-probe',help='Baseline point from empty-table results; mandatory in detect mode')
    ap.add_argument('--challenge-scenario',choices=['general','empty','opaque-on-point','transparent-on-point','restored'],default='general')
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
    ap.add_argument('--diagnostic-topic',default='/restaurant/tabletop_v7a42/diagnostic')
    a=ap.parse_args(argv)
    if not (0<a.seconds<=600 and .15<=a.max_rate<=4 and 0<=a.save_debug_depth<=12 and
            .4<=a.height_min<a.height_max<=1.8 and 0<a.depth_scale<=.01 and
            2<=a.stable_frames<=30 and .02<=a.max_lock_step_m<=.15 and
            8<=a.rgb_change_threshold<=90 and 1<=a.rgb_memory_frames<=12 and 5<=a.reference_frames<=30 and 1<=a.pair_max_gap_ms<=100 and
            50<=a.pair_timeout_ms<=3000 and 4<=a.pair_buffer_frames<=256 and
            1<=a.paired_max_age_ms<=3000):
        ap.error('Invalid numeric arguments')
    if not (0<=a.reference_max_noise_cells<=12):
        ap.error('--reference-max-noise-cells must be between 0 and 12')
    if a.mode=='detect' and not a.table_anchor:
        ap.error('--table-anchor is REQUIRED for detect mode; never select a background support surface by fallback')
    if a.mode=='detect' and not a.target_probe:
        ap.error('--target-probe is REQUIRED for detect mode')
    if a.reference_max_noise_cells>0 and (a.mode!='capture-reference' or not a.confirm_empty_reference):
        ap.error('Noise tolerance requires --mode capture-reference and --confirm-empty-reference')
    PlacementParams(object_radius_m=a.object_radius_m,
                    edge_margin_m=a.edge_margin_m,
                    obstacle_margin_m=a.obstacle_margin_m).validate()
    return a


def draw_overlay(bgr,depth,k,diag,ref,params,rgb_guard_mask=None,reference_probe=None):
    if bgr is None:
        image=cv2.applyColorMap((np.clip(np.nan_to_num(depth,nan=0)/3.,0,1)*255).astype('uint8'),cv2.COLORMAP_TURBO)
    else:image=bgr.copy()
    if rgb_guard_mask is not None and rgb_guard_mask.shape==image.shape[:2]:
        # Magenta = changed RGB pixels compared against operator-provided
        # empty-table reference, NOT certified object segmentation.
        pix=rgb_guard_mask.astype(bool)
        image[pix]=(0.68*image[pix]+0.32*np.array([225,30,210])).astype(np.uint8)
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
    # Fixed CYAN marker: audit target from the previous EMPTY-table reference.
    # YELLOW marker: current provisional placement candidate, which must move
    # or disappear when an obstacle covers the cyan point.
    if reference_probe is not None:
        x,y=reference_probe['reference_pixel_xy']
        cv2.circle(image,(x,y),30,(255,255,0),2)
        cv2.drawMarker(image,(x,y),(255,255,0),cv2.MARKER_TILTED_CROSS,22,2)
    cv2.rectangle(image,(0,0),(image.shape[1],106),(15,15,15),-1)
    lines=['v7A.4.4 | CYAN=BASELINE TARGET / NO ARM / NO NAV',
           diag['status']+' | '+diag['reason'],
           'Green=table Red=depth Magenta=RGB Yellow=current Cyan=test',
           'State='+diag.get('selection_state','?')+' / RGB='+str(diag.get('rgb_guard_status','?'))[:25]]
    for i,line in enumerate(lines):
        cv2.putText(image,line[:95],(8,22+i*25),cv2.FONT_HERSHEY_SIMPLEX,.45,(240,240,240),1,cv2.LINE_AA)
    return image


def main(argv=None):
    a=parse_args(argv)
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import ExternalShutdownException,SingleThreadedExecutor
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
    memory=ConservativeObstacleMemory(remember_frames=a.rgb_memory_frames)
    pair_lock=Lock()
    pairer=CallbackTimePairer(max_gap_ms=a.pair_max_gap_ms,timeout_ms=a.pair_timeout_ms,
                              buffer_frames=a.pair_buffer_frames)
    reference_rgb=None;reference_meta=None;reference_frames=[];table_anchor=None;target_probe=None
    class CameraNode(Node):
        def __init__(self):
            super().__init__('restaurant_tabletop_v7a43_read_only')
            self.info=None;self.info_at=0
            self.pub=self.create_publisher(String,a.diagnostic_topic,10)
            self.create_subscription(Image,a.depth_topic,self.on_depth,qos_profile_sensor_data)
            self.create_subscription(CameraInfo,a.info_topic,self.on_info,qos_profile_sensor_data)
            self.create_subscription(Image,a.rgb_topic,self.on_rgb,qos_profile_sensor_data)
        def on_depth(self,m):
            stats['depth_received']+=1
            with pair_lock:
                pairer.add_depth(SensorFrame(stamp_s(m),m.header.frame_id,int(m.width),
                                            int(m.height),m,time.monotonic()))
        def on_info(self,m):
            with pair_lock:
                self.info=m;self.info_at=time.monotonic()
            stats['info_received']+=1
        def on_rgb(self,m):
            stats['rgb_received']+=1
            with pair_lock:
                pairer.add_rgb(SensorFrame(stamp_s(m),m.header.frame_id,int(m.width),
                                          int(m.height),m,time.monotonic()))

    rclpy.init();node=CameraNode()
    executor=SingleThreadedExecutor()
    executor.add_node(node)
    def spin_callbacks():
        try:executor.spin()
        except ExternalShutdownException:pass
    spin_thread=Thread(target=spin_callbacks,daemon=True,name='v7a41_ros_callbacks')
    spin_thread.start()
    started=time.monotonic();last_process=0;last_stamp=-1;last_saved=0;last_result=None
    jump_max=0.0
    print('v7A.4.4 fixed-point obstruction challenge | NO ARM/NAV',flush=True)
    print('RGB/depth max header gap:',a.pair_max_gap_ms,'ms; pairing timeout:',a.pair_timeout_ms,'ms',flush=True)
    print('mode',a.mode,'reference',a.rgb_reference,flush=True)
    print('D455 must remain fixed. Ctrl+C to save.',flush=True)
    try:
        while rclpy.ok() and time.monotonic()-started<a.seconds:
            time.sleep(.012)
            now=time.monotonic()
            if now-last_process<1./a.max_rate:continue
            last_process=now
            with pair_lock:
                paired=pairer.take_latest(now=now,max_age_ms=a.paired_max_age_ms)
                info_msg=node.info
                info_at=node.info_at
            if paired is None or info_msg is None or now-info_at>3.0:
                reason='NO_MATCHED_RGB_DEPTH_PAIR' if paired is None else 'STALE_OR_MISSING_CAMERA_INFO'
                if a.mode=='detect':
                    # No usable pair means NO placement evidence. Clear temporal state.
                    memory.reset()
                    diag=dict(schema='restaurant_v7a42_placement_diagnostic',
                        status='NO_SAFE_CANDIDATE',reason=reason,
                        rgb_guard_status='RGB_NOT_AVAILABLE',rgb_pairing_status=reason,
                        rgb_depth_gap_ms=None,primary_candidate=None,
                        surface_assessments=[],geometric_surface_count=0,
                        placement_ready=False,navigation_ready=False,
                        camera_frame_only=True,arm_safe=False)
                    diag.update(gate.update(diag))
                    diag['temporal_consistency_fixed_camera_only']=False
                    diag['capture_stamp_s']=None
                    diag['rgb_evidence_available']=False
                    diag['rgb_baseline_operator_certified_empty']=False
                    with pair_lock:
                        diag['pairing_counters']=pairer.snapshot()['stats']
                    log.write(json.dumps(diag,allow_nan=False)+'\n')
                    node.pub.publish(String(data=json.dumps(diag,allow_nan=False)))
                    last_result=diag
                stats['sync_or_info_rejection']+=1
                stats[reason]+=1
                continue
            msg=paired.depth.msg;ts=paired.depth.stamp_s
            if ts<=last_stamp:
                stats['non_increasing_pair_stamp']+=1
                continue
            last_stamp=ts
            try:
                k=intrinsics_from_info(info_msg,msg)
                validate_floor_ref(floor_ref,k)
                d=depth_to_m(msg,a.depth_scale)
                if paired.rgb.frame_id!=k.frame_id or paired.rgb.width!=k.width or paired.rgb.height!=k.height:
                    raise ValueError('PAIRED_RGB_INFO_METADATA_MISMATCH')
                rgb=rgb_to_bgr(paired.rgb.msg)
                stats['paired_inputs_processed']+=1
                if a.mode=='capture-reference':
                    # Operator must ensure the table is EMPTY, without hands or bottles.
                    # Depth checks help catch some but not all mistaken reference captures.
                    trial=legacy_analyze_for_reference(d,k,floor_ref,params=params,
                                   height_min=a.height_min,height_max=a.height_max)
                    pr=trial.get('primary_candidate')
                    noise_cells=pr.get('foreground_obstacle_cells',0) if pr else None
                    if rgb is not None and pr and noise_cells<=a.reference_max_noise_cells:
                        reference_frames.append(rgb.copy())
                        stats['reference_accepted_with_depth_cells_max']=max(
                            stats.get('reference_accepted_with_depth_cells_max',0),int(noise_cells))
                        print('EMPTY_REFERENCE',len(reference_frames),'/',a.reference_frames,
                              'depth_foreground_cells=',noise_cells,flush=True)
                    else:
                        stats['reference_capture_rejected']+=1
                        if pr is None:stats['reference_no_primary_surface']+=1
                        elif noise_cells>a.reference_max_noise_cells:stats['reference_excess_depth_cells']+=1
                    if len(reference_frames)>=a.reference_frames:
                        reference_meta=save_reference(reference_frames,k,floor_ref_path,
                                                       a.rgb_reference,a.rgb_reference_meta)
                        stats['reference_captured']=1
                        break
                    continue
                if reference_rgb is None:
                    reference_rgb,reference_meta=load_reference(a.rgb_reference,a.rgb_reference_meta,k,floor_ref_path)
                if table_anchor is None:
                    table_anchor=load_anchor(a.table_anchor,k,floor_ref_path,a.rgb_reference_meta)
                if target_probe is None:
                    target_probe=load_probe(a.target_probe,a.table_anchor,floor_ref_path,a.rgb_reference_meta,k)
                raw_mask,guard_status=change_mask(rgb,reference_rgb,delta=a.rgb_change_threshold)
                rgb_change_overlay=raw_mask
                if raw_mask is None:
                    # No claim of a clear table when RGB missing or scene differs globally.
                    memory.reset()
                    diag=dict(schema='restaurant_v7a42_placement_diagnostic',
                        status='NO_SAFE_CANDIDATE',reason=guard_status['status'],
                        frame_id=k.frame_id,primary_candidate=None,surface_assessments=[],
                        geometric_surface_count=0,placement_ready=False,navigation_ready=False,
                        camera_frame_only=True,arm_safe=False)
                    diag.update(gate.update(diag))
                    stats['rgb_guard_rejections']+=1
                else:
                    block=memory.update(raw_mask)
                    diag=analyze_placement(d,k,floor_ref,params=params,
                                   height_min=a.height_min,height_max=a.height_max,
                                   preferred_point_camera_m=gate.preferred_point_camera_m,
                                   additional_blocked_image_mask=block,
                                   surface_anchor=table_anchor,
                                   probe_point_camera_m=target_probe['reference_point_camera_m'])
                    diag.update(gate.update(diag))
                diag['challenge_scenario']=a.challenge_scenario
                diag['target_probe_pixel_xy']=target_probe['reference_pixel_xy']
                diag['probe_rgb_changed_pixels_30px']=roi_rgb_changed(
                    raw_mask,target_probe['reference_pixel_xy'],30)
                diag['probe_rgb_sensitivity_audit']=probe_rgb_differences(
                    rgb, reference_rgb, target_probe['reference_pixel_xy'], 30)
                if diag.get('reference_probe') is None:
                    diag['reference_probe']={'evaluated':False,
                         'reason':diag.get('reason','NO_PROBE_ASSESSMENT'),
                         'placement_ready':False}
                if diag['reference_probe'].get('evaluated'):
                    key=('probe_currently_eligible_frames' if
                         diag['reference_probe'].get('probe_passes_current_clearance')
                         else 'probe_currently_rejected_frames')
                    stats[key]+=1
                diag['rgb_guard_status']=guard_status['status']
                diag['rgb_pairing_status']='PAIRED_RGB_DEPTH'
                diag['rgb_depth_gap_ms']=round(paired.gap_ms,3)
                diag['rgb_depth_stamp_offset_ms']=round((paired.rgb.stamp_s-paired.depth.stamp_s)*1000.,3)
                with pair_lock:
                    diag['pairing_counters']=pairer.snapshot()['stats']
                diag['rgb_change_fraction']=guard_status.get('change_fraction')
                diag['rgb_changed_pixels']=guard_status.get('changed_pixels',0)
                diag['rgb_memory_frames']=len(memory.history)
                diag['capture_stamp_s']=ts
                diag['temporal_consistency_fixed_camera_only']=diag['stable_candidate_this_frame']
                diag['floor_reference_path']=str(floor_ref_path)
                diag['rgb_evidence_available']=True
                diag['rgb_baseline_operator_certified_empty']=False  # human must validate
                diag['operator_surface_anchor_loaded']=table_anchor is not None
                diag['placement_ready']=False;diag['arm_safe']=False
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
                        cx=k.cx,cy=k.cy,frame_id=k.frame_id,capture_stamp_s=ts,
                        rgb_bgr=rgb, rgb_depth_gap_ms=paired.gap_ms)
                if now-last_saved>=5:
                    cv2.imwrite(str(out/'overlays'/f'frame_{stats["processed"]:05d}.jpg'),draw_overlay(rgb,d,k,diag,floor_ref,params,rgb_change_overlay,target_probe))
                    stats['overlays_saved']+=1;last_saved=now
                if a.view:
                    cv2.imshow('Restaurant tabletop v7A.4.4 - diagnostic only',draw_overlay(rgb,d,k,diag,floor_ref,params,rgb_change_overlay,target_probe))
                    if cv2.waitKey(1)&0xff==ord('q'):a.view=False;cv2.destroyAllWindows()
                cp=diag.get('primary_candidate')
                print('V7A44',diag['status'],diag['selection_state'],'pair_gap_ms',round(paired.gap_ms,2),'surfaces',diag['geometric_surface_count'],
                      'RGB cells',cp['rgb_changed_obstacle_cells'] if cp else '?',
                      'RGB guard',diag.get('rgb_guard_status'),
                      'point',cp['candidate_point_camera_m'] if cp else None,
                      'BASELINE_ELIGIBLE',diag.get('reference_probe',{}).get('probe_passes_current_clearance'),flush=True)
            except (ValueError,TypeError,KeyError,cv2.error) as ex:
                stats['rejected_or_error']+=1
                print('REJECTED',type(ex).__name__,str(ex),flush=True)
    except (KeyboardInterrupt,ExternalShutdownException):
        print('Stopping after request',flush=True)
    finally:
        executor.shutdown(timeout_sec=2.0)
        spin_thread.join(timeout=2.0)
        with pair_lock:
            final_pairing=pairer.snapshot()
        report=dict(schema='restaurant_v7a44_summary',stats=dict(stats),
                    pairing=final_pairing,
                    floor_reference=str(floor_ref_path),
                    last_status=last_result['status'] if last_result else None,
                    params=vars(params),
                    stable_frames_required=a.stable_frames,
                    max_lock_step_m=a.max_lock_step_m,
                    mode=a.mode,rgb_reference=str(Path(a.rgb_reference).expanduser()),
                    target_probe=a.target_probe,challenge_scenario=a.challenge_scenario,
                    table_anchor=a.table_anchor,
                    rgb_memory_frames=a.rgb_memory_frames,rgb_change_threshold=a.rgb_change_threshold,
                    pairing_max_timestamp_gap_ms=a.pair_max_gap_ms,
                    pairing_timeout_ms=a.pair_timeout_ms,
                    maximum_candidate_step_m=round(jump_max,4),
                    no_yolo=True,automatic_table_recognition=False,
                    navigation_ready=False,placement_ready=False,read_only=True)
        (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        log.close()
        if a.view:cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        print('V7A44 SAVED',out/'summary.json',flush=True)


if __name__=='__main__':main()
