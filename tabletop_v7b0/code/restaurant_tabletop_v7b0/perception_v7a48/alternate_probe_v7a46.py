#!/usr/bin/env python3
"""Read-only second-point experiment. Derive camera-space point from anchored table plane.

This is NOT a new obstacle classifier or manipulation safety validation.
"""
from __future__ import annotations
import argparse, copy, json, math
from pathlib import Path
import cv2
import numpy as np
from geometry_v7a import Intrinsics
from placement_v7a42 import analyze_placement, PlacementParams
from probe_v7a43 import load_probe
from rgb_guard_v7a4 import load_reference, change_mask, ConservativeObstacleMemory
from surface_anchor_v7a42 import load_anchor


def project_pixel_to_anchor_plane(xy, anchor):
    cam=anchor['camera'];x,y=map(float,xy)
    if not (0<=x<cam['width'] and 0<=y<cam['height']):
        raise ValueError('PIXEL_OUT_OF_CAMERA_BOUNDS')
    p=np.asarray(anchor['reference_point_camera_m'],float)
    n=np.asarray(anchor['reference_normal_camera'],float)
    r=np.array([(x-cam['cx'])/cam['fx'],(y-cam['cy'])/cam['fy'],1.],float)
    if p.shape!=(3,) or n.shape!=(3,) or not np.isfinite(p).all() or not np.isfinite(n).all():
        raise ValueError('INVALID_ANCHOR_PLANE')
    denom=float(r@n)
    if abs(denom)<1e-8:raise ValueError('PARALLEL_RAY')
    t=float(p@n)/denom
    if not .1<t<5.:raise ValueError('INVALID_PLANE_INTERSECTION')
    xyz=r*t
    if not np.isfinite(xyz).all():raise ValueError('INVALID_INTERSECTION')
    return xyz


def build_probe(anchor_path,template_path,xy):
    anchor=json.loads(Path(anchor_path).read_text())
    template=json.loads(Path(template_path).read_text())
    if template['camera']!=anchor['camera']:
        raise ValueError('CAMERA_ANCHOR_TEMPLATE_MISMATCH')
    xyz=project_pixel_to_anchor_plane(xy,anchor)
    obj=copy.deepcopy(template)
    obj['reference_point_camera_m']=[round(float(a),5) for a in xyz]
    obj['reference_pixel_xy']=[int(xy[0]),int(xy[1])]
    obj['probe_construction']='CAMERA_RAY_INTERSECTION_WITH_OPERATOR_ANCHORED_TABLE_PLANE'
    obj['empty_recording_stable_frames']=0 # overwritten by verification below
    obj['max_empty_reference_point_spread_m']=None
    obj['second_point_validation']='REQUIRES_EMPTY_FRAME_REPLAY_AND_LIVE_BASELINE'
    obj['operator_target_placement_required']=True
    obj['arm_safe']=False;obj['placement_ready']=False
    return obj


def audit_probe(probe_file, samples_dir, *, floor_path, anchor_path, rgb_path, meta_path):
    paths=sorted(Path(samples_dir).glob('depth_*.npz'))
    if not paths:raise FileNotFoundError('NO_EMPTY_DEPTH_SAMPLES')
    floor=json.loads(Path(floor_path).read_text())
    memory=ConservativeObstacleMemory(4)
    rows=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as a:
            k=Intrinsics(int(a['k_width']),int(a['k_height']),float(a['fx']),float(a['fy']),
                         float(a['cx']),float(a['cy']),str(a['frame_id']))
            depth=np.asarray(a['depth_m']); rgb=np.asarray(a['rgb_bgr'])
        reference,_=load_reference(rgb_path,meta_path,k,floor_path)
        anchor=load_anchor(anchor_path,k,floor_path,meta_path)
        probe=load_probe(probe_file,anchor_path,floor_path,meta_path,k)
        mask,status=change_mask(rgb,reference,delta=28.)
        guard=memory.update(mask)
        d=analyze_placement(depth,k,floor,params=PlacementParams(),height_min=.66,height_max=.82,
                            additional_blocked_image_mask=guard,surface_anchor=anchor,
                            probe_point_camera_m=probe['reference_point_camera_m'])
        verdict=d.get('reference_probe') or {}
        rows.append({'sample':path.name,'anchor_match':d.get('surface_anchor_status'),
                     'evaluated':verdict.get('evaluated',False),
                     'eligible':verdict.get('probe_passes_current_clearance'),
                     'reason':verdict.get('reason','NOT_EVALUATED')})
    passed=sum(z['eligible'] is True for z in rows)
    return {'schema':'v7a46_alternate_empty_reference_audit','samples':len(rows),
            'probe_accepted':passed,'probe_fraction':round(passed/len(rows),4),
            'passes_90pct_empty_replay':passed/len(rows)>=.90,
            'not_arm_safe':True,'not_live_validation':True,'rows':rows}


def preview(rgb_path,template_probe,alternate_probe,out_path):
    im=cv2.imread(str(rgb_path))
    if im is None:raise FileNotFoundError(rgb_path)
    original=json.loads(Path(template_probe).read_text())['reference_pixel_xy']
    alt=json.loads(Path(alternate_probe).read_text())['reference_pixel_xy']
    # Keep labels away from nearby markers so the 47px separation is legible.
    shade=im.copy()
    cv2.rectangle(shade,(0,0),(im.shape[1],102),(0,0,0),-1)
    cv2.addWeighted(shade,.75,im,.25,0,im)
    cv2.putText(im,'SECOND-POINT TEST / EMPTY RGB REFERENCE',(10,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2,cv2.LINE_AA)
    cv2.putText(im,'OLD = cyan     NEW = orange',(10,50),cv2.FONT_HERSHEY_SIMPLEX,.63,(255,255,255),2,cv2.LINE_AA)
    cv2.putText(im,'Put bottle BASE on NEW orange cross',(10,76),cv2.FONT_HERSHEY_SIMPLEX,.57,(0,165,255),2,cv2.LINE_AA)
    for xy,color in [(original,(255,255,0)),(alt,(0,145,255))]:
        xy=tuple(map(int,xy))
        cv2.drawMarker(im,xy,color,cv2.MARKER_TILTED_CROSS,24,3)
        cv2.circle(im,xy,24,color,2)
    dst=Path(out_path);dst.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(dst),im):raise OSError('COULD_NOT_SAVE_PREVIEW')
    return str(dst)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['prepare','check','preview'],required=True)
    ap.add_argument('--pixel-x',type=int,default=265);ap.add_argument('--pixel-y',type=int,default=210)
    ap.add_argument('--floor',default='config/floor_v7a41_02.json')
    ap.add_argument('--anchor',default='config/operator_table_anchor_05.json')
    ap.add_argument('--rgb',default='config/empty_table_rgb_v7a41_05.png')
    ap.add_argument('--meta',default='config/empty_table_rgb_v7a41_05.json')
    ap.add_argument('--template',default='config/target_probe_v7a43_05.json')
    ap.add_argument('--probe',default='config/alternate_probe_v7a46_05.json')
    ap.add_argument('--samples',default='reference_samples/empty_table_05')
    ap.add_argument('--out',default='results/v7a46_alternate_empty_replay.json')
    ap.add_argument('--preview-out',default='results/v7a46_alternate_target_preview.png')
    args=ap.parse_args()
    if args.mode=='prepare':
        new=build_probe(args.anchor,args.template,(args.pixel_x,args.pixel_y))
        if Path(args.probe).exists():raise FileExistsError('PROBE_EXISTS_DO_NOT_SILENTLY_OVERWRITE')
        Path(args.probe).write_text(json.dumps(new,indent=2)+'\n')
        print('SAVED',args.probe)
    elif args.mode=='check':
        result=audit_probe(args.probe,args.samples,floor_path=args.floor,
            anchor_path=args.anchor,rgb_path=args.rgb,meta_path=args.meta)
        Path(args.out).parent.mkdir(parents=True,exist_ok=True)
        Path(args.out).write_text(json.dumps(result,indent=2)+'\n')
        print('CHECK',result['probe_accepted'],'/',result['samples'], 'passes90',result['passes_90pct_empty_replay'])
        print('SAVED',args.out)
    else:
        print('PREVIEW',preview(args.rgb,args.template,args.probe,args.preview_out))
