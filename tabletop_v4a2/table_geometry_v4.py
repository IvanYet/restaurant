#!/usr/bin/env python3
"""Read-only tabletop *plane hypothesis* extraction from an aligned depth image.

A horizontal plane inside a detected dining-table box can be floor, table,
seat, countertop, etc. Outputs NEVER assert a verified table or nav target.
Requires approximately level-to-moderately-tilted camera; use a known gravity
transform later for moving robots.
"""
from __future__ import annotations

from math import isfinite
import numpy as np
from depth_localizer_v3 import validate_intrinsics


def roi_xyz_points(depth_m, info, frame_id, bbox, *, stride=6, max_points=2400,
                   min_depth=.4, max_depth=5.0, top_fraction=.85):
    """Uniformly subsample a pixel ROI; reconstruct optical-frame 3D points.

    Returns (Nx3 XYZ, Nx2 pixel positions); validates intrinsics/dimensions.
    """
    if depth_m.ndim != 2:
        raise ValueError('INVALID_DEPTH_SHAPE')
    h,w=depth_m.shape
    fx,fy,cx,cy,dist=validate_intrinsics(info,w,h,frame_id)
    if not (0 < top_fraction <= 1 and stride >= 1 and max_points >= 3 and
            .0 < min_depth < max_depth):
        raise ValueError('BAD_ROI_SAMPLING_CONFIG')
    coords=np.asarray(bbox,dtype=float).reshape(-1)
    if len(coords)!=4 or not np.isfinite(coords).all():
        raise ValueError('INVALID_BBOX')
    x1,y1,x2,y2=coords
    xa=max(0,int(np.floor(x1))); xb=min(w,int(np.ceil(x2)))
    ya=max(0,int(np.floor(y1)))
    yb=min(h,int(np.ceil(y1+(y2-y1)*top_fraction)))
    if xb-xa<8 or yb-ya<8:
        return np.empty((0,3)),np.empty((0,2))
    ys,xs=np.mgrid[ya:yb:stride,xa:xb:stride]
    xs=xs.ravel();ys=ys.ravel()
    depth=depth_m[ys,xs].astype(np.float64,copy=False)
    valid=np.isfinite(depth)&(depth>=min_depth)&(depth<=max_depth)
    xs=xs[valid];ys=ys[valid];depth=depth[valid]
    if len(xs)>max_points:
        chosen=np.linspace(0,len(xs)-1,max_points,dtype=int)
        xs=xs[chosen];ys=ys[chosen];depth=depth[chosen]
    if len(xs)==0:
        return np.empty((0,3)),np.empty((0,2))
    if any(abs(x)>1e-10 for x in dist):
        import cv2
        intrinsic=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],dtype=np.float64)
        xy=cv2.undistortPoints(
            np.stack([xs,ys],axis=1).reshape(-1,1,2).astype(np.float64),
            intrinsic,np.asarray(dist,dtype=np.float64)).reshape(-1,2)
        xn,yn=xy[:,0],xy[:,1]
    else:
        xn=(xs-cx)/fx;yn=(ys-cy)/fy
    pts=np.column_stack((xn*depth,yn*depth,depth))
    return pts,np.column_stack((xs,ys))


def _fit_plane(points):
    center=points.mean(axis=0)
    _,s,vh=np.linalg.svd(points-center,full_matrices=False)
    n=vh[-1]
    if not np.isfinite(n).all():
        raise ValueError('NONFINITE_PLANE')
    n=n/np.linalg.norm(n)
    if n[1]>0:n=-n  # upwards-oriented when camera is roughly level
    return n, float(-n@center), center, float(s[-1])


def horizontal_plane_hypothesis(points, *, up_component=.70,
                                distance_threshold_m=.028,
                                iterations=160, min_inliers=45,
                                min_inlier_fraction=.18, seed=2026):
    """Return result dictionary; only tests near-horizontal plane orientation.

    The optical camera's negative-Y is used as approximate UP; this assumption
    is *not* valid for large camera tilts or a freely moving robot. It cannot
    distinguish tabletop from floor without an external reference plane.
    """
    p=np.asarray(points,dtype=np.float64)
    base={'plane_valid':False,'reason':'UNKNOWN','plane_xyz_camera_m':None,
          'normal_camera':None,'inliers':0,'sampled_points':int(len(p)),
          'inlier_fraction':0.0,'extent_x_m':None,'extent_z_m':None,
          'identity_verified':False,'table_verified':False,
          'navigation_ready':False,'placement_ready':False}
    if p.ndim!=2 or p.shape[1]!=3:
        return {**base,'reason':'INVALID_POINTS'}
    p=p[np.isfinite(p).all(axis=1)]
    base['sampled_points']=int(len(p))
    if len(p)<min_inliers:
        return {**base,'reason':'INSUFFICIENT_DEPTH_POINTS'}
    if not (0<up_component<=1 and distance_threshold_m>0 and iterations>0 and
            min_inliers>=3 and 0<min_inlier_fraction<=1):
        return {**base,'reason':'INVALID_PLANE_PARAMETERS'}
    rng=np.random.default_rng(seed)
    best=None; best_mask=None
    for _ in range(iterations):
        i=rng.choice(len(p),size=3,replace=False)
        a,b,c=p[i]
        n=np.cross(b-a,c-a)
        magnitude=np.linalg.norm(n)
        if magnitude<1e-8:continue
        n=n/magnitude
        if abs(n[1])<up_component:continue
        d=-float(np.dot(n,a))
        mask=np.abs(p@n+d)<=distance_threshold_m
        count=int(mask.sum())
        if best is None or count>best:
            best=count;best_mask=mask
    if best_mask is None:
        return {**base,'reason':'NO_APPROX_HORIZONTAL_PLANE'}
    if best<min_inliers or best/len(p)<min_inlier_fraction:
        return {**base,'reason':'INSUFFICIENT_HORIZONTAL_SUPPORT',
                'inliers':best,'inlier_fraction':round(best/len(p),4)}
    # Iteratively refit with SVD, discarding points farther than tolerance.
    mask=best_mask
    for _ in range(2):
        try:n,d,center,_=_fit_plane(p[mask])
        except (ValueError,np.linalg.LinAlgError):
            return {**base,'reason':'PLANE_REFIT_FAILED'}
        if abs(n[1])<up_component:
            return {**base,'reason':'REFIT_NOT_APPROX_HORIZONTAL'}
        mask=np.abs(p@n+d)<=distance_threshold_m
        if mask.sum()<min_inliers:
            return {**base,'reason':'REFIT_SUPPORT_LOST'}
    inliers=p[mask]
    # Extent is descriptive only, not a collision-free tabletop footprint.
    extent_x=float(np.percentile(inliers[:,0],90)-np.percentile(inliers[:,0],10))
    extent_z=float(np.percentile(inliers[:,2],90)-np.percentile(inliers[:,2],10))
    if extent_x<.12 or extent_z<.06:
        return {**base,'reason':'PLANE_PATCH_TOO_SMALL',
                'inliers':int(len(inliers)),'inlier_fraction':round(len(inliers)/len(p),4),
                'extent_x_m':round(extent_x,3),'extent_z_m':round(extent_z,3)}
    center=np.median(inliers,axis=0)
    return {**base,'plane_valid':True,'reason':'HORIZONTAL_PLANE_HYPOTHESIS_ONLY',
            'plane_xyz_camera_m':[round(float(x),4) for x in center],
            'normal_camera':[round(float(x),4) for x in n],
            'inliers':int(len(inliers)),
            'inlier_fraction':round(len(inliers)/len(p),4),
            'extent_x_m':round(extent_x,3),'extent_z_m':round(extent_z,3)}


def analyze_roi(depth_m, info, frame_id, bbox, *, manual=False,
                stride=6, max_points=2400, top_fraction=None):
    """A 2D candidate ROI plus aligned depth -> 3D horizontal plane hypothesis."""
    top_fraction=(1.0 if manual else .85) if top_fraction is None else top_fraction
    base={'bbox_xyxy':[round(float(x),1) for x in bbox],
          'roi_source':'MANUAL_ROI' if manual else 'PRETRAINED_DINING_TABLE_DETECTION',
          'table_verified':False,'navigation_ready':False,'placement_ready':False}
    try:
        xyz,_=roi_xyz_points(depth_m,info,frame_id,bbox,stride=stride,
                             max_points=max_points,top_fraction=top_fraction)
    except (ValueError,TypeError,ImportError) as e:
        return {**base,'plane_valid':False,'reason':str(e),
                'plane_xyz_camera_m':None,'normal_camera':None}
    return {**base,**horizontal_plane_hypothesis(xyz)}
