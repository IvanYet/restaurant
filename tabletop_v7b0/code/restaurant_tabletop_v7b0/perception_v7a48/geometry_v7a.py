#!/usr/bin/env python3
"""Read-only RGB-D support-surface geometry for a FIXED D455.

No table semantic classification, customer identification, robot TF, navigation or arm safety.
A measured camera-to-floor distance anchors an automatically estimated floor plane.
All 3-D positions are camera optical-frame points (metres).
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Optional
import cv2
import numpy as np

SCHEMA = "restaurant_v7a_surface_diagnostic"


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    frame_id: str = "camera_color_optical_frame"

    def validate(self):
        if not (self.width > 0 and self.height > 0 and self.fx > 0 and self.fy > 0
                and all(math.isfinite(x) for x in (self.fx, self.fy, self.cx, self.cy))
                and self.frame_id):
            raise ValueError("INVALID_CAMERA_INTRINSICS")
        return self

    def as_dict(self):
        return vars(self).copy()


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray  # unit normal toward camera, from floor towards camera
    offset: float        # n . p + offset = 0
    center: np.ndarray
    rms_m: float
    indices: np.ndarray


def optical_xyz(depth_m: np.ndarray, k: Intrinsics, stride: int = 4,
                near_m: float = .35, far_m: float = 4.5):
    """Return (xyz Nx3, sample image rows, cols, sample-grid shape)."""
    k.validate()
    if depth_m.ndim != 2 or depth_m.shape != (k.height, k.width) or stride < 1:
        raise ValueError("DEPTH_SHAPE_OR_STRIDE_MISMATCH")
    vv, uu = np.mgrid[0:k.height:stride, 0:k.width:stride]
    zz = depth_m[::stride, ::stride].astype(np.float64, copy=False)
    valid = np.isfinite(zz) & (zz >= near_m) & (zz <= far_m)
    u, v, z = uu[valid], vv[valid], zz[valid]
    xyz = np.column_stack(((u-k.cx)*z/k.fx, (v-k.cy)*z/k.fy, z))
    return xyz, np.flatnonzero(valid.ravel()), (len(range(0,k.height,stride)), len(range(0,k.width,stride)))


def normal_angle_deg(a,b):
    return math.degrees(math.acos(float(np.clip(np.dot(a,b),-1.0,1.0))))


def plane_fit(points: np.ndarray, idx: np.ndarray):
    pts = points[idx]
    center = np.mean(pts,axis=0)
    # tiny 3x3 covariance rather than SVD of an N x 3 array
    # eigh gives sorted eigenvectors for symmetric covariance
    _, vec = np.linalg.eigh((pts-center).T @ (pts-center))
    n=vec[:,0]
    d=-float(np.dot(n,center))
    if d<0: n=-n;d=-d
    residual=pts@n+d
    return Plane(n,float(d),center,float(np.sqrt(np.mean(residual**2))),idx)


def ransac_plane(points: np.ndarray, candidate_idx: np.ndarray, *, threshold_m=.018,
                 iterations=125, normal_hint=None, max_angle_deg=12,
                 min_points=100, seed=10) -> Optional[Plane]:
    """Fit a plane robustly, rejecting normals inconsistent with a supplied hint."""
    if len(candidate_idx)<min_points:
        return None
    rng=np.random.default_rng(seed)
    # Bounded, reproducible CPU budget; all candidate indices still evaluated after fitting.
    sub=candidate_idx if len(candidate_idx)<=13000 else rng.choice(candidate_idx,13000,replace=False)
    pts=points[sub]
    best=None;best_n=0
    for _ in range(iterations):
        tri=pts[rng.integers(0,len(pts),size=3)]
        n=np.cross(tri[1]-tri[0],tri[2]-tri[0]);size=np.linalg.norm(n)
        if size<1e-5:continue
        n=n/size;d=-float(n@tri[0])
        if d<0:n=-n;d=-d
        if normal_hint is not None and normal_angle_deg(n,normal_hint)>max_angle_deg:continue
        residual=np.abs(pts@n+d)
        count=int(np.count_nonzero(residual<threshold_m))
        if count>best_n:
            best_n=count;best=(n,d)
    if best is None or best_n<min_points:return None
    n,d=best
    idx=candidate_idx[np.abs(points[candidate_idx]@n+d)<threshold_m]
    if len(idx)<min_points:return None
    plane=plane_fit(points,idx)
    if normal_hint is not None and normal_angle_deg(plane.normal,normal_hint)>max_angle_deg:return None
    idx=candidate_idx[np.abs(points[candidate_idx]@plane.normal+plane.offset)<threshold_m]
    if len(idx)<min_points:return None
    plane=plane_fit(points,idx)
    return plane


def plane_axes(normal):
    ref=np.array([0.,0.,1.])
    if abs(np.dot(ref,normal))>.9:ref=np.array([1.,0.,0.])
    u=np.cross(normal,ref);u/=np.linalg.norm(u)
    v=np.cross(normal,u);v/=np.linalg.norm(v)
    return u,v


def floor_candidate(xyz, k, actual_camera_height_m, *, floor_tolerance_m=.12,
                    threshold_m=.022, min_inliers=150, max_planes=5):
    """Automatically find a floor-shaped plane consistent with measured camera height.

    A view with insufficient visible floor must fail, not silently pick a table.
    """
    if not (.45<=actual_camera_height_m<=2.5):raise ValueError('CAMERA_HEIGHT_NOT_PLAUSIBLE')
    remain=np.arange(len(xyz))
    eligible=[]
    for pi in range(max_planes):
        p=ransac_plane(xyz,remain,threshold_m=threshold_m,iterations=110,
                       min_points=min_inliers,seed=pi+19)
        if p is None:break
        u,v=plane_axes(p.normal)
        coords=np.column_stack((xyz[p.indices]@u,xyz[p.indices]@v))
        span=np.percentile(coords,95,axis=0)-np.percentile(coords,5,axis=0)
        if (abs(p.offset-actual_camera_height_m)<=floor_tolerance_m and
                min(span)>.30 and p.rms_m<.018):
            eligible.append((len(p.indices),p))
        # peel this plane and continue to find floor even when a table dominates
        res=np.abs(xyz[remain]@p.normal+p.offset)
        remain=remain[res>=threshold_m]
        if len(remain)<min_inliers:break
    return max(eligible,key=lambda x:x[0])[1] if eligible else None


def calibrated_floor_reference(planes: list[Plane], k: Intrinsics, height_m: float,
                               min_frames=8, max_offset_spread_m=.035,
                               max_normal_dev_deg=3.0):
    if len(planes)<min_frames:raise ValueError('INSUFFICIENT_FLOOR_CALIBRATION_FRAMES')
    ns=np.array([p.normal for p in planes]);ds=np.array([p.offset for p in planes])
    n=np.median(ns,axis=0);n/=np.linalg.norm(n)
    if np.max([normal_angle_deg(n,x) for x in ns])>max_normal_dev_deg:
        raise ValueError('UNSTABLE_FLOOR_NORMAL')
    if np.max(np.abs(ds-np.median(ds)))>max_offset_spread_m:
        raise ValueError('UNSTABLE_FLOOR_OFFSET')
    if abs(float(np.median(ds))-height_m)>.12:raise ValueError('FLOOR_HEIGHT_MISMATCH')
    return dict(schema='restaurant_v7a_floor_reference',camera=k.as_dict(),
                camera_height_measured_m=height_m,
                normal_camera=n.tolist(),offset_m=float(np.median(ds)),
                frames_used=len(planes),camera_stationary_required=True,
                not_valid_after_camera_motion=True,
                floor_reference_semantics='operator-measured camera height and visible floor; camera motion invalidates')


def validate_floor_ref(ref: dict, k: Intrinsics):
    if ref.get('schema')!='restaurant_v7a_floor_reference':raise ValueError('INVALID_FLOOR_REFERENCE')
    original=ref.get('camera',{})
    if (original.get('frame_id')!=k.frame_id or original.get('width')!=k.width or
            original.get('height')!=k.height):raise ValueError('CAMERA_FRAME_OR_RESOLUTION_CHANGED')
    for field in ('fx','fy','cx','cy'):
        if abs(float(original.get(field,0))-getattr(k,field))>max(0.01,abs(getattr(k,field))*.005):
            raise ValueError('CAMERA_INTRINSICS_CHANGED')
    n=np.asarray(ref['normal_camera'],dtype=float)
    if n.shape!=(3,) or not np.isfinite(n).all() or abs(np.linalg.norm(n)-1)>.01:
        raise ValueError('BAD_FLOOR_REFERENCE_NORMAL')
    d=float(ref['offset_m'])
    if not math.isfinite(d) or d<=0:raise ValueError('BAD_FLOOR_REFERENCE_OFFSET')
    return n,d


def _support_region(xyz:np.ndarray, plane:Plane, *, grid_m=.025, clearance_m=.105, debug=None):
    """Choose a point from OBSERVED plane pixels with edge/unknown clearance.

    Not an arm-safe point. Object support area/occupancy outside visible patches is unknown.
    """
    pts=xyz[plane.indices]
    u,v=plane_axes(plane.normal)
    uv=np.column_stack((pts@u,pts@v))
    lo=uv.min(axis=0);hi=uv.max(axis=0)
    width,depth=(hi-lo).tolist()
    if debug is not None:debug['visible_extent_m']=[round(float(width),3),round(float(depth),3)]
    if min(width,depth)<.30 or max(width,depth)<.40:
        if debug is not None:debug['reject_reason']='REGION_VISIBLE_DIMENSIONS_TOO_SMALL'
        return None
    shape=(int(np.ceil(depth/grid_m))+3,int(np.ceil(width/grid_m))+3)
    if shape[0]>400 or shape[1]>400:
        if debug is not None:debug['reject_reason']='REGION_GRID_TOO_LARGE'
        return None
    grid=np.zeros(shape,dtype=np.uint8)
    cells=np.floor((uv-lo)/grid_m).astype(int)+1
    grid[cells[:,1],cells[:,0]]=1
    # Only bridge sampling gaps up to one cell; do not extrapolate the physical edge.
    support=cv2.morphologyEx(grid,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    # Erode away edges and unknown/occluded interior. A hole remains a hole if > 1 cell.
    clearance_map=cv2.distanceTransform(support,cv2.DIST_L2,5)*grid_m
    y,x=np.unravel_index(np.argmax(clearance_map),clearance_map.shape)
    clearance=float(clearance_map[y,x])
    if debug is not None:debug['maximum_clearance_m']=round(float(clearance),3)
    if clearance<clearance_m:
        if debug is not None:debug['reject_reason']='REGION_CLEARANCE_TOO_SMALL'
        return None
    point_uv=lo+(np.array([x,y])-1+.5)*grid_m
    # Plane-space midpoint at fitted plane center, then project onto plane.
    point=plane.center + (point_uv[0]-plane.center@u)*u + (point_uv[1]-plane.center@v)*v
    point=point-(point@plane.normal+plane.offset)*plane.normal
    hull=cv2.convexHull(uv.astype(np.float32))[:,0,:]
    observed_area=float(np.count_nonzero(support)*grid_m*grid_m)
    return dict(point_camera_m=[round(float(a),4) for a in point],
                visible_hull_plane_uv_m=[[round(float(a),3),round(float(b),3)] for a,b in hull[::max(1,len(hull)//24)]],
                sampled_visible_area_m2=round(observed_area,3),
                visible_extent_m=[round(width,3),round(depth,3)],
                proposed_clearance_from_unobserved_m=round(clearance,3),
                surface_normal_camera=[round(float(a),4) for a in plane.normal],
                boundary_is_visible_hull_not_confirmed_edge=True,
                placement_ready=False,arm_collision_checked=False,
                label='VISION_ONLY_FREE_PATCH_CANDIDATE')


def _height_histogram(signed: np.ndarray, lower: float, upper: float, bins: int = 10):
    counts, edges = np.histogram(signed, bins=bins, range=(lower,upper))
    return [{'height_range_m':[round(float(edges[i]),3),round(float(edges[i+1]),3)],
             'count':int(counts[i])} for i in range(bins)]


def analyze(depth_m: np.ndarray, k: Intrinsics, ref: dict, *, stride=4,
            min_height_m=.58, max_height_m=1.15, min_floor_points=120,
            min_plane_points=120, min_clearance_m=.105, max_candidates=4,
            stratified_fallback=True):
    """Read-only geometry with stage-specific diagnostics and bounded fallback.

    Floor reference and clearance checks are NOT relaxed. Height-band sampling
    improves RANSAC's chance to find a table among diverse elevated clutter.
    """
    result=dict(schema=SCHEMA,status='NO_CANDIDATE',reason='UNINITIALIZED',
                surface_candidates=[],visible_floor_confirmed=False,
                automatic_table_recognition=False,table_verified=False,
                navigation_ready=False,placement_ready=False,arm_safe=False,
                nav_goal=None,map_pose=None,camera_frame_only=True,
                frame_id=k.frame_id,stationary_camera_required=True)
    dbg={'rejection_counts':{}, 'fit_attempts':0, 'fit_successes':0,
         'largest_fitted_plane_points':0,'largest_component_area_cells':0,
         'largest_component_points':0,'component_count':0,
         'strategy_used':'none', 'stratified_fallback_attempted':False}
    result['geometry_debug']=dbg
    def reject(label):
        dbg['rejection_counts'][label]=dbg['rejection_counts'].get(label,0)+1
    if not (0<min_height_m<max_height_m<2.0):raise ValueError('INVALID_HEIGHT_RANGE')
    normal,d=validate_floor_ref(ref,k)
    xyz,flat_idx,shape=optical_xyz(depth_m,k,stride)
    result['valid_depth_samples']=len(xyz)
    if len(xyz)<min_floor_points+min_plane_points:
        result['reason']='INSUFFICIENT_VALID_DEPTH';return result
    signed=xyz@normal+d
    fm=np.abs(signed)<.032
    floor_pts=xyz[fm]
    result['floor_inlier_samples']=len(floor_pts)
    floor_grid_ids=flat_idx[fm]
    if len(floor_grid_ids):
        fr,fc=np.unravel_index(floor_grid_ids,shape)
        dbg['floor_observed_image_bbox_xyxy']=[int(fc.min()*stride),int(fr.min()*stride),
                                                  int((fc.max()+1)*stride),int((fr.max()+1)*stride)]
        dbg['floor_observed_image_centroid_xy']=[int(np.median(fc)*stride),int(np.median(fr)*stride)]
    if len(floor_pts)<min_floor_points:
        result['reason']='FLOOR_REFERENCE_NOT_OBSERVED';return result
    fp=plane_fit(floor_pts,np.arange(len(floor_pts)))
    offset_error=abs(fp.offset-d)
    angle_error=normal_angle_deg(fp.normal,normal)
    result['floor_offset_error_m']=round(offset_error,4)
    result['floor_normal_error_deg']=round(angle_error,3)
    if offset_error>.035 or angle_error>4.0:
        result['reason']='FLOOR_REFERENCE_INCONSISTENT_OR_CAMERA_MOVED';return result
    u_floor,v_floor=plane_axes(normal)
    uv=np.column_stack((floor_pts@u_floor,floor_pts@v_floor))
    span=np.percentile(uv,95,axis=0)-np.percentile(uv,5,axis=0)
    if min(span)<.25:
        result['reason']='INSUFFICIENT_FLOOR_SPATIAL_COVERAGE';return result
    result['visible_floor_confirmed']=True
    height_mask=(signed>=min_height_m)&(signed<=max_height_m)
    cand0=np.flatnonzero(height_mask)
    dbg['elevated_samples']=int(len(cand0))
    dbg['elevated_fraction_of_valid']=round(float(len(cand0))/max(1,len(xyz)),4)
    dbg['height_histogram']=_height_histogram(signed,min_height_m,max_height_m)
    if len(cand0)<min_plane_points:
        result['reason']='NO_ELEVATED_SURFACE';return result
    all_support=[]
    def consider_plane(plane, source):
        dbg['fit_successes']+=1
        dbg['largest_fitted_plane_points']=max(dbg['largest_fitted_plane_points'],int(len(plane.indices)))
        mask=np.zeros(shape[0]*shape[1],dtype=np.uint8)
        mask[flat_idx[plane.indices]]=1
        mask=mask.reshape(shape)
        closing=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        nlabels,labels,stats,centers=cv2.connectedComponentsWithStats(closing,8)
        dbg['component_count']+=max(0,int(nlabels)-1)
        for label in range(1,nlabels):
            area=int(stats[label,cv2.CC_STAT_AREA])
            dbg['largest_component_area_cells']=max(dbg['largest_component_area_cells'],area)
            if area<min_plane_points:
                reject('COMPONENT_AREA_TOO_SMALL');continue
            local=np.flatnonzero(labels.ravel()[flat_idx[plane.indices]]==label)
            pidx=plane.indices[local]
            dbg['largest_component_points']=max(dbg['largest_component_points'],int(len(pidx)))
            if len(pidx)<min_plane_points:
                reject('COMPONENT_INLIERS_TOO_FEW');continue
            p=plane_fit(xyz,pidx)
            if p.rms_m>.018:
                reject('COMPONENT_PLANE_RMS_TOO_HIGH');continue
            if normal_angle_deg(p.normal,normal)>12:
                reject('COMPONENT_PLANE_TILTED');continue
            h=float(np.median(xyz[pidx]@normal+d))
            if not (min_height_m<=h<=max_height_m):
                reject('HEIGHT_OUT_OF_RANGE');continue
            region_debug={}
            region=_support_region(xyz,p,clearance_m=min_clearance_m,debug=region_debug)
            if 'visible_extent_m' in region_debug:
                dbg['largest_component_extent_m']=max(
                    dbg.get('largest_component_extent_m',0),
                    max(region_debug['visible_extent_m']))
            if 'maximum_clearance_m' in region_debug:
                dbg['maximum_region_clearance_m']=max(
                    dbg.get('maximum_region_clearance_m',0),
                    region_debug['maximum_clearance_m'])
            if region is None:
                reject(region_debug.get('reject_reason','SUPPORT_REGION_REJECTED'));continue
            candidate=dict(height_above_floor_m=round(h,4),
                  observed_plane_rms_m=round(p.rms_m,4),
                  observed_plane_inlier_samples=int(len(pidx)),
                  observed_image_bbox_xyxy=[int(stats[label,cv2.CC_STAT_LEFT]*stride),
                       int(stats[label,cv2.CC_STAT_TOP]*stride),
                       int((stats[label,cv2.CC_STAT_LEFT]+stats[label,cv2.CC_STAT_WIDTH])*stride),
                       int((stats[label,cv2.CC_STAT_TOP]+stats[label,cv2.CC_STAT_HEIGHT])*stride)],
                  extraction_strategy=source,**region)
            # Avoid duplicated physical surfaces produced by adjacent height bins.
            pt=np.asarray(candidate['point_camera_m'])
            if not any(np.linalg.norm(pt-np.asarray(c['point_camera_m']))<.14 for c in all_support):
                all_support.append(candidate)

    # First keep the exact v7A style global search and its strict region gates.
    cand=cand0.copy()
    for pi in range(max_candidates*2):
        if len(cand)<min_plane_points:break
        dbg['fit_attempts']+=1
        plane=ransac_plane(xyz,cand,threshold_m=.018,iterations=115,
                           normal_hint=normal,max_angle_deg=12,
                           min_points=min_plane_points,seed=104+pi)
        if plane is None:
            reject('GLOBAL_RANSAC_NO_FLOOR_PARALLEL_PLANE');break
        consider_plane(plane,'global_ransac')
        keep=np.abs(xyz[cand]@plane.normal+plane.offset)>=.025
        cand=cand[keep]
    # A missed plane can be buried among elevated but nonplanar background clutter.
    # Retry with overlapping floor-height bands; do not relax surface-safety criteria.
    if not all_support and stratified_fallback:
        dbg['stratified_fallback_attempted']=True
        band_width=.13;step=.065
        starts=np.arange(min_height_m,max_height_m-.02,step)
        regions=[]
        for start in starts:
            mask=(signed[cand0]>=start)&(signed[cand0]<start+band_width)
            sub=cand0[mask]
            if len(sub)>=min_plane_points:
                regions.append((len(sub),float(start),sub))
        regions.sort(reverse=True,key=lambda item:item[0])
        dbg['height_bands_considered']=len(regions)
        for _,start,sub in regions[:7]:
            dbg['fit_attempts']+=1
            plane=ransac_plane(xyz,sub,threshold_m=.018,iterations=95,
                               normal_hint=normal,max_angle_deg=12,
                               min_points=min_plane_points,seed=int(120+start*100))
            if plane is None:
                reject('BANDED_RANSAC_NO_FLOOR_PARALLEL_PLANE');continue
            consider_plane(plane,'height_band_ransac')
            if len(all_support)>=max_candidates:break
    all_support.sort(key=lambda c:(-c['sampled_visible_area_m2'],
                                   -c['proposed_clearance_from_unobserved_m']))
    for i,c in enumerate(all_support[:max_candidates],1):
        c['ephemeral_candidate_id']=f'surface_{i:02d}'
    result['surface_candidates']=all_support[:max_candidates]
    dbg['strategy_used']='+'.join(sorted(set(c['extraction_strategy'] for c in all_support))) if all_support else 'none'
    result['reason']='GEOMETRIC_SUPPORT_SURFACES_FOUND' if all_support else 'NO_GEOMETRIC_SUPPORT_SURFACE'
    result['status']='GEOMETRIC_CANDIDATE_UNVERIFIED' if all_support else 'NO_CANDIDATE'
    return result


class FixedCameraTemporalGate:
    """Evidence only: stable visible surface center over multiple separate frames."""
    def __init__(self,needed=5,max_jump_m=.085):
        self.needed=needed;self.max_jump_m=max_jump_m
        self.last=None;self.count=0
    def update(self,result):
        candidates=result.get('surface_candidates',[])
        if not candidates or not result.get('visible_floor_confirmed'):
            self.last=None;self.count=0;return False
        p=np.array(candidates[0]['point_camera_m'],dtype=float)
        if self.last is not None and np.linalg.norm(p-self.last)<=self.max_jump_m:
            self.count+=1
        else:self.count=1
        self.last=p
        return self.count>=self.needed
