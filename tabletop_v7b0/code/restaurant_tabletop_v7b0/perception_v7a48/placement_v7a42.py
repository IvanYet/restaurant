#!/usr/bin/env python3
"""v7A.4.2 anchored support, depth and RGB contact-aware conservative placement.

NO semantic table ID, verified object recognition, robot navigation/TF/arm safety.
Only use with a stationary, floor-calibrated D455 and approved v7A.1 plane fit.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import cv2
import numpy as np
from geometry_v7a import Intrinsics, analyze, optical_xyz, plane_axes
from surface_anchor_v7a42 import compare_surface_to_anchor

SCHEMA="restaurant_v7a42_placement_diagnostic"


@dataclass(frozen=True)
class PlacementParams:
    stride: int=4
    grid_m: float=.020
    plane_tolerance_m: float=.018
    foreground_min_height_m: float=.027
    foreground_max_height_m: float=.32
    object_radius_m: float=.045
    edge_margin_m: float=.055
    obstacle_margin_m: float=.065
    min_obstacle_samples: int=3
    minimum_area_m2: float=.008
    minimum_safe_component_area_m2: float=.004
    max_surfaces: int=3

    def validate(self):
        if not (2<=self.stride<=10 and .01<=self.grid_m<=.04 and
                .005<=self.plane_tolerance_m<=.03 and
                .012<=self.foreground_min_height_m<self.foreground_max_height_m<=.6 and
                .015<=self.object_radius_m<=.12 and
                .02<=self.edge_margin_m<=.20 and
                .02<=self.obstacle_margin_m<=.20 and
                1<=self.min_obstacle_samples<=20 and 0<self.minimum_area_m2<=.1 and
                0<self.minimum_safe_component_area_m2<=.1 and
                1<=self.max_surfaces<=5):
            raise ValueError('INVALID_PLACEMENT_PARAMETERS')
        return self


def _connected_near_point(mask, pix_xy, stride):
    """Only use the visible plane component containing/nearest the v7A.1 candidate."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask,8)
    if n<=1:return np.zeros_like(mask)
    cx,cy=int(pix_xy[0]//stride),int(pix_xy[1]//stride)
    if 0<=cy<mask.shape[0] and 0<=cx<mask.shape[1] and labels[cy,cx]>0:
        lid=int(labels[cy,cx])
    else:
        counts=[(int(stats[i,cv2.CC_STAT_AREA]),i) for i in range(1,n)]
        lid=max(counts)[1]
    return np.uint8(labels==lid)


def _rgb_near_support_contact_cells(image_mask, *, shape, stride, support_pixels_xy, support_grid_xy,
                                    observed_grid, bbox_xyxy, grid_m,
                                    max_contact_distance_px=22, near_back_edge_px=25):
    """Conservative near-edge contact evidence, NOT object segmentation.

    For a changed RGB component ending near the observed rear tabletop edge,
    find actual observed planar support samples immediately below/near its
    *bottom* pixels. This handles tall silhouettes where direct ray-plane
    intersection falls beyond the sampled tabletop. Only measured support
    cells can be marked. A blob high above the table or on distant scenery
    cannot be arbitrarily projected into usable support.
    """
    mask=(np.asarray(image_mask)>0).astype(np.uint8)
    if mask.ndim!=2:
        raise ValueError('INVALID_RGB_IMAGE_MASK')
    result=np.zeros_like(observed_grid,dtype=np.uint8)
    if support_pixels_xy.size==0 or support_grid_xy.size==0:return result,0,0
    x0,y0,x1,y1=[int(z) for z in bbox_xyxy]
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    associated=0
    for label in range(1,n):
        x,y,w,h,count=[int(q) for q in stats[label]]
        if count<60 or w<3:continue
        right=x+w-1; bottom=y+h-1
        if right<x0-12 or x>x1+12:continue
        # Only components touching the rear edge of *this* observed surface,
        # or terminating inside the observed tabletop silhouette.
        if not (y0-near_back_edge_px<=bottom<=y1+8):continue
        # Contact evidence comes from the bottommost changed pixels, not the
        # top of a bottle (whose optical rays hit beyond the support surface).
        ys,xs=np.where(labels[y:y+h,x:x+w]==label)
        xs=xs+x;ys=ys+y
        near_bottom=(ys>=bottom-min(12,max(3,h//5)))
        x_bottom=xs[near_bottom]
        if x_bottom.size<3:continue
        # Sweep across the component's lower silhouette; bound to reasonable
        # pixel distance from actual measured planar support samples.
        selected=np.unique((x_bottom//max(3,stride))*max(3,stride))
        hits=[]
        for px in selected[::max(1,len(selected)//24)]:
            dx=np.abs(support_pixels_xy[:,0]-px)
            dy=np.abs(support_pixels_xy[:,1]-bottom)
            d2=dx*dx+dy*dy
            j=int(np.argmin(d2))
            if d2[j]<=max_contact_distance_px**2:
                gx,gy=support_grid_xy[j]
                if 0<=gx<result.shape[1] and 0<=gy<result.shape[0] and observed_grid[gy,gx]:
                    hits.append((gx,gy))
        if len(hits)>=2:
            for gx,gy in hits:result[gy,gx]=1
            associated+=1
    if result.any():
        result=cv2.dilate(result,np.ones((3,3),np.uint8))
        result &= cv2.dilate(observed_grid,np.ones((3,3),np.uint8))
    return result,associated,int(np.count_nonzero(result))


def _assess_surface(xyz,flat_idx,shape,k,surface,params,preferred_point_camera_m=None,
                    additional_blocked_image_mask=None, probe_point_camera_m=None):
    """Extract observed tabletop patch and reject foreground+unknown footprint cells."""
    output=dict(surface_id=surface['ephemeral_candidate_id'],
                surface_height_m=surface['height_above_floor_m'],
                base_plane_rms_m=surface['observed_plane_rms_m'],
                observed_image_bbox_xyxy=surface['observed_image_bbox_xyxy'],
                source_plane_point_camera_m=surface['point_camera_m'],
                source_surface_normal_camera=surface['surface_normal_camera'],
                status='NO_SAFE_CANDIDATE',reason='UNINITIALIZED',
                candidate_point_camera_m=None,
                table_boundary_verified=False,
                object_identity_verified=False,
                temporal_consistency_verified=False,
                arm_reachable_verified=False,
                placement_ready=False,nav_goal=None)
    output['selection_method']='NEW_BEST_FREE_REGION'
    output['preferred_point_revalidated']=False
    p=np.asarray(surface['point_camera_m'],np.float64)
    n=np.asarray(surface['surface_normal_camera'],np.float64)
    norm=np.linalg.norm(n)
    if p.shape!=(3,) or n.shape!=(3,) or not np.isfinite(n).all() or norm<.9:
        output['reason']='INVALID_PLANE';return output
    n=n/norm
    plane_height=(xyz-p)@n
    v,u=np.unravel_index(flat_idx,shape)
    px=u*params.stride;py=v*params.stride
    x0,y0,x1,y1=surface['observed_image_bbox_xyxy']
    imask=(px>=x0-params.stride)&(px<=x1+params.stride)&(py>=y0-params.stride)&(py<=y1+params.stride)
    plane_mask=imask & (np.abs(plane_height)<=params.plane_tolerance_m)
    if int(plane_mask.sum())<100:
        output['reason']='INSUFFICIENT_OBSERVED_PLANE';return output
    # Only connected observed plane pixels. Do not fill large missing regions.
    binary=np.zeros(shape,np.uint8)
    binary[v[plane_mask],u[plane_mask]]=1
    binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    cx=k.fx*p[0]/p[2]+k.cx if p[2]>.001 else -1
    cy=k.fy*p[1]/p[2]+k.cy if p[2]>.001 else -1
    comp=_connected_near_point(binary,(cx,cy),params.stride)
    support_indices=np.flatnonzero(plane_mask & (comp[v,u]>0))
    if len(support_indices)<100:
        output['reason']='FRAGMENTED_OR_SMALL_PLANE';return output
    axes=plane_axes(n)
    basis=np.column_stack(axes)
    support_uv=(xyz[support_indices]-p)@basis
    lo=support_uv.min(axis=0)-params.grid_m
    hi=support_uv.max(axis=0)+params.grid_m
    span=hi-lo
    if (min(span)<.23 or max(span)<.35 or not np.isfinite(span).all()):
        output['reason']='SURFACE_TOO_SMALL';return output
    nx,ny=np.ceil(span/params.grid_m).astype(int)+2
    if nx>250 or ny>250:
        output['reason']='GRID_TOO_LARGE';return output
    def cells(uv):return np.floor((uv-lo)/params.grid_m).astype(int)+1
    g=np.zeros((ny,nx),np.uint8)
    sxy=cells(support_uv)
    good=(sxy[:,0]>=1)&(sxy[:,0]<nx-1)&(sxy[:,1]>=1)&(sxy[:,1]<ny-1)
    g[sxy[good,1],sxy[good,0]]=1
    # Close ONLY a 1-cell sampling gap; do not extrapolate across large occlusion holes.
    observed=cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    available_area=float(np.count_nonzero(observed))*params.grid_m**2
    output['observed_patch_area_m2']=round(available_area,4)
    if available_area<params.minimum_area_m2:
        output['reason']='INSUFFICIENT_VISIBLE_SUPPORT';return output

    # Positive signed distance = foreground above support. Do not classify object type.
    obs_mask=imask & (plane_height>=params.foreground_min_height_m) & \
             (plane_height<=params.foreground_max_height_m)
    ob_uv=(xyz[obs_mask]-p)@basis
    xy=cells(ob_uv)
    occupied=np.zeros_like(g)
    valid=(xy[:,0]>=1)&(xy[:,0]<nx-1)&(xy[:,1]>=1)&(xy[:,1]<ny-1)
    xy=xy[valid]
    if len(xy):
        ids=xy[:,1]*nx+xy[:,0]
        counts=np.bincount(ids,minlength=nx*ny).reshape(ny,nx)
        occupied=(counts>0).astype(np.uint8)
        # Suppress scattered isolated depth outliers, NOT coherent bottle-sized clusters.
        label_count, label_map, label_stats, _ = cv2.connectedComponentsWithStats(occupied, 8)
        occupied[:]=0
        for label_id in range(1,label_count):
            if int(label_stats[label_id,cv2.CC_STAT_AREA])>=params.min_obstacle_samples:
                occupied[label_map==label_id]=1
        # Require obstacle projection to land on visible support or within one-cell margin;
        # far-away background geometries are not treated as tabletop objects.
        near_support=cv2.dilate(observed,np.ones((3,3),np.uint8))
        occupied &= near_support
    # Optional RGB reference difference is EXTRA REJECTION EVIDENCE, NOT an
    # assertion that RGB reliably recognizes objects. Project change pixels
    # along their camera rays onto the current support plane, then expand by
    # the existing obstacle clearance margin. The upper part of tall objects
    # can fall beyond the tabletop's image bounding box.
    depth_occupied=occupied.copy()
    rgb_occupied=np.zeros_like(occupied)
    if additional_blocked_image_mask is not None:
        mask=np.asarray(additional_blocked_image_mask)
        if mask.shape != (k.height,k.width):
            raise ValueError('RGB_GUARD_MASK_SHAPE_MISMATCH')
        br,bc=np.nonzero(mask[::params.stride,::params.stride]>0)
        # Use a loose image ROI around the table, not the narrow plane bbox.
        pad_x=max(50,int(k.width*.10));pad_y=max(50,int(k.height*.13))
        ix=bc*params.stride;iy=br*params.stride
        keep=(ix>=max(0,x0-pad_x))&(ix<=min(k.width-1,x1+pad_x))&\
             (iy>=max(0,y0-pad_y))&(iy<=min(k.height-1,y1+pad_y))
        ix=ix[keep].astype(float);iy=iy[keep].astype(float)
        if ix.size:
            rays=np.column_stack(((ix-k.cx)/k.fx,(iy-k.cy)/k.fy,np.ones_like(ix)))
            dot=rays@n
            numer=float(p@n)
            ok=np.abs(dot)>1e-6
            t=np.divide(numer,dot,out=np.zeros_like(dot),where=ok)
            ok &= (t>.05)&(t<10.0)
            hit=rays[ok]*t[ok,None]
            proj_uv=(hit-p)@basis
            proj_cell=cells(proj_uv)
            ok2=(proj_cell[:,0]>=1)&(proj_cell[:,0]<nx-1)&\
                (proj_cell[:,1]>=1)&(proj_cell[:,1]<ny-1)
            pc=proj_cell[ok2]
            if pc.size:
                rgb_occupied[pc[:,1],pc[:,0]]=1
                # Include projected detection edge jitter without filling holes
                rgb_occupied=cv2.dilate(rgb_occupied,np.ones((3,3),np.uint8))
                rgb_occupied &= cv2.dilate(observed,np.ones((3,3),np.uint8))
        # Additional contact-band association for opaque/transparent tall
        # silhouettes ending at the rear tabletop edge. This NEVER infers an
        # entire object or fills invisible space. It may still miss clear glass.
        support_pixels=np.column_stack((px[support_indices],py[support_indices]))
        contact_mask,contact_components,contact_cells=_rgb_near_support_contact_cells(
            mask,shape=shape,stride=params.stride,
            support_pixels_xy=support_pixels,support_grid_xy=sxy,
            observed_grid=observed,bbox_xyxy=surface['observed_image_bbox_xyxy'],
            grid_m=params.grid_m)
        rgb_occupied |= contact_mask
        output['rgb_contact_components_associated']=int(contact_components)
        output['rgb_contact_cells_added']=int(contact_cells)
        occupied |= rgb_occupied
    else:
        output['rgb_contact_components_associated']=0
        output['rgb_contact_cells_added']=0
    output['depth_foreground_obstacle_cells']=int(depth_occupied.sum())
    output['rgb_changed_obstacle_cells']=int(rgb_occupied.sum())
    output['rgb_change_reference_used']=additional_blocked_image_mask is not None
    output['foreground_obstacle_cells']=int(occupied.sum())
    output['foreground_obstacle_samples']=int(obs_mask.sum())
    output['object_detection_method']='GEOMETRIC_DEPTH_DISCONTINUITY_NOT_SEMANTIC_OBJECT_DETECTION'
    output['depth_unknown_as_free']=False

    edge_distance=cv2.distanceTransform(observed,cv2.DIST_L2,5)*params.grid_m
    # Distance from occupied cells; treat boundary outside observed grid as unusable via edge.
    if np.any(occupied):
        obstacle_distance=cv2.distanceTransform(1-occupied,cv2.DIST_L2,5)*params.grid_m
    else:
        obstacle_distance=np.full_like(edge_distance,100.,dtype=np.float32)
    edge_required=params.object_radius_m+params.edge_margin_m
    obstacle_required=params.object_radius_m+params.obstacle_margin_m
    safe=(observed>0)&(edge_distance>=edge_required)&(obstacle_distance>=obstacle_required)
    output['required_edge_clearance_m']=round(edge_required,3)
    output['required_obstacle_clearance_m']=round(obstacle_required,3)
    # Diagnostic-only: audit a fixed baseline point against THIS frame's
    # support and clearance grid. Does NOT change the selected candidate.
    if probe_point_camera_m is not None:
        probe=np.asarray(probe_point_camera_m,dtype=float)
        if probe.shape!=(3,) or not np.isfinite(probe).all():
            raise ValueError('INVALID_PROBE_POINT')
        height_error=abs(float((probe-p)@n))
        uv_probe=(probe-p)@basis
        ij=cells(uv_probe)
        qx,qy=int(ij[0]),int(ij[1])
        within=(0<=qx<nx and 0<=qy<ny and height_error<=.035)
        visible=bool(observed[qy,qx]) if within else False
        passing=bool(safe[qy,qx]) if within else False
        output['reference_probe']={
            'evaluated':True,
            'camera_frame_only':True,
            'probe_plane_distance_m':round(height_error,4),
            'probe_within_visible_support':visible,
            'probe_passes_current_clearance':passing,
            'probe_edge_clearance_m':round(float(edge_distance[qy,qx]),3) if within else None,
            'probe_obstacle_clearance_m':(round(float(obstacle_distance[qy,qx]),3)
                if within and np.any(occupied) else None),
            'reason':('PROBE_PASSES_CURRENT_GEOMETRY_ONLY' if passing else
                'PROBE_NOT_ON_CURRENT_OBSERVED_SUPPORT' if not visible else
                'PROBE_FAILS_CURRENT_CLEARANCE'),
            'placement_ready':False,
            'arm_safe':False}
    output['safe_candidate_area_m2']=round(float(np.count_nonzero(safe))*params.grid_m**2,4)
    output['maximum_observed_edge_clearance_m']=round(float(np.max(edge_distance)),3)
    output['unknown_regions_not_recovered']=True
    output['grid_resolution_m']=params.grid_m
    if not safe.any():
        output['reason']='NO_FREE_REGION_WITH_REQUIRED_CLEARANCE';return output

    # Choose center of largest conservative safe component, preferring interior robustness.
    components=cv2.connectedComponentsWithStats(safe.astype(np.uint8),8)
    nc,lab,stat,_=components
    best=None;best_score=-1
    eligible_safe=np.zeros_like(safe,dtype=bool)
    for lid in range(1,nc):
        if int(stat[lid,cv2.CC_STAT_AREA])*params.grid_m**2<params.minimum_safe_component_area_m2:
            continue
        region=lab==lid
        if not region.any():continue
        eligible_safe |= region
        min_dist=np.minimum(edge_distance,obstacle_distance)
        value=np.where(region,min_dist,0.)
        iy,ix=np.unravel_index(int(np.argmax(value)),value.shape)
        score=float(value[iy,ix]) + .0001*float(stat[lid,cv2.CC_STAT_AREA])
        if score>best_score:best_score=score;best=(ix,iy)
    if best is None:
        output['reason']='NO_FREE_REGION_OF_MEANINGFUL_SIZE';return output
    ix,iy=best
    # Revalidate the prior candidate against THIS FRAME's observed support,
    # foreground obstacles, and clearance grid. Never carry a stale point.
    if preferred_point_camera_m is not None:
        try:
            pref=np.asarray(preferred_point_camera_m,dtype=float)
            if pref.shape==(3,) and np.all(np.isfinite(pref)) and abs(float((pref-p)@n))<=.035:
                pref_uv=(pref-p)@basis
                pref_ij=cells(pref_uv)
                px_,py_=int(pref_ij[0]),int(pref_ij[1])
                # Compare candidate cells in 3D as well as grid position; the
                # coordinate basis and plane origin can jitter frame to frame.
                if 0<=px_<nx and 0<=py_<ny:
                    yy,xx=np.nonzero(eligible_safe)
                    if yy.size:
                        uv_centers=lo+(np.column_stack((xx,yy))-1+.5)*params.grid_m
                        dist=np.linalg.norm(uv_centers-pref_uv,axis=1)
                        j=int(np.argmin(dist))
                        if dist[j]<=.046:  # <= 2 grid cells + tolerance
                            ix,iy=int(xx[j]),int(yy[j])
                            output['selection_method']='REVALIDATED_PREVIOUS_FREE_CELL'
                            output['preferred_point_revalidated']=True
        except (ValueError,TypeError):
            pass
    uv=lo+(np.array([ix,iy],dtype=float)-1+.5)*params.grid_m
    point=p+uv[0]*axes[0]+uv[1]*axes[1]
    point=point-n*float((point-p)@n)
    output['candidate_point_camera_m']=[round(float(q),4) for q in point]
    output['candidate_pixel_xy']=[int(round(k.fx*point[0]/point[2]+k.cx)),
                                   int(round(k.fy*point[1]/point[2]+k.cy))] if point[2]>.05 else None
    output['candidate_edge_clearance_m']=round(float(edge_distance[iy,ix]),3)
    output['candidate_obstacle_clearance_m']=(None if not np.any(occupied) else round(float(obstacle_distance[iy,ix]),3))
    output['status']='FREE_PATCH_CANDIDATE_UNVERIFIED'
    output['reason']='GEOMETRY_ONLY_NO_ARM_CHECK'
    output['confidence_note']='Visibility and geometric clearance only; transparent objects, camera motion and arm reach are unverified.'
    return output


def analyze_placement(depth_m, k:Intrinsics, floor_ref:dict, *, params=None, height_min=.58,height_max=1.15,
                      preferred_point_camera_m=None,additional_blocked_image_mask=None,
                      surface_anchor=None,probe_point_camera_m=None):
    params=(params or PlacementParams()).validate()
    # Preserve vetted v7A.1 floor & support-surface safety gates.
    base=analyze(depth_m,k,floor_ref,stride=params.stride,
                 min_height_m=height_min,max_height_m=height_max,
                 min_clearance_m=.105)
    out=dict(schema=SCHEMA,source_geometry_schema=base['schema'],
             status='NO_SAFE_CANDIDATE',reason=base['reason'],
             floor_reference_confirmed=base['visible_floor_confirmed'],
             geometric_surface_count=len(base['surface_candidates']),
             surface_assessments=[],primary_candidate=None,
             automatic_table_recognition=False,table_verified=False,
             object_identity_verified=False,placement_ready=False,
             navigation_ready=False,arm_safe=False,nav_goal=None,map_pose=None,
             frame_id=k.frame_id,camera_frame_only=True,
             stationary_camera_required=True,
             geometry_debug=base.get('geometry_debug',{}),
             surface_anchor_status='UNANCHORED_REJECTED' if surface_anchor is None else 'NO_ANCHOR_MATCH',
             anchor_matched_surface_count=0)
    if not base['surface_candidates']:
        return out
    if surface_anchor is None:
        out['reason']='MISSING_OPERATOR_TABLE_ANCHOR'
        return out
    xyz,idx,shape=optical_xyz(depth_m,k,stride=params.stride)
    for c in base['surface_candidates'][:params.max_surfaces]:
        match=compare_surface_to_anchor(c,surface_anchor)
        if not match['accepted']:
            out['surface_assessments'].append(dict(
                surface_id=c['ephemeral_candidate_id'],
                surface_height_m=c['height_above_floor_m'],
                observed_image_bbox_xyxy=c['observed_image_bbox_xyxy'],
                status='REJECTED_NON_TARGET_SURFACE',
                reason='SURFACE_DOES_NOT_MATCH_OPERATOR_ANCHOR',
                anchor_match=match,placement_ready=False,
                candidate_point_camera_m=None))
            continue
        out['anchor_matched_surface_count']+=1
        assessment=_assess_surface(xyz,idx,shape,k,c,params,preferred_point_camera_m=preferred_point_camera_m,
                                   additional_blocked_image_mask=additional_blocked_image_mask,
                                   probe_point_camera_m=probe_point_camera_m)
        assessment['anchor_match']=match
        out['surface_assessments'].append(assessment)
    if not out['anchor_matched_surface_count']:
        out['reason']='NO_SURFACE_MATCHES_OPERATOR_ANCHOR'
        return out
    out['surface_anchor_status']='MATCHED'
    probe_assessments=[a.get('reference_probe') for a in out['surface_assessments']
                       if a.get('reference_probe') is not None]
    out['reference_probe']=probe_assessments[0] if len(probe_assessments)==1 else (
        {'evaluated':False,'reason':'MULTIPLE_MATCHED_SURFACES_AMBIGUOUS','placement_ready':False}
        if len(probe_assessments)>1 else
        {'evaluated':False,'reason':'NO_PROBE_ASSESSMENT','placement_ready':False})
    good=[a for a in out['surface_assessments'] if a['status']=='FREE_PATCH_CANDIDATE_UNVERIFIED']
    # Prefer a geometrically revalidated prior region across observed support surfaces.
    # Otherwise retain v7A.2 surface ranking; NEVER imply semantic table identity.
    if good:
        good.sort(key=lambda a: (not a.get('preferred_point_revalidated',False),))
        out['primary_candidate']=good[0]
        out['status']='FREE_PATCH_CANDIDATE_UNVERIFIED'
        out['reason']='SUPPORT_AREA_WITH_VISION_ONLY_CLEARANCE'
    else:
        out['reason']='ALL_SURFACES_FAIL_PLACEMENT_CLEARANCE'
    return out


class CandidateTemporalGate:
    def __init__(self,required_frames=4,max_jump_m=.09):
        self.required_frames=int(required_frames)
        self.max_jump_m=float(max_jump_m)
        self._last=None;self._count=0;self._frame_id=None

    def update(self,result):
        p=result.get('primary_candidate')
        if not p or p.get('candidate_point_camera_m') is None:
            self._last=None;self._count=0;self._frame_id=None
            return False
        pt=np.asarray(p['candidate_point_camera_m'],float)
        tag=(result.get('frame_id'),round(float(p['surface_height_m']),1))
        if self._last is not None and self._frame_id==tag and np.linalg.norm(pt-self._last)<=self.max_jump_m:
            self._count+=1
        else:
            self._count=1
        self._last=pt;self._frame_id=tag
        return self._count>=self.required_frames


class PlacementContinuityTracker:
    """Fixed-camera lock, only from current-frame, revalidated safe grid cells.

    Candidate XYZ is ALWAYS provisional. This tracker performs no robot safety,
    TF, arm reachability, object recognition, or temporal obstacle reconstruction.
    """
    def __init__(self,required_frames=4,max_step_m=.06,max_surface_height_change_m=.045):
        if required_frames<2 or max_step_m<=0 or max_surface_height_change_m<=0:
            raise ValueError('INVALID_TRACKER_PARAMETERS')
        self.required_frames=required_frames
        self.max_step_m=max_step_m
        self.max_surface_height_change_m=max_surface_height_change_m
        self.previous_point=None
        self.previous_height=None
        self.previous_frame=None
        self.consecutive=0
        self.reset_count=0

    @property
    def preferred_point_camera_m(self):
        return None if self.previous_point is None else self.previous_point.copy().tolist()

    def reset(self):
        self.previous_point=None
        self.previous_height=None
        self.previous_frame=None
        self.consecutive=0
        self.reset_count+=1

    def update(self,result):
        candidate=result.get('primary_candidate')
        meta={'selection_state':'NO_CURRENT_SAFE_CANDIDATE',
              'stable_candidate_this_frame':False,
              'stable_point_camera_m':None,
              'consecutive_verified_frames':0,
              'candidate_moved_m':None,
              'placement_ready':False,
              'arm_safe':False,
              'camera_frame_only':True}
        if not candidate or not candidate.get('candidate_point_camera_m'):
            self.reset()
            return meta
        point=np.asarray(candidate['candidate_point_camera_m'],float)
        frame=result.get('frame_id')
        height=float(candidate['surface_height_m'])
        if point.shape!=(3,) or not np.all(np.isfinite(point)) or not np.isfinite(height):
            self.reset()
            return meta
        if self.previous_point is not None:
            delta=float(np.linalg.norm(point-self.previous_point))
            meta['candidate_moved_m']=round(delta,4)
            same=(self.previous_frame==frame and
                  abs(height-self.previous_height)<=self.max_surface_height_change_m and
                  delta<=self.max_step_m and
                  bool(candidate.get('preferred_point_revalidated',False)))
        else:
            same=False
        if same:
            self.consecutive+=1
        else:
            self.consecutive=1
            if self.previous_point is not None:
                self.reset_count+=1
        self.previous_point=point
        self.previous_frame=frame
        self.previous_height=height
        meta['consecutive_verified_frames']=self.consecutive
        if self.consecutive>=self.required_frames:
            meta['selection_state']='STABLE_VISION_CANDIDATE_UNVERIFIED'
            meta['stable_candidate_this_frame']=True
            # Keep the candidate that was checked against this very frame,
            # NOT a cached point or a smoothed point that may lie in an obstacle.
            meta['stable_point_camera_m']=point.tolist()
        else:
            meta['selection_state']='ACQUIRING_CURRENT_SAFE_REGION'
        return meta
