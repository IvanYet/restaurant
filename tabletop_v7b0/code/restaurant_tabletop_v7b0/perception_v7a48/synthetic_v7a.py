"""Synthetic RGB-D fixtures with known floor/table/obstacle geometry (not real D455 validation)."""
from __future__ import annotations
import numpy as np
from geometry_v7a import Intrinsics,plane_axes


def synthetic_scene(*,table=True,object_on_table=False,second_table=False,
                    chair_only=False,camera=None,tilt_deg=35.,height_m=1.35,
                    random_seed=1):
    k=camera or Intrinsics(320,240,260.,260.,160.,120.)
    theta=np.deg2rad(tilt_deg)
    n=np.array([0.,-np.cos(theta),-np.sin(theta)])
    floor_d=height_m
    # rays, optical camera-frame
    v,u=np.mgrid[:k.height,:k.width]
    ray=np.stack(((u-k.cx)/k.fx,(v-k.cy)/k.fy,np.ones_like(u)),axis=-1)
    den=np.einsum('ijk,k->ij',ray,n)
    floor_z=np.divide(-floor_d,den,out=np.full_like(den,np.nan),where=den<-.01)
    depth=np.where((floor_z>.35)&(floor_z<4.5),floor_z,np.nan)
    table_height=.46 if chair_only else .76
    top_d=floor_d-table_height
    tz=np.divide(-top_d,den,out=np.full_like(den,np.nan),where=den<-.01)
    pt=ray*tz[...,None]
    axis1,axis2=plane_axes(n)
    center=np.array([0.,0.,1.])*float(-top_d/(n[2]))
    ucoord=np.einsum('ijk,k->ij',pt-center,axis1)
    vcoord=np.einsum('ijk,k->ij',pt-center,axis2)
    mask=(np.abs(ucoord+.23)<.44)&(np.abs(vcoord+.04)<.38)&(tz>.35)&(tz<4.5)
    if second_table:
        mask |= (np.abs(ucoord-.66)<.38)&(np.abs(vcoord+.04)<.37)&(tz>.35)&(tz<4.5)
    if table or chair_only:
        depth=np.where(mask & (tz<depth),tz,depth)
    if object_on_table and table:
        object_d=top_d-.14
        oz=np.divide(-object_d,den,out=np.full_like(den,np.nan),where=den<-.01)
        op=ray*oz[...,None]
        ou=np.einsum('ijk,k->ij',op-center,axis1)
        ov=np.einsum('ijk,k->ij',op-center,axis2)
        obstacle=(np.abs(ou+.23)<.13)&(np.abs(ov+.04)<.13)&mask
        depth=np.where(obstacle & (oz<depth),oz,depth)
    rng=np.random.default_rng(random_seed)
    depth=np.where(np.isfinite(depth),depth+rng.normal(0,.0015,depth.shape),np.nan)
    return depth.astype(np.float32),k,n,floor_d
