#!/usr/bin/env python3
"""Select a known empty tabletop using saved v7A.4.1 aligned-depth samples."""
import argparse,json
from surface_anchor_v7a42 import make_anchor

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--empty-samples',required=True,help='results/v7a41_empty_05/debug_depth')
    p.add_argument('--floor-reference',required=True)
    p.add_argument('--rgb-reference',required=True)
    p.add_argument('--rgb-reference-meta',required=True)
    p.add_argument('--target-pixel',type=int,nargs=2,required=True,metavar=('X','Y'),
                   help='Pixel inside tabletop green rectangle, not background yellow rectangle')
    p.add_argument('--out',required=True)
    p.add_argument('--height-min',type=float,default=.66)
    p.add_argument('--height-max',type=float,default=.82)
    a=p.parse_args()
    result=make_anchor(a.empty_samples,a.floor_reference,a.rgb_reference,a.rgb_reference_meta,
                       a.out,a.target_pixel,height_min=a.height_min,height_max=a.height_max)
    print('ANCHOR_SAVED',a.out)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
