#!/usr/bin/env python3
"""Choose a visible tabletop crop from a saved full-resolution preview.

The chosen coordinates apply only when the RGB capture resolution AND camera
pose are unchanged. The black top banner is not image content to select.
"""
from pathlib import Path
import argparse
import cv2

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--image',required=True,help='Existing PNG/JPG preview')
a=p.parse_args()
path=Path(a.image).expanduser()
frame=cv2.imread(str(path))
if frame is None: p.error(f'Cannot read {path}')
h,w=frame.shape[:2]
print(f'Preview dimensions: {w}x{h}')
print('Select only the VISIBLE tabletop; avoid legs, floor, people and black status banner.')
print('Keep camera pose and capture resolution fixed for the subsequent live test.')
rect=cv2.selectROI('TABLETOP ROI - ENTER to finish / C to cancel',frame,False,False)
cv2.destroyAllWindows()
x,y,width,height=(int(v) for v in rect)
if width<8 or height<8:
    raise SystemExit('ROI cancelled or too narrow. Raise camera/angle it downward so tabletop is visible.')
print(f'ROI_PIXEL_COORDS={x},{y},{x+width},{y+height}')
if height<35:
    print('WARNING: Visible tabletop is very thin (<35 pixels). Raise camera and tilt down before plane testing.')
