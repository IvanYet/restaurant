#!/usr/bin/env python3
"""Read-only handoff manifest audit; verifies files, NOT physical camera installation."""
import csv,hashlib,json,sys
from pathlib import Path
base=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
a=json.loads((base/'data/v7b0_handoff_audit.json').read_text())
b=json.loads((base/'data/v7b0_uploaded_zip_audit.json').read_text())
assert a['calibration_sha256']==b['calibration_sha256'] and a['runs']==b['runs'], 'Audits disagree'
with (base/'data/v7b0_camera_observations.csv').open(newline='') as f: rows=list(csv.DictReader(f))
assert len(rows)==136,'Wrong CSV row count'
assert all(r['camera_frame_id']=='camera_color_optical_frame' for r in rows)
assert all(not r['robot_x_m'] and not r['robot_y_m'] and not r['robot_z_m'] for r in rows)
assert all(str(r['arm_safe']).lower()=='false' and str(r['placement_ready']).lower()=='false' for r in rows)
for rel,expected in a['calibration_sha256'].items():
 p=base/'code/restaurant_tabletop_v7b0/perception_v7a48'/rel
 assert p.is_file(),f'Missing config {rel}'
 actual=hashlib.sha256(p.read_bytes()).hexdigest()
 assert actual==expected,f'CALIBRATION HASH MISMATCH: {rel}'
print('HANDOFF_OK: two audits agree; 136 camera-optical-frame rows; all robot coordinates blank.')
print('CALIBRATION_HASHES_OK: 4 saved config files match recorded audit.')
print('SCOPE: read-only offline/vision diagnostics. NOT validated robot coordinates or arm-safe placement.')
