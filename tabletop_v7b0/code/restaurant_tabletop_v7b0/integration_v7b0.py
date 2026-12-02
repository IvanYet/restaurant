#!/usr/bin/env python3
"""Read-only bridge-preparation audit for v7A.4.8, Python 3.10+ standard library.
No ROS publisher, no arm or navigation output.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import statistics
import sys
import zipfile
from pathlib import Path

CASES = ("empty", "opaque-on-point", "transparent-on-point", "restored")
RUN_FMT = "results/v7a48_{}_01"
KEY_FILES = (
    "config/floor_v7a46_new.json",
    "config/empty_table_v7a46_new.json",
    "config/operator_table_anchor_v7a46_new.json",
    "config/third_probe_v7a48_robust.json",
)

class ReadSource:
    def __init__(self, path):
        self.path=Path(path).expanduser().resolve()
        self.zip=None
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        if self.path.is_file():
            if not zipfile.is_zipfile(self.path):
                raise ValueError("Input must be a directory or ZIP archive")
            self.zip=zipfile.ZipFile(self.path)
            self.members=set(self.zip.namelist())
    def read(self, rel):
        rel=rel.lstrip("/")
        if self.zip:
            if rel not in self.members: raise FileNotFoundError(rel)
            return self.zip.read(rel)
        p=(self.path/rel).resolve()
        if not p.is_relative_to(self.path):
            raise ValueError("Invalid source path")
        return p.read_bytes()
    def json(self,rel): return json.loads(self.read(rel))
    def jsonl(self,rel):
        return [json.loads(s) for s in self.read(rel).decode("utf-8").splitlines() if s.strip()]

def is_xyz(value):
    return isinstance(value,(list,tuple)) and len(value)==3 and all(
        isinstance(x,(int,float)) and math.isfinite(x) for x in value)

def source_manifest(source):
    out={}
    for name in KEY_FILES:
        try:
            raw=source.read(name)
            out[name]=hashlib.sha256(raw).hexdigest()
        except FileNotFoundError:
            out[name]=None
    return out

def extract_records(source):
    result={}
    for case in CASES:
        location=RUN_FMT.format(case)
        records=source.jsonl(f"{location}/diagnostics.jsonl")
        summary=source.json(f"{location}/summary.json")
        result[case]=(records, summary)
    return result

def case_analysis(records,summary,case):
    paired=[d for d in records if d.get("capture_stamp_s") is not None]
    evaluated=[d for d in paired if (d.get("reference_probe") or {}).get("evaluated") is True]
    accepted=[d for d in evaluated if (d.get("reference_probe") or {}).get("probe_passes_current_clearance") is True]
    rejected=[d for d in evaluated if (d.get("reference_probe") or {}).get("probe_passes_current_clearance") is False]
    no_eval=[d for d in paired if (d.get("reference_probe") or {}).get("evaluated") is not True]
    stable=[d for d in paired if d.get("stable_candidate_this_frame") is True]
    frame_ids=sorted({d.get("frame_id") for d in paired if isinstance(d.get("frame_id"),str)})
    gaps=[d.get("rgb_depth_gap_ms") for d in paired if isinstance(d.get("rgb_depth_gap_ms"),(int,float))]
    heights=[d["primary_candidate"]["surface_height_m"] for d in paired
             if d.get("primary_candidate") and isinstance(d["primary_candidate"].get("surface_height_m"),(int,float))]
    points=[d.get("stable_point_camera_m") for d in stable if is_xyz(d.get("stable_point_camera_m"))]
    jumps=[math.dist(a,b) for a,b in zip(points,points[1:])]
    reasons=collections.Counter((d.get("reference_probe") or {}).get("reason","NOT_EVALUATED") for d in paired)
    no_anchor=sum(d.get("surface_anchor_status")=="NO_SURFACE_MATCHES_OPERATOR_ANCHOR" for d in paired)
    return {
      "scenario":case,"ticks":len(records),"paired":len(paired),
      "pair_fraction":round(len(paired)/len(records),4) if records else None,
      "probe_evaluated":len(evaluated),"probe_evaluation_coverage":round(len(evaluated)/len(paired),4) if paired else None,
      "probe_accepted":len(accepted),"probe_rejected":len(rejected),"probe_not_evaluated":len(no_eval),
      "acceptance_rate_evaluated":round(len(accepted)/len(evaluated),4) if evaluated else None,
      "stable_candidate_frames":len(stable),
      "stable_candidate_jumps_gt_5cm":sum(j>0.05 for j in jumps),
      "median_rgb_depth_stamp_gap_ms":statistics.median(gaps) if gaps else None,
      "median_fitted_table_height_m":round(statistics.median(heights),4) if heights else None,
      "frame_ids":frame_ids, "anchor_match_missing":no_anchor,
      "probe_reasons":dict(reasons),
      "assumption":"Vision-only geometric eligibility. Not semantic object recognition or arm safety."
    }

def generate_audit(source):
    cases=extract_records(source)
    details={k:case_analysis(*cases[k],k) for k in CASES}
    empty=details["empty"]; restored=details["restored"]
    opaque=details["opaque-on-point"]; transparent=details["transparent-on-point"]
    def enough(d):
        return d["probe_evaluation_coverage"] is not None and d["probe_evaluation_coverage"]>=0.90
    pass_empties=all(enough(d) and d["acceptance_rate_evaluated"]>=0.90 for d in (empty,restored))
    pass_occupied=all(enough(d) and d["probe_rejected"]==d["probe_evaluated"] and d["probe_evaluated"]>0
                    for d in (opaque,transparent))
    fps=set(f for c in details.values() for f in c["frame_ids"])
    return {
       "schema":"restaurant_v7b0_read_only_handoff",
       "source":str(source.path),
       "calibration_sha256":source_manifest(source),
       "camera_frame_ids":sorted(fps),
       "v7a48_challenge_pass":bool(pass_empties and pass_occupied),
       "v7b0_robot_integration_ready":False,
       "robot_transform_known":False,
       "robot_arm_safe":False,
       "runs":details,
       "limitations":[
           "All successful conditions are from a stationary camera and a specific table.",
           "Bottle rejection may follow loss of observed support instead of object classification.",
           "The saved table bbox is not verified full physical tabletop boundary.",
           "No measured base-to-camera extrinsics, TF verification, workspace reachability or collision checking.",
           "Exported points are camera_color_optical_frame observations only, NEVER arm targets.",
       ],
    }

def rows_for_export(source):
    cases=extract_records(source)
    rows=[]
    for scenario,(records,_) in cases.items():
        for tick,d in enumerate(records,1):
            if d.get("capture_stamp_s") is None: continue
            primary=d.get("primary_candidate") or {}
            selected=d.get("stable_point_camera_m")
            if not is_xyz(selected): selected=None
            probe=d.get("reference_probe") or {}
            candidate=primary.get("candidate_point_camera_m")
            if not is_xyz(candidate): candidate=None
            rows.append({
               "scenario":scenario,"tick":tick,
               "capture_stamp_s":d["capture_stamp_s"],
               "camera_frame_id":d.get("frame_id",""),
               "pair_stamp_gap_ms":d.get("rgb_depth_gap_ms"),
               "surface_id":primary.get("surface_id",""),
               "table_height_m":primary.get("surface_height_m"),
               "table_plane_rms_m":primary.get("base_plane_rms_m"),
               "anchor_status":d.get("surface_anchor_status",""),
               "selection_state":d.get("selection_state",""),
               "stable_candidate":bool(d.get("stable_candidate_this_frame")),
               "stable_x_m":selected[0] if selected else "",
               "stable_y_m":selected[1] if selected else "",
               "stable_z_m":selected[2] if selected else "",
               "provisional_x_m":candidate[0] if candidate else "",
               "provisional_y_m":candidate[1] if candidate else "",
               "provisional_z_m":candidate[2] if candidate else "",
               "probe_evaluated":bool(probe.get("evaluated")),
               "probe_clearance_passed":probe.get("probe_passes_current_clearance") if probe.get("evaluated") else "",
               "probe_reason":probe.get("reason",""),
               "robot_x_m":"","robot_y_m":"","robot_z_m":"",
               "pose_verified":False,"placement_ready":False,"arm_safe":False,
           })
    return rows

def validate_measured_transform(payload, expected_frame):
    if payload.get("operator_verified") is not True:
        raise ValueError("Transform must have operator_verified=true, after independent physical measurement")
    if payload.get("camera_frame_id")!=expected_frame:
        raise ValueError(f"Camera frame ID mismatch; expected {expected_frame!r}")
    if not payload.get("robot_base_frame_id") or payload["robot_base_frame_id"]==expected_frame:
        raise ValueError("A distinct nonempty base frame ID is required")
    if not payload.get("measurement_method") or payload["measurement_method"] in ("example","identity","unknown","guess"):
        raise ValueError("Physical measurement method is missing or invalid")
    if not payload.get("mounting_configuration_id"):
        raise ValueError("Specify camera mounting_configuration_id")
    matrix=payload.get("T_robot_base_from_camera_optical")
    if not isinstance(matrix,list) or len(matrix)!=4 or any(not isinstance(row,list) or len(row)!=4 for row in matrix):
        raise ValueError("Expected a 4x4 homogeneous matrix")
    flat=[v for row in matrix for v in row]
    if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in flat):
        raise ValueError("Matrix values must be finite numbers")
    if any(abs(a-b)>1e-6 for a,b in zip(matrix[3],[0,0,0,1])):
        raise ValueError("Last row must be [0,0,0,1]")
    R=[r[:3] for r in matrix[:3]]
    for i in range(3):
        for j in range(3):
            val=sum(R[k][i]*R[k][j] for k in range(3))
            if abs(val-(1.0 if i==j else 0.0))>0.005:
                raise ValueError("Rotation is not orthonormal")
    det=(R[0][0]*(R[1][1]*R[2][2]-R[1][2]*R[2][1])
        -R[0][1]*(R[1][0]*R[2][2]-R[1][2]*R[2][0])
        +R[0][2]*(R[1][0]*R[2][1]-R[1][1]*R[2][0]))
    if abs(det-1)>0.005:
        raise ValueError("Rotation determinant not +1")
    return matrix

def transform_preview(source, payload):
    audit=generate_audit(source)
    frames=audit["camera_frame_ids"]
    if len(frames)!=1:
        raise ValueError("Camera frame_id is missing or inconsistent")
    T=validate_measured_transform(payload, frames[0])
    rows=[]
    for row in rows_for_export(source):
        if row["stable_x_m"]=="" or not row["stable_candidate"]:
            continue
        pt=[float(row[f"stable_{axis}_m"]) for axis in "xyz"]
        base=[sum(T[i][j]*pt[j] for j in range(3))+T[i][3] for i in range(3)]
        rows.append({
          "scenario":row["scenario"],"capture_stamp_s":row["capture_stamp_s"],
          "camera_frame_id":frames[0],"robot_base_frame_id":payload["robot_base_frame_id"],
          "camera_xyz_m":pt,"base_xyz_m_math_preview_only":[round(x,5) for x in base],
          "transform_operator_verified":True,
          "robot_extrinsics_accuracy_measured":False,
          "pose_verified":False,"placement_ready":False,"arm_safe":False
        })
    return {
        "schema":"restaurant_v7b0_transform_math_preview_only",
        "transform_provenance":{k:payload.get(k) for k in
              ("camera_frame_id","robot_base_frame_id","mounting_configuration_id","measurement_method")},
        "transform_sha256":hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),
        "candidate_count":len(rows),"points":rows,
        "IMPORTANT":"Mathematical transform preview only; not an executable arm pose, not validated by physical target checks."}

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="action",required=True)
    for name in ("audit","export","transform-preview"):
        p=sub.add_parser(name)
        p.add_argument("--input",default="validation_data/v7a48",help="v7A.4.8 debug ZIP or extracted data root")
        p.add_argument("--out",required=True)
        if name=="transform-preview": p.add_argument("--transform",required=True)
    args=ap.parse_args(argv)
    source=ReadSource(args.input)
    out=Path(args.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    if args.action=="audit":
        data=generate_audit(source)
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
        for case,counts in data["runs"].items():
            print(f"{case}: paired={counts['paired']}/{counts['ticks']}, probe={counts['probe_evaluated']}/{counts['paired']}, accepted={counts['probe_accepted']}, rejected={counts['probe_rejected']}")
        print("CHALLENGE_PASS",data["v7a48_challenge_pass"])
    elif args.action=="export":
        rows=rows_for_export(source)
        with out.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else [])
            if rows: w.writeheader(); w.writerows(rows)
        print(f"EXPORTED {len(rows)} camera-frame diagnostic rows; robot xyz intentionally empty")
    else:
        data=transform_preview(source,json.loads(Path(args.transform).read_text()))
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
        print(f"PREVIEW_ONLY {data['candidate_count']} stable points; NO ARM/NAV")
    print("SAVED",out)

if __name__=="__main__":
    main()
