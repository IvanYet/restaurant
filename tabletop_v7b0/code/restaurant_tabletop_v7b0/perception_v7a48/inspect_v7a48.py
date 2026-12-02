#!/usr/bin/env python3
"""Read-only audit of the v7A.4.8 third-point replacement challenge."""
from __future__ import annotations
import json
from pathlib import Path
from inspect_v7a45 import check_run
NAMES=('empty','opaque-on-point','transparent-on-point','restored')

def analyze(root='results'):
    root=Path(root);rows={}
    for case in NAMES:
        p=root/f'v7a48_{case}_01'
        if not (p/'diagnostics.jsonl').is_file():raise FileNotFoundError(f'MISSING_TEST:{p}')
        rows[case]=check_run(p,case)
    return dict(schema='v7a48_third_point_replacement_live_audit',cases=rows,
                all_passed=all(r['assessment'] in (
                    'PASS_FULL_RUN_EMPTY_PROBE','PASS_CONSERVATIVE_PROBE_REJECTION_NOT_OBJECT_RECOGNITION')
                    for r in rows.values()),
                caveats=['No arm safety or robot frame validation',
                         'Transparent bottle rejected != transparent object reliably recognized'],
                read_only=True,placement_ready=False)

if __name__=='__main__':
    r=analyze();p=Path('results/v7a48_report.json');p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(r,indent=2)+'\n')
    for k,v in r['cases'].items():
        a=v['full_run']
        print(k,v['assessment'],'paired',a['paired_frames'],'evaluated',a['evaluated_frames'],
              'accepted',a['accepted'],'rejected',a['rejected'],'anchor_missing',a['no_anchor_match'])
    print('ALL_PASSED',r['all_passed']);print('REPORT_SAVED',p)
