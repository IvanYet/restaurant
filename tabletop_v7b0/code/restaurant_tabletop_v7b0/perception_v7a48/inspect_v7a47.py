#!/usr/bin/env python3
"""Read-only report of optional third-point obstruction challenge."""
from __future__ import annotations
import json
from pathlib import Path
from inspect_v7a45 import check_run
SCENARIOS=('empty','opaque-on-point','transparent-on-point','restored')


def analyze(root='results'):
    root=Path(root)
    cases={}
    for name in SCENARIOS:
        path=root/f'v7a47_third_{name}_01'
        if not path.joinpath('diagnostics.jsonl').is_file():
            raise FileNotFoundError(f'MISSING_THIRD_POINT_RUN {path}')
        cases[name]=check_run(path,name)
    return {
        'schema':'v7a47_third_point_4case_report',
        'all_cases_completed':True,
        'all_cases_passed_descriptive_criterion':all(
            v['assessment'] in ('PASS_FULL_RUN_EMPTY_PROBE','PASS_CONSERVATIVE_PROBE_REJECTION_NOT_OBJECT_RECOGNITION')
            for v in cases.values()),
        'cases':cases,
        'this_is_not_object_recognition':True,
        'requires_operator_confirmed_bottle_base_over_third_probe':True,
        'arm_safe':False,'placement_ready':False,'nav_ready':False,
    }

if __name__=='__main__':
    result=analyze()
    dest=Path('results/v7a47_third_point_report.json')
    dest.write_text(json.dumps(result,indent=2)+'\n')
    for name,c in result['cases'].items():
        f=c['full_run']
        print(name,':',c['assessment'], 'paired',f['paired_frames'],
              'evaluated',f['evaluated_frames'], 'accepted',f['accepted'],
              'rejected',f['rejected'], 'no_anchor_match',f['no_anchor_match'])
    print('ALL_CASES_PASSED',result['all_cases_passed_descriptive_criterion'])
    print('SAVED',dest)
