import json, tempfile, unittest
from pathlib import Path
from inspect_v7a45 import check_run, audit

class TestReporting(unittest.TestCase):
    def write(self, root, case, series):
        p = Path(root)/f'v7a45_{case}_01'
        p.mkdir(parents=True, exist_ok=True)
        rows=[]
        for eligible, reason in series:
            rows.append(dict(rgb_pairing_status='PAIRED_RGB_DEPTH',status=('FREE_PATCH_CANDIDATE_UNVERIFIED' if eligible else 'NO_SAFE_CANDIDATE'),reason=reason,
               reference_probe={'evaluated':True,'probe_passes_current_clearance':eligible,'reason':reason}))
        (p/'diagnostics.jsonl').write_text('\n'.join(json.dumps(x) for x in rows))
        return p

    def test_all_eligible_full(self):
        with tempfile.TemporaryDirectory() as t:
            path=self.write(t,'empty',[(True,'PROBE_PASSES_CURRENT_GEOMETRY_ONLY')]*35)
            x=check_run(path,'empty');self.assertEqual(x['assessment'],'PASS_FULL_RUN_EMPTY_PROBE')
            self.assertEqual(x['full_run']['accepted'],35)

    def test_transient_recovery_explicit(self):
        with tempfile.TemporaryDirectory() as t:
            path=self.write(t,'restored',[(False,'PROBE_FAILS_CURRENT_CLEARANCE')]*5+[(True,'PROBE_PASSES_CURRENT_GEOMETRY_ONLY')]*30)
            x=check_run(path,'restored')
            self.assertEqual(x['assessment'],'PASS_SETTLED_RECOVERY_ONLY_FULL_RUN_BELOW_TARGET')
            self.assertEqual(x['full_run']['accepted'],30)
            self.assertEqual(x['settled_paired_frames']['accepted'],30)
            self.assertEqual(x['full_run']['rejected'],5)

    def test_occupied_is_not_object_recognition(self):
        with tempfile.TemporaryDirectory() as t:
            path=self.write(t,'transparent-on-point',[(False,'PROBE_NOT_ON_CURRENT_OBSERVED_SUPPORT')]*35)
            x=check_run(path,'transparent-on-point')
            self.assertEqual(x['assessment'],'PASS_CONSERVATIVE_PROBE_REJECTION_NOT_OBJECT_RECOGNITION')
            self.assertFalse(x['transparent_object_recognition_verified'])

    def test_off_point_is_diagnostic_only(self):
        with tempfile.TemporaryDirectory() as t:
            path=self.write(t,'opaque-away',[(False,'PROBE_FAILS_CURRENT_CLEARANCE')]*35)
            x=check_run(path,'opaque-away');self.assertIn('DIAGNOSTIC_ONLY',x['assessment'])

    def test_short_recording_inconclusive(self):
        with tempfile.TemporaryDirectory() as t:
            path=self.write(t,'empty',[(True,'PROBE_PASSES_CURRENT_GEOMETRY_ONLY')]*10)
            x=check_run(path,'empty');self.assertTrue(x['assessment'].startswith('INCONCLUSIVE'))

    def test_no_results_fails_loudly(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(FileNotFoundError):audit(t)

if __name__=='__main__':unittest.main()
