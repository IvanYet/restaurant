"""Regression checks for the new-view v7A.4.6 dependency ordering."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

class TestNewViewLauncher(unittest.TestCase):
    def test_anchored_baseline_provides_required_probe(self):
        s = (ROOT / 'run_v7a46_newview.sh').read_text()
        branch = s.split(' anchor-baseline)', 1)[1].split(' make-main-probe)', 1)[0]
        self.assertIn('--table-anchor "$ANCHOR" --target-probe "$BOOT"', branch)
        self.assertIn('run make-bootstrap first', branch)

    def test_bootstrap_is_generated_from_new_view(self):
        s = (ROOT / 'rebase_newview_v7a46.py').read_text()
        self.assertIn('def create_bootstrap_probe()', s)
        self.assertIn("frames=BASE/'debug_depth'", s)
        self.assertIn("audit['probe_fraction']<.9", s)
        self.assertIn('BOOTSTRAP_IS_TEMPORARY', s)

if __name__=='__main__':
    unittest.main()
