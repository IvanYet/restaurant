import contextlib
import io
import unittest
from restaurant_tabletop_v7a41 import parse_args

BASE = ['--ros', '--mode', 'capture-reference',
        '--floor-reference', 'config/floor_v7a41_02.json',
        '--rgb-reference', 'config/empty_table_rgb_v7a41_04.png',
        '--rgb-reference-meta', 'config/empty_table_rgb_v7a41_04.json']

class TestReferenceCaptureCLI(unittest.TestCase):
    def test_default_remains_strict(self):
        args = parse_args(BASE)
        self.assertEqual(args.reference_max_noise_cells, 0)
        self.assertFalse(args.confirm_empty_reference)

    def test_explicit_operator_confirmed_capture_tolerance(self):
        args = parse_args(BASE + ['--reference-max-noise-cells', '8', '--confirm-empty-reference'])
        self.assertEqual(args.reference_max_noise_cells, 8)
        self.assertTrue(args.confirm_empty_reference)

    def test_tolerance_without_confirmation_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                parse_args(BASE + ['--reference-max-noise-cells', '8'])
        self.assertEqual(raised.exception.code, 2)

    def test_tolerance_in_normal_detection_is_rejected(self):
        detect_args = BASE.copy()
        detect_args[detect_args.index('capture-reference')] = 'detect'
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                parse_args(detect_args + ['--reference-max-noise-cells', '8', '--confirm-empty-reference'])
        self.assertEqual(raised.exception.code, 2)

    def test_upper_threshold_is_bounded(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                parse_args(BASE + ['--reference-max-noise-cells', '13', '--confirm-empty-reference'])
        self.assertEqual(raised.exception.code, 2)
