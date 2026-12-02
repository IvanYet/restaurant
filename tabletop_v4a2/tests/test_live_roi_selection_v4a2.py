"""Protect actual-frame ROI coordinates from wrong scales, dimensions and mode errors."""
import sys
import unittest
from pathlib import Path
import numpy as np
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from restaurant_table_v4 import get_args, TableDetector, validate_live_roi

class LiveROISelectionTests(unittest.TestCase):
    def test_roi_is_exact_pixel_coordinates_not_scaled(self):
        self.assertEqual(validate_live_roi((13,215,307,58),(480,640,3)),(13,215,320,273))
        self.assertEqual(validate_live_roi((26,430,614,116),(960,1280,3)),(26,430,640,546))
    def test_roi_rejects_mismatch_and_banner(self):
        for roi in ((10,20,100,40),(10,220,100,0),(630,200,30,50),(-1,200,50,40)):
            with self.subTest(roi=roi),self.assertRaises(ValueError):
                validate_live_roi(roi,(480,640,3))
    def test_no_yolo_and_correct_pixel_bbox(self):
        args=get_args(['--ros','--view','--select-roi-live'])
        with patch.dict(sys.modules,{'ultralytics':None}):
            det=TableDetector(args)
        frame=np.zeros((480,640,3),dtype=np.uint8)
        self.assertEqual(det.detect(frame),[])
        self.assertEqual(det.set_live_roi((13,215,307,58),frame.shape,1234.5),(13,215,320,273))
        self.assertEqual(det.live_roi_shape,(640,480))
        self.assertEqual(det.live_roi_capture_stamp,1234.5)
        self.assertEqual(det.detect(frame)[0]['bbox'],[13,215,320,273])
        with self.assertRaisesRegex(RuntimeError,'CAMERA_RESOLUTION_CHANGED'):
            det.detect(np.zeros((720,1280,3),dtype=np.uint8))
    def test_live_roi_mode_must_have_view_and_no_old_roi(self):
        invalid=[['--ros','--select-roi-live'],['--ros','--view','--select-roi-live','--roi','1,2,3,4'],['--image','x.jpg','--view','--select-roi-live']]
        for argv in invalid:
            with self.subTest(argv=argv),self.assertRaises(SystemExit):
                get_args(argv)

if __name__=='__main__':unittest.main()
