import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from restaurant_table_v4 import get_args,TableDetector,image_mode


class RunnerTests(unittest.TestCase):
    def test_diagnostic_image_mode_with_manual_roi(self):
        import cv2
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'frame.jpg'
            cv2.imwrite(str(src),np.full((100,150,3),200,dtype=np.uint8))
            args=get_args(['--image',str(src),'--roi','15,25,120,90',
                           '--out',str(Path(tmp)/'results')])
            image_mode(args)
            p=Path(tmp)/'results/table_summary.json'
            self.assertTrue(p.exists())
            self.assertTrue((Path(tmp)/'results/annotated.jpg').exists())
            obj=json.loads(p.read_text())
            self.assertEqual(obj['detected_table_rois'],1)
            self.assertFalse(obj['navigation_ready'])
            self.assertEqual(obj['candidates'][0]['reason'],'NO_ALIGNED_DEPTH_IN_IMAGE_MODE')

    def test_coco_table_class_select_without_model_download(self):
        class FakeYOLO:
            task='detect'
            names={0:'person',56:'chair',60:'dining table'}
            def __init__(self, name):self.source=name
            def predict(self, *args,**kwargs):
                self.kwargs=kwargs
                boxes=SimpleNamespace(xyxy=SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:np.array([[10.,20.,100.,90.]]))),
                    conf=SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:np.array([.8]))))
                return [SimpleNamespace(boxes=boxes)]
        fake=SimpleNamespace(YOLO=FakeYOLO)
        with patch.dict(sys.modules,{'ultralytics':fake}):
            args=get_args(['--image','nonexistent.jpg','--model','yolo11n.pt'])
            d=TableDetector(args)
            self.assertEqual(d.table_ids,[60])
            results=d.detect(np.zeros((96,128,3),dtype=np.uint8))
            self.assertEqual(len(results),1)
            self.assertEqual(results[0]['bbox'],[10.,20.,100.,90.])
            self.assertEqual(d.model.kwargs['classes'],[60])

    def test_pose_model_is_rejected(self):
        class FakeYOLO:
            task='pose';names={0:'person'}
            def __init__(self,path):pass
        with patch.dict(sys.modules,{'ultralytics':SimpleNamespace(YOLO=FakeYOLO)}):
            args=get_args(['--image','nonexistent.jpg','--model','yolo11n-pose.pt'])
            with self.assertRaises(RuntimeError):TableDetector(args)

if __name__=='__main__':unittest.main()
