"""RGB image-to-observed-support *contact hypothesis* tests."""
import unittest
import numpy as np
from placement_v7a42 import _rgb_near_support_contact_cells

class TestRgbContact(unittest.TestCase):
    def setUp(self):
        # Rendered tabletop image bbox (60,80)-(160,125): two rows of
        # observed support samples, each assigned to a 2cm planar grid.
        xs=np.arange(60,161,4)
        ys=np.array([80,84,88,92,96,100,104,108,112,116,120,124])
        self.support_pixels=np.array([(x,y) for y in ys for x in xs],dtype=int)
        self.support_cells=np.array([((x-60)//4+1,(y-80)//4+1)
                                     for x,y in self.support_pixels],dtype=int)
        self.observed=np.zeros((18,30),np.uint8)
        self.observed[self.support_cells[:,1],self.support_cells[:,0]]=1
        self.kw=dict(shape=(40,50),stride=4,support_pixels_xy=self.support_pixels,
                     support_grid_xy=self.support_cells,observed_grid=self.observed,
                     bbox_xyxy=[60,80,160,125],grid_m=.02)

    def _run(self,rectangle):
        m=np.zeros((160,210),np.uint8)
        x0,y0,x1,y1=rectangle
        m[y0:y1+1,x0:x1+1]=1
        return _rgb_near_support_contact_cells(m,**self.kw)

    def test_tall_object_ending_just_above_rear_edge(self):
        mask,count,cells=self._run((105,20,121,79))
        self.assertEqual(count,1)
        self.assertGreater(cells,0)
        self.assertTrue(mask.any())

    def test_object_bottom_on_table(self):
        _,count,cells=self._run((105,35,121,90))
        self.assertEqual(count,1)
        self.assertGreater(cells,0)

    def test_high_background_change_not_projected(self):
        mask,count,cells=self._run((105,10,121,35))
        self.assertEqual(count,0)
        self.assertEqual(cells,0)
        self.assertEqual(mask.sum(),0)

    def test_side_background_change_not_projected(self):
        _,count,cells=self._run((2,20,19,79))
        self.assertEqual(count,0)
        self.assertEqual(cells,0)

    def test_small_cluster_filtered(self):
        _,count,cells=self._run((105,72,106,79))
        self.assertEqual(count,0)
        self.assertEqual(cells,0)

    def test_changed_blob_below_table_does_not_project(self):
        _,count,cells=self._run((105,130,121,155))
        self.assertEqual(count,0)
        self.assertEqual(cells,0)

    def test_empty_image_is_unblocked(self):
        m=np.zeros((160,210),np.uint8)
        out,count,cells=_rgb_near_support_contact_cells(m,**self.kw)
        self.assertEqual(int(out.sum()),0)
        self.assertEqual(count,0)
        self.assertEqual(cells,0)

    def test_wrong_mask_dimension_rejected(self):
        with self.assertRaises(ValueError):
            _rgb_near_support_contact_cells(np.zeros((4,4,3),np.uint8),**self.kw)

if __name__=='__main__':unittest.main()
