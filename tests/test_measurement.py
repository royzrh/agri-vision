import unittest
import numpy as np
from agri_vision.measurement import metric_depth, measure_box


class MeasurementTests(unittest.TestCase):
    def test_depth_scale_and_invalid(self):
        z = metric_depth(np.array([[0, 1000, 1200]], dtype=np.uint16), 0.5)
        self.assertTrue(np.isnan(z[0,0]))
        self.assertEqual(z[0,1], 500)
        self.assertEqual(z[0,2], 600)

    def test_bad_scale(self):
        with self.assertRaises(ValueError):
            metric_depth(np.zeros((2,2)), 0)

    def test_box_geometry_and_invalid_center(self):
        z = np.full((100,100), 500.0)
        z[50,50] = np.nan
        m = measure_box(z, [10,20,90,80], 500,500)
        self.assertEqual(m.distance_mm, 500)
        self.assertEqual(m.width_mm, 80)
        self.assertEqual(m.height_mm, 60)

    def test_missing_depth_not_zero(self):
        m = measure_box(np.full((20,20), np.nan), [0,0,20,20], 500,500)
        self.assertIsNone(m.distance_mm)
        self.assertIsNone(m.width_mm)

    def test_mask_and_invalid_intrinsics(self):
        z = np.full((20,20), 2000.)
        mask = np.zeros((20,20), bool)
        mask[3:6,3:6] = True
        z[mask] = 400.
        m = measure_box(z, [0,0,20,20], None,500,mask)
        self.assertEqual(m.distance_mm, 400)
        self.assertIsNone(m.width_mm)
        self.assertEqual(m.height_mm, 16)

    def test_outside_box(self):
        self.assertIsNone(measure_box(np.ones((10,10))*500,[11,11,15,15],500,500).distance_mm)


if __name__ == "__main__":
    unittest.main()
