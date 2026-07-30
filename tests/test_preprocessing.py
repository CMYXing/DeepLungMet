import unittest

import numpy as np
import SimpleITK as sitk

from DeepLungMet.detection.preprocessing import (
    automatic_lung_mask,
    image_world_bounds,
    mask_world_bounds,
)


class PreprocessingTest(unittest.TestCase):
    def test_image_world_bounds(self):
        image = sitk.Image((10, 20, 30), sitk.sitkFloat32)
        image.SetSpacing((0.5, 1.0, 2.0))
        image.SetOrigin((-1.0, 2.0, 3.0))
        lower, upper = image_world_bounds(image)
        np.testing.assert_allclose(lower, (-1.0, 2.0, 3.0))
        np.testing.assert_allclose(upper, (4.0, 22.0, 63.0))

    def test_automatic_lung_mask_removes_outside_air(self):
        z, y, x = np.ogrid[:48, :48, :48]
        array = np.full((48, 48, 48), -1000.0, dtype=np.float32)
        body = (x - 24) ** 2 + (y - 24) ** 2 < 21**2
        array[body.repeat(48, axis=0)] = 0.0
        left = (x - 17) ** 2 + (y - 24) ** 2 + (z - 24) ** 2 < 8**2
        right = (x - 31) ** 2 + (y - 24) ** 2 + (z - 24) ** 2 < 8**2
        array[left | right] = -800.0
        image = sitk.GetImageFromArray(array)
        mask = automatic_lung_mask(
            image,
            target_spacing_mm=1.0,
            minimum_volume_mm3=100.0,
        )
        self.assertIsNotNone(mask)
        mask_array = sitk.GetArrayFromImage(mask)
        self.assertEqual(int(mask_array[0, 0, 0]), 0)
        self.assertGreater(int(mask_array.sum()), 1000)
        lower, upper = mask_world_bounds(mask)
        self.assertTrue(np.all(lower > 5))
        self.assertTrue(np.all(upper < 43))
