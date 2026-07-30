import unittest

import numpy as np

from DeepLungMet.detection.box_ops import (
    decode_detection_boxes,
    nonmaximum_suppression,
)


class BoxOpsTest(unittest.TestCase):
    def test_decode_zero_regression(self):
        outputs = np.zeros((1, 7), dtype=np.float32)
        indices = np.array([[0, 0, 0, 0]], dtype=np.int32)
        boxes = decode_detection_boxes(
            outputs,
            indices,
            image_origin=(0, 0, 0),
            image_spacing=(1, 1, 1),
            down_ratio=2,
            anchor_sizes=((4, 4, 4),),
        )
        np.testing.assert_allclose(boxes[0], (0, 1, 1, 1, 4, 4, 4))

    def test_iou_nms(self):
        boxes = np.array(
            [
                (0.9, 0, 0, 0, 2, 2, 2),
                (0.8, 0.2, 0, 0, 2, 2, 2),
                (0.7, 5, 5, 5, 2, 2, 2),
            ],
            dtype=np.float64,
        )
        output = nonmaximum_suppression(
            boxes,
            option=1,
            overlap_threshold=0.1,
        )
        self.assertEqual(len(output), 2)
        np.testing.assert_allclose(output[:, 0], (0.9, 0.7))
