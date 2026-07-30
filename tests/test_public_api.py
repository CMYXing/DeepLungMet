import csv
import tempfile
import unittest

from DeepLungMet import DeepLungMetPipeline
from DeepLungMet.pipeline import RESULT_FIELDS, save_results
from DeepLungMet.runtime import resolve_device


class PublicApiTest(unittest.TestCase):
    def test_public_import(self):
        self.assertTrue(callable(DeepLungMetPipeline))
        self.assertEqual(resolve_device("cpu").type, "cpu")

    def test_integer_device_ids_are_not_accepted(self):
        with self.assertRaises(ValueError):
            resolve_device(0)

    def test_saved_results_do_not_include_input_paths(self):
        result = {
            "image_path": "sensitive-input-path",
            "detection_probability": 0.9,
            "metastatic_probability": 0.7,
            "predicted_class": "metastatic",
            "x": 1.0,
            "y": 2.0,
            "z": 3.0,
            "width": 4.0,
            "height": 5.0,
            "depth": 6.0,
        }
        self.assertNotIn("image_path", RESULT_FIELDS)
        with tempfile.TemporaryDirectory() as directory:
            output = save_results([result], f"{directory}/predictions.csv")
            with output.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(list(rows[0]), RESULT_FIELDS)
        self.assertNotIn("image_path", rows[0])
