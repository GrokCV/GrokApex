import unittest

import numpy as np

from evaluate import summarize
from tools import point_evaluator as pe


class PointTests(unittest.TestCase):
    def test_priority_and_radius(self):
        row = dict(image_id=1, targets=[dict(target_id=1, hull_center_xy=[0, 0])],
                   regions=pe.index_regions([("circle", (0, 0), 16)]))
        items = [dict(point_xy=[x, 0], score=1 - i / 10, prediction_id=i)
                 for i, x in enumerate([8, 0, 9, 17])]
        self.assertEqual([e["kind"] for e in pe.image_events(row, items, 8)],
                         ["tp", "fp_duplicate", "ignored", "fp"])

    def test_tied_confidence_threshold(self):
        # A TP and an FP tied for first place exceed the one-image FPPI budget together.
        report = summarize(np.array([1, 0]), np.array([1]), 1, 1)
        self.assertEqual(report["recall_at_0_1_fppi"], 0)
        self.assertEqual(report["ap"], 100)

    def test_empty_predictions(self):
        report = summarize(np.array([], dtype=int), np.array([], dtype=int), 1, 1)
        self.assertEqual(report["ap"], 0)
        self.assertEqual(report["recall_at_0_1_fppi"], 0)
