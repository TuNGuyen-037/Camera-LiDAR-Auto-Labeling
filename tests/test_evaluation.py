import unittest

import numpy as np

from src.evaluation import average_precision_101, match_by_center_distance


class EvaluationTests(unittest.TestCase):
    def test_matching_is_class_specific_and_one_to_one(self):
        predictions = {
            "frame": [
                {"label": "car", "score": 0.9, "box": np.array([0, 0])},
                {"label": "car", "score": 0.8, "box": np.array([0.1, 0])},
                {"label": "pedestrian", "score": 0.7, "box": np.array([0, 0])},
            ]
        }
        ground_truth = {
            "frame": [
                {"label": "car", "box": np.array([0, 0])},
                {"label": "pedestrian", "box": np.array([0, 0])},
            ]
        }
        true_positives, pairs = match_by_center_distance(
            predictions, ground_truth, ["frame"], "car", max_distance=1
        )
        np.testing.assert_array_equal(true_positives, [True, False])
        self.assertEqual(len(pairs), 1)

    def test_average_precision_empty_and_perfect_cases(self):
        self.assertEqual(average_precision_101(np.array([], dtype=bool), 1), 0)
        self.assertEqual(average_precision_101(np.array([False]), 1), 0)
        self.assertAlmostEqual(average_precision_101(np.array([True]), 1), 1)


if __name__ == "__main__":
    unittest.main()
