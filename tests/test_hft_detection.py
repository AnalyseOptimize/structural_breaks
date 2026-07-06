import unittest

import numpy as np

from src.hft_detection import HFTDetector


class HFTDetectorTest(unittest.TestCase):
    def test_reduced_dynamic_programming_stops_after_ratio_criterion(self) -> None:
        rng = np.random.default_rng(42)
        values = np.r_[rng.normal(0.0, 0.2, 20), rng.normal(2.0, 0.2, 20)]
        candidates = list(range(4, 40, 4))
        detector = HFTDetector(k_max=20, xi=0.1, min_size=4)

        change_points, objectives, selected_k = detector._reduced_dynamic_programming(values, candidates)

        self.assertEqual(selected_k, 1)
        self.assertEqual(change_points, [20])
        self.assertEqual(len(objectives), 3)
        self.assertLess(len(objectives), detector.k_max + 1)
        self.assertGreaterEqual(objectives[2] / objectives[1], 1.0 - detector.xi)

    def test_reduced_dynamic_programming_stops_after_infeasible_level(self) -> None:
        values = np.arange(10, dtype=float)
        detector = HFTDetector(k_max=8, xi=0.2, min_size=2)

        change_points, objectives, selected_k = detector._reduced_dynamic_programming(
            values,
            candidates=[1, 2, 3, 4, 5, 6, 7, 8, 9],
        )

        self.assertEqual(selected_k, 4)
        self.assertEqual(change_points, [2, 4, 6, 8])
        self.assertEqual(len(objectives), 6)
        self.assertTrue(np.isfinite(objectives[selected_k]))
        self.assertFalse(np.isfinite(objectives[-1]))


if __name__ == "__main__":
    unittest.main()
