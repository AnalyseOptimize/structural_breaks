import tempfile
import unittest
from pathlib import Path

import numpy as np

from utils.amortized_train import (
    _format_estimator_stats,
    plot_estimation_distributions,
    plot_length_sensitivity,
)


class FinalTestPlotsTest(unittest.TestCase):
    def test_format_estimator_stats_ignores_nan(self) -> None:
        label = _format_estimator_stats("ANN", np.asarray([1.0, 2.0, 3.0, np.nan]))

        self.assertIn("ANN", label)
        self.assertIn("E=2", label)
        self.assertIn("Var=0.6667", label)

    def test_estimation_distribution_plot_is_written(self) -> None:
        true_params = np.repeat(np.asarray([[0.08, 0.10, 0.80]]), 3, axis=0)
        ann_pred = np.asarray(
            [
                [0.07, 0.11, 0.79],
                [0.08, 0.10, 0.80],
                [0.09, 0.09, 0.81],
            ]
        )
        mle_pred = np.asarray(
            [
                [0.06, 0.12, 0.78],
                [0.08, 0.11, 0.79],
                [np.nan, np.nan, np.nan],
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "distribution.png"
            plot_estimation_distributions(true_params, ann_pred, mle_pred, path)

            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 0)

    def test_length_sensitivity_plot_is_written(self) -> None:
        base_params = np.asarray([0.08, 0.10, 0.80])
        rows = [
            (
                128,
                np.asarray([[0.07, 0.11, 0.78], [0.09, 0.10, 0.79]]),
                np.asarray([[0.08, 0.12, 0.77], [0.10, 0.11, 0.76]]),
            ),
            (
                256,
                np.asarray([[0.08, 0.10, 0.79], [0.08, 0.09, 0.81]]),
                np.asarray([[0.09, 0.11, 0.78], [0.08, 0.10, 0.80]]),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "length_sensitivity.png"
            plot_length_sensitivity(base_params, rows, path)

            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
