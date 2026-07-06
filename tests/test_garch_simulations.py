import unittest

import numpy as np

from utils.garch_simulations import GARCHBounds, GARCHSimulator


class GARCHSimulatorTest(unittest.TestCase):
    def test_bounds_sampler_rejects_nonstationary_draws(self) -> None:
        bounds = GARCHBounds(
            omega=(0.001, 0.99),
            alpha=(0.001, 0.99),
            beta=(0.001, 0.99),
            stationarity_margin=0.98,
        )
        simulator = GARCHSimulator(bounds=bounds, seed=42, burn_in=1)

        params = simulator.sample_parameters(512)

        self.assertEqual(params.shape, (512, 3))
        self.assertTrue(np.all(params[:, 0] >= bounds.omega[0]))
        self.assertTrue(np.all(params[:, 0] <= bounds.omega[1]))
        self.assertTrue(np.all(params[:, 1] >= bounds.alpha[0]))
        self.assertTrue(np.all(params[:, 1] <= bounds.alpha[1]))
        self.assertTrue(np.all(params[:, 2] >= bounds.beta[0]))
        self.assertTrue(np.all(params[:, 2] <= bounds.beta[1]))
        self.assertTrue(np.all(params[:, 1] + params[:, 2] < bounds.stationarity_margin))

    def test_bounds_without_stationary_support_raise_clear_error(self) -> None:
        bounds = GARCHBounds(
            omega=(0.001, 0.99),
            alpha=(0.8, 0.9),
            beta=(0.3, 0.4),
            stationarity_margin=0.98,
        )
        simulator = GARCHSimulator(bounds=bounds, seed=42, burn_in=1)

        with self.assertRaisesRegex(ValueError, "do not contain stationary"):
            simulator.sample_parameters(1)


if __name__ == "__main__":
    unittest.main()
