from __future__ import annotations

import numpy as np

from .core import break_aware_forecast, ewma_path, select_decay_pair


def run_unit_assertions() -> None:
    slow = np.array([1.0, 4.0, 2.0])
    fast = np.array([3.0, 2.0, 5.0])
    np.testing.assert_allclose(break_aware_forecast(slow, fast, np.zeros(3)), slow)
    np.testing.assert_allclose(break_aware_forecast(slow, fast, np.ones(3)), fast)
    middle = break_aware_forecast(slow, fast, np.array([0.2, 0.5, 0.8]))
    assert np.all(middle >= np.minimum(slow, fast))
    assert np.all(middle <= np.maximum(slow, fast))

    x = np.linspace(0.1, 2.0, 80)
    paths = [ewma_path(x, decay, 0.2, 1e-12) for decay in (0.6, 0.9)]
    assert all(np.isfinite(path).all() and (path > 0).all() for path in paths)
    selected = select_decay_pair(
        values=x,
        target=np.roll(x, -1),
        break_probability=np.linspace(0, 1, len(x)),
        validation_idx=np.arange(40, 70),
        initialization_idx=np.arange(10),
        grid=np.array([0.5, 0.7, 0.9]),
        epsilon=1e-12,
    )
    assert selected.lambda_f < selected.lambda_s

    # Changing observations strictly after t cannot change the state at t.
    altered = x.copy()
    altered[51:] *= 100
    base_path = ewma_path(x, 0.9, 0.2, 1e-12)
    altered_path = ewma_path(altered, 0.9, 0.2, 1e-12)
    np.testing.assert_allclose(base_path[:51], altered_path[:51])


if __name__ == "__main__":
    run_unit_assertions()
    print("EWMA unit assertions passed")

