from __future__ import annotations

import numpy as np

from spy_forecast.utils.reproducibility import set_global_seed



def test_numpy_seed_is_reproducible() -> None:
    set_global_seed(42)
    a = np.random.rand(5)

    set_global_seed(42)
    b = np.random.rand(5)

    assert np.allclose(a, b)
