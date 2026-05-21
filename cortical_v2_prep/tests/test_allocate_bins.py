import numpy as np
import pytest

from cortical_v2_prep.allocate_bins import allocate_n_per_bin


def test_allocate_sums_to_H():
    N_raw = np.array([100, 200, 50, 80] * 4, dtype=np.float64)
    n = allocate_n_per_bin(N_raw, H_ceiling=512, n_floor=4)
    assert int(n.sum()) == 512
    assert (n >= 4).all()


def test_allocate_fails_if_H_too_small():
    N_raw = np.ones(16)
    with pytest.raises(ValueError):
        allocate_n_per_bin(N_raw, H_ceiling=32, n_floor=4)
