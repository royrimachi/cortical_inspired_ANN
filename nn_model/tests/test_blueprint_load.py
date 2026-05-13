from __future__ import annotations

import numpy as np
import pytest

from nn_model.blueprint import blueprint_summary, load_blueprint_matrices
from nn_model.config import default_blueprint_path
from nn_model.topology import block_mask_from_p_density, dale_sign_per_src_bin


def test_default_blueprint_path_under_parti():
    p = default_blueprint_path()
    assert "biological_blueprint.csv" in p.name
    assert p.parent.name == "prod-run"


def test_blueprint_load_when_csv_present():
    path = default_blueprint_path()
    if not path.is_file():
        pytest.skip(f"No blueprint CSV at {path} (run extraction or set PARTI_BLUEPRINT_CSV)")

    m = load_blueprint_matrices(path)
    assert m["p_density"].shape == (16, 16)
    assert m["mu_weight"].shape == (16, 16)
    assert np.isfinite(m["p_density"]).all()
    assert (m["p_density"] >= 0).all()

    s = blueprint_summary(m)
    assert s["n_blocks_nonzero_p"] == 256

    sig = dale_sign_per_src_bin()
    assert sig.shape == (16,)
    assert sig[0] == 1.0 and sig[1] == -1.0

    mask = block_mask_from_p_density(m["p_density"], tau=0.0)
    assert mask.shape == (16, 16)
    assert int(mask.sum()) == 256
