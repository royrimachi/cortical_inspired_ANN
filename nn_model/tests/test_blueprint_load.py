from __future__ import annotations

import numpy as np
import pytest

from nn_model.blueprint import blueprint_summary, load_blueprint_matrices
from nn_model.config import default_blueprint_path
from nn_model.topology import block_mask_from_p_density, dale_sign_from_src_labels


def test_default_blueprint_path_under_parti():
    p = default_blueprint_path()
    assert "biological_blueprint.csv" in p.name
    assert p.parent.name == "prod-run"


def test_blueprint_load_when_csv_present():
    path = default_blueprint_path()
    if not path.is_file():
        pytest.skip(f"No blueprint CSV at {path} (run extraction or set PARTI_BLUEPRINT_CSV)")

    m = load_blueprint_matrices(path)
    B = int(m["num_bins"])
    assert m["p_density"].shape == (B, B)
    assert m["mu_weight"].shape == (B, B)
    assert m["sigma_weight"].shape == (B, B)
    assert m["n_src"].shape == (B, B)
    assert m["n_tgt"].shape == (B, B)
    assert m["sigma_dist"].shape == (B, B)
    assert len(m["src_labels"]) == B
    assert np.isfinite(m["p_density"]).all()
    assert (m["p_density"] >= 0).all()

    s = blueprint_summary(m)
    assert s["num_bins"] == B
    assert s["n_blocks_nonzero_p"] >= 1

    sig = dale_sign_from_src_labels(m["src_labels"])
    assert sig.shape == (B,)
    assert sig[0] == 1.0 and sig[1] == -1.0

    mask = block_mask_from_p_density(m["p_density"], tau=0.0)
    assert mask.shape == (B, B)
    assert int(mask.sum()) == B * B
