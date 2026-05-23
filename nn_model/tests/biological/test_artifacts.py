from nn_model_biological.common.artifacts import load_v2_artifacts


def test_toy_topology_sum(toy_topo):
    topo = toy_topo
    assert int(topo.n_per_bin.sum()) == topo.H
    assert topo.manifest["w_bio_presigned"]


def test_load_prod_artifacts(prod_artifacts_dir):
    if prod_artifacts_dir is None:
        return
    topo = load_v2_artifacts(prod_artifacts_dir)
    assert topo.H == 512
    assert topo.M.sum() == 92
