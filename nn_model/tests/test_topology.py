from __future__ import annotations

from nn_model.topology import cell_class_from_bin_label, dale_sign_from_src_labels


def test_dale_vector_length_matches_labels() -> None:
    labels = ["L0_PC", "L0_PV", "L0_SST"]
    s = dale_sign_from_src_labels(labels)
    assert s.shape == (3,)
    assert s[0] == 1.0 and s[1] == -1.0


def test_cell_class_from_bin_label() -> None:
    assert cell_class_from_bin_label("L23_PC") == "PC"
    assert cell_class_from_bin_label("L4_PV") == "PV"
    assert cell_class_from_bin_label("L5_SST") == "SST"
    assert cell_class_from_bin_label("L6_VIP") == "VIP"
