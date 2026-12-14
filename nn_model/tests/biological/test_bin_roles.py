from nn_model_biological.common.bin_roles import bin_roles_from_labels


def test_bin_roles_partition_16():
    labels = [
        "L23_PC",
        "L23_PV",
        "L23_SST",
        "L23_VIP",
        "L4_PC",
        "L4_PV",
        "L4_SST",
        "L4_VIP",
        "L5_PC",
        "L5_PV",
        "L5_SST",
        "L5_VIP",
        "L6_PC",
        "L6_PV",
        "L6_SST",
        "L6_VIP",
    ]
    roles = bin_roles_from_labels(labels)
    all_bins = set(roles.pv_bins + roles.sst_bins + roles.vip_bins + roles.pc_bins)
    assert all_bins == set(range(16))
    assert len(roles.pc_bins) == 4
    assert len(roles.pv_bins) == 4
