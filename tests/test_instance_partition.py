"""Test connected and connected-outlet partitions from generate_instance."""
import numpy as np
import pytest

from rhplan.instance import NoAdmissiblePartition, generate_instance, region_diagnostics

SAME = ("edges", "outlet_nodes", "B", "capacity", "storage", "inflow_mean", "inflow_std", "s0")


def _first(arm, R, seeds=range(30)):
    for s in seeds:
        try:
            return generate_instance(12, R, seed=s, partition=arm)
        except NoAdmissiblePartition:
            continue
    raise AssertionError("no seed with an admissible partition")


@pytest.mark.parametrize("arm,R", [("connected", 6), ("connected", 4), ("connected_outlet", 4)])
def test_regions_balanced_connected(arm, R):
    inst = _first(arm, R)
    diag = region_diagnostics(inst)
    assert [len(d["nodes"]) for d in diag] == [12 // R] * R
    assert all(d["connected"] for d in diag)
    if arm == "connected_outlet":
        assert all(d["n_outlets"] >= 1 for d in diag)
    mins = [d["nodes"][0] for d in diag]
    assert mins == sorted(mins)
    info = inst.partition_info
    assert info["arm"] == arm and 0 <= info["selected_index"] < info["n_candidates"]


def test_identical_to_random_except_region():
    for s in range(10):
        base = generate_instance(12, 4, seed=s)
        assert base.partition_info == {"arm": "random"}
        try:
            c = generate_instance(12, 4, seed=s, partition="connected")
        except NoAdmissiblePartition:
            continue
        for k in SAME:
            assert np.array_equal(getattr(base, k), getattr(c, k))
        assert np.array_equal(generate_instance(12, 4, seed=s, partition="random").region, base.region)


def test_exclusion_is_a_value_error_with_the_arm():
    with pytest.raises(NoAdmissiblePartition) as e:
        for s in range(40):
            generate_instance(12, 6, seed=s, partition="connected_outlet")  # 4 outlets, 6 regions: never admissible
    assert e.value.arm == "connected_outlet" and isinstance(e.value, ValueError)


def test_refusals():
    with pytest.raises(ValueError):
        generate_instance(12, 5, seed=0, partition="connected")  # unequal sizes
    with pytest.raises(ValueError):
        generate_instance(12, 4, seed=0, partition="x")
