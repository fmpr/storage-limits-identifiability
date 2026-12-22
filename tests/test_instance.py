import numpy as np
import pytest

from rhplan.instance import generate_instance, is_feasible


def test_shapes_and_incidence():
    inst = generate_instance(12, 3, seed=1)
    E, O, n = inst.n_edges, inst.n_outlets, inst.n_nodes
    assert inst.B.shape == (n, E + O)
    assert inst.capacity.shape == (E + O,)
    assert inst.n_actions == E + O
    for e, (i, j) in enumerate(inst.edges):
        assert inst.B[i, e] == -1 and inst.B[j, e] == 1
        assert np.count_nonzero(inst.B[:, e]) == 2
    for o, i in enumerate(inst.outlet_nodes):
        assert inst.B[i, E + o] == -1
        assert np.count_nonzero(inst.B[:, E + o]) == 1


def test_deterministic():
    a = generate_instance(15, 4, seed=7)
    b = generate_instance(15, 4, seed=7)
    assert np.array_equal(a.edges, b.edges)
    assert np.array_equal(a.capacity, b.capacity)
    assert np.array_equal(a.inflow_mean, b.inflow_mean)


def test_regions_balanced():
    inst = generate_instance(10, 3, seed=0)
    sizes = np.bincount(inst.region, minlength=3)
    assert sizes.min() >= 1 and sizes.max() - sizes.min() <= 1
    assert np.array_equal(inst.Phi.sum(axis=0), np.ones(10))


def test_invalid_inputs():
    with pytest.raises(ValueError):
        generate_instance(1, 1)
    with pytest.raises(ValueError):
        generate_instance(5, 6)


def test_feasible_trivial_cases():
    inst = generate_instance(8, 2, seed=3)
    H = 3
    zero = np.zeros((H, inst.n_nodes))
    assert is_feasible(inst, inst.s0, zero)
    huge = np.full((H, inst.n_nodes), 1e6)
    assert not is_feasible(inst, inst.s0, huge)
