import dataclasses
import itertools

import cvxpy as cp
import networkx as nx
import numpy as np
import pytest

from rhplan.instance import Instance, generate_instance, is_feasible

ARRAY_FIELDS = [f.name for f in dataclasses.fields(Instance) if f.name not in
                ("n_nodes", "n_regions", "capacity_scale", "seed")]

CASES = [
    (2, 1, 0, 0.3, 0.0), (2, 2, 1, 1.0, 1.0), (3, 3, 2, 0.01, 0.5), (7, 2, 3, 0.3, 0.15),
    (12, 5, 4, 0.5, 0.0), (25, 4, 5, 0.3, 0.15), (40, 7, 6, 0.1, 0.05), (10, 10, 7, 1.0, 1.0),
]


@pytest.mark.parametrize("n,R,seed,of,pe", CASES)
def test_structure(n, R, seed, of, pe):
    inst = generate_instance(n, R, seed=seed, outlet_fraction=of, extra_edge_prob=pe)
    E, O = inst.n_edges, inst.n_outlets
    assert inst.n_nodes == n and inst.n_regions == R and inst.seed == seed
    assert inst.edges.shape == (E, 2) and inst.outlet_nodes.shape == (O,)
    assert np.issubdtype(inst.edges.dtype, np.integer)
    # edges
    assert np.all(inst.edges[:, 0] != inst.edges[:, 1])
    assert len({tuple(e) for e in inst.edges}) == E
    assert inst.edges.min() >= 0 and inst.edges.max() < n
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    G.add_edges_from(map(tuple, inst.edges))
    assert nx.is_weakly_connected(G)
    outs = set(inst.outlet_nodes.tolist())
    for v in range(n):
        assert outs & (nx.descendants(G, v) | {v})
    # outlets
    assert O == max(1, round(of * n)) and len(outs) == O
    # incidence
    expected = np.zeros((n, E + O))
    for e, (i, j) in enumerate(inst.edges):
        expected[i, e], expected[j, e] = -1, 1
    for o, i in enumerate(inst.outlet_nodes):
        expected[i, E + o] = -1
    assert np.array_equal(inst.B, expected)
    # regions
    sizes = np.bincount(inst.region, minlength=R)
    assert sizes.size == R and sizes.min() >= 1 and sizes.max() - sizes.min() <= 1
    assert inst.Phi.shape == (R, n)
    assert np.array_equal(inst.Phi, (inst.region[None, :] == np.arange(R)[:, None]).astype(float))
    # magnitudes
    assert inst.capacity.shape == (E + O,) and np.all(inst.capacity > 0)
    assert np.all(inst.storage > 0)
    assert np.all(inst.inflow_mean >= 0) and inst.inflow_mean.max() > 0
    assert np.all(inst.inflow_std >= 0)
    assert np.all(inst.s0 >= 0) and np.all(inst.s0 <= inst.storage)
    assert inst.inflow_mean.sum() <= 0.5 * inst.capacity[E:].sum()


@pytest.mark.parametrize("seed", range(5))
def test_capacity_scale_only_touches_capacity(seed):
    base = generate_instance(15, 3, seed=seed)
    for scale in (0.1, 0.37, 2.0, 13.0):
        other = generate_instance(15, 3, seed=seed, capacity_scale=scale)
        for name in ARRAY_FIELDS:
            if name != "capacity":
                assert np.array_equal(getattr(base, name), getattr(other, name)), name
        assert np.array_equal(other.capacity, base.capacity * scale)
        assert other.capacity_scale == scale
        # drainability is stated at the base scale, whatever the scale argument
        assert other.inflow_mean.sum() <= 0.5 * base.capacity[base.n_edges:].sum()


def test_deterministic_all_fields():
    a = generate_instance(20, 4, seed=11, extra_edge_prob=0.3)
    b = generate_instance(20, 4, seed=11, extra_edge_prob=0.3)
    for name in ARRAY_FIELDS:
        assert np.array_equal(getattr(a, name), getattr(b, name))
    c = generate_instance(20, 4, seed=12, extra_edge_prob=0.3)
    assert not np.array_equal(a.capacity, c.capacity)


def test_no_global_random_state():
    np.random.seed(0)
    a = generate_instance(10, 2, seed=5)
    np.random.seed(123)
    np.random.rand(7)
    b = generate_instance(10, 2, seed=5)
    assert np.array_equal(a.edges, b.edges) and np.array_equal(a.s0, b.s0)


@pytest.mark.parametrize("kwargs", [
    dict(n_nodes=0, n_regions=1), dict(n_nodes=1, n_regions=1), dict(n_nodes=4, n_regions=0),
    dict(n_nodes=4, n_regions=5), dict(n_nodes=4, n_regions=2, capacity_scale=0.0),
    dict(n_nodes=4, n_regions=2, capacity_scale=-1.0),
    dict(n_nodes=4, n_regions=2, capacity_scale=float("nan")),
    dict(n_nodes=4, n_regions=2, outlet_fraction=0.0),
    dict(n_nodes=4, n_regions=2, outlet_fraction=1.01),
    dict(n_nodes=4, n_regions=2, outlet_fraction=float("nan")),
    dict(n_nodes=4, n_regions=2, extra_edge_prob=-0.1),
    dict(n_nodes=4, n_regions=2, extra_edge_prob=1.5),
    dict(n_nodes=4.5, n_regions=2),
])
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        generate_instance(**kwargs)


# ---------------------------------------------------------------- feasibility


def _two_node():
    """Node 0 -> node 1 -> outlet, all capacities 1, storage 1."""
    edges = np.array([[0, 1]])
    outlets = np.array([1])
    B = np.array([[-1.0, 0.0], [1.0, -1.0]])
    return Instance(
        n_nodes=2, n_regions=1, edges=edges, outlet_nodes=outlets, B=B,
        capacity=np.ones(2), storage=np.ones(2), region=np.zeros(2, dtype=int),
        Phi=np.ones((1, 2)), inflow_mean=np.array([0.0, 1.0]), inflow_std=np.zeros(2),
        s0=np.ones(2), capacity_scale=1.0, seed=0,
    )


def test_boundary_exact():
    inst = _two_node()
    H = 20
    x = np.tile([0.0, 1.0], (H, 1))  # outlet must run at exactly full capacity, full storage
    assert is_feasible(inst, np.ones(2), x)
    assert not is_feasible(inst, np.ones(2), x + [0.0, 2e-9])
    # a 4e-10 excess is within tol for one step, but it accumulates over the horizon
    assert is_feasible(inst, np.ones(2), x[:1] + [0.0, 4e-10])
    assert is_feasible(inst, np.ones(2), x[:2] + [0.0, 4e-10])
    assert not is_feasible(inst, np.ones(2), x[:3] + [0.0, 4e-10])
    assert is_feasible(inst, np.ones(2), x + [0.0, 1e-7], tol=2.1e-6)
    assert not is_feasible(inst, np.ones(2), x + [0.0, 1e-7], tol=1.9e-6)
    # inflow at node 0 has to be routed through node 1, which is already saturated
    assert not is_feasible(inst, np.ones(2), x + [1e-3, 0.0])
    # with node 0 empty it can buffer while node 1 drains at capacity
    assert is_feasible(inst, np.array([0.0, 1.0]), np.tile([0.05, 0.95], (H, 1)))
    # negative inflow (abstraction) below zero cannot be compensated
    assert not is_feasible(inst, np.zeros(2), np.tile([-1e-3, 0.0], (1, 1)))
    # infeasibility that only shows up late in the horizon
    x_late = np.tile([0.0, 0.5], (H, 1))
    x_late[-1, 1] = 3.0
    assert not is_feasible(inst, np.ones(2) * 0.5, x_late)
    assert is_feasible(inst, np.ones(2) * 0.5, x_late[:-1])


def test_shape_errors():
    inst = generate_instance(6, 2, seed=0)
    with pytest.raises(ValueError):
        is_feasible(inst, inst.s0[:-1], np.zeros((2, 6)))
    with pytest.raises(ValueError):
        is_feasible(inst, inst.s0, np.zeros((2, 5)))
    with pytest.raises(ValueError):
        is_feasible(inst, inst.s0, np.zeros(6))
    with pytest.raises(ValueError):
        is_feasible(inst, inst.s0, np.zeros((0, 6)))


def _cvxpy_min_violation(inst, s, x):
    H, n = x.shape
    a = cp.Variable((H, inst.n_actions))
    t = cp.Variable()
    cons = [a >= 0, a <= np.tile(inst.capacity, (H, 1))]
    lvl = s
    for k in range(H):
        lvl = lvl + inst.B @ a[k] + x[k]
        cons += [lvl >= -t, lvl <= inst.storage + t]
    prob = cp.Problem(cp.Minimize(t), cons)
    prob.solve(solver=cp.CLARABEL)
    return prob.value


@pytest.mark.parametrize("seed,scale", list(itertools.product(range(6), (0.2, 0.6, 1.0))))
def test_matches_independent_lp(seed, scale):
    inst = generate_instance(9, 3, seed=seed, capacity_scale=scale)
    rng = np.random.default_rng(100 + seed)
    H = 6
    x = np.maximum(0, rng.normal(inst.inflow_mean * 3, inst.inflow_std + 0.1, size=(H, 9)))
    t = _cvxpy_min_violation(inst, inst.s0, x)
    if abs(t) < 1e-5:
        pytest.skip("too close to the boundary for a cross-solver comparison")
    assert is_feasible(inst, inst.s0, x) == (t <= 0)
