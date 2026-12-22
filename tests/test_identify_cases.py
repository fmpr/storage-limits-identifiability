import numpy as np
import pytest

from rhplan.executor import ExecutorConfig, execute
from rhplan.identify import (compare_plans, flatten_plan, identify, kernel_basis, numerical_rank, same_active_set,
                          unflatten_plan)
from rhplan.instance import Instance, generate_instance


def chain():
    B = np.array([[-1.0, 0.0], [1.0, -1.0]])
    return Instance(n_nodes=2, n_regions=2, edges=np.array([[0, 1]]), outlet_nodes=np.array([1]), B=B,
                    capacity=np.array([1.0, 1.0]), storage=np.array([10.0, 10.0]), region=np.array([0, 1]),
                    Phi=np.eye(2), inflow_mean=np.array([0.5, 0.0]), inflow_std=np.zeros(2),
                    s0=np.array([3.0, 3.0]), capacity_scale=1.0, seed=0)


def _z(res):
    parts = [res.a.ravel(), res.s.ravel()]
    if res.xi_lo is not None:
        parts += [res.xi_lo.ravel(), res.xi_hi.ravel()]
    return np.concatenate(parts)


def _fd(inst, s, x, u, cfg, h):
    v = flatten_plan(u)
    cols = []
    for j in range(v.size):
        e = np.zeros(v.size)
        e[j] = h
        rp = execute(inst, s, x, unflatten_plan(v + e, cfg, inst.n_regions), cfg)
        rm = execute(inst, s, x, unflatten_plan(v - e, cfg, inst.n_regions), cfg)
        cols.append((_z(rp) - _z(rm)) / (2 * h))
    return np.stack(cols, 1)


def _ok_point(mode, seeds=range(1000, 1040)):
    for seed in seeds:
        rng = np.random.default_rng(seed)
        n = int(rng.integers(4, 8))
        inst = generate_instance(n, n, seed=seed, extra_edge_prob=0.05)
        H, L = int(rng.integers(2, 5)), int(rng.integers(1, 3))
        cfg = ExecutorConfig(horizon=H, block_len=L, mode=mode, rho=1e-3, slack_quad=1e-3)
        x = np.tile(inst.inflow_mean, (H, 1))
        u = (inst.Phi @ inst.s0)[None, :] * rng.uniform(0.3, 1.5, (cfg.n_blocks, n))
        rep = identify(inst, inst.s0, x, u, cfg)
        if rep.status == "ok":
            return inst, x, u, cfg, rep
    pytest.skip("no ok point found")


@pytest.mark.parametrize("mode", ["tracking", "bands"])
def test_jacobian_matches_central_differences(mode):
    inst, x, u, cfg, rep = _ok_point(mode)
    F1, F2 = _fd(inst, inst.s0, x, u, cfg, 1e-4), _fd(inst, inst.s0, x, u, cfg, 1e-5)
    assert np.max(np.abs(F1 - F2)) <= 1e-7
    assert np.max(np.abs(rep.J_z - F1)) <= 1e-6 * (1 + np.max(np.abs(F1)))
    assert np.array_equal(rep.J_m, rep.J_z[:inst.n_actions])
    assert rep.reasons == () and rep.rank_m <= rep.rank_z
    K = rep.kernel_m
    assert K.shape == (rep.d_u, rep.d_u - rep.rank_m)
    assert np.allclose(K.T @ K, np.eye(K.shape[1]))
    if K.shape[1]:
        u2 = unflatten_plan(flatten_plan(u) + 1e-3 * K[:, 0], cfg, inst.n_regions)
        assert compare_plans(inst, inst.s0, x, u, u2, cfg) == "same"


def test_degenerate_point_fields():
    # Zero inflow and a target equal to the current level: flows sit at 0 with zero multipliers.
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    rep = identify(inst, np.array([3.0, 3.0]), np.zeros((1, 2)), np.array([[3.0, 3.0]]), cfg)
    assert rep.status == "degenerate" and "strict_complementarity" in rep.reasons
    assert rep.J_m is None and rep.J_z is None and rep.kernel_m is None
    assert rep.rank_m == -1 and rep.rank_z == -1
    assert rep.min_active_multiplier < 1e-6


def test_tracking_interior_full_rank():
    # One unconstrained flow from each node: m moves with the plan.
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking", rho=0.1)
    rep = identify(inst, np.array([3.0, 3.0]), np.array([[0.5, 0.0]]), np.array([[3.0, 3.0]]), cfg)
    assert rep.status == "ok" and rep.n_active == 0 and np.isinf(rep.min_active_multiplier)
    assert rep.rank_m == 2 and rep.kernel_m.shape == (2, 0)


def test_infeasible_raises():
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    x = np.array([[50.0, 0.0]])  # overflows node 0 whatever the action
    with pytest.raises(ValueError):
        identify(inst, np.array([3.0, 3.0]), x, np.zeros((1, 2)), cfg)
    with pytest.raises(ValueError):
        compare_plans(inst, np.array([3.0, 3.0]), x, np.zeros((1, 2)), np.ones((1, 2)), cfg)


def test_compare_and_same_active_set():
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking", rho=0.01)
    s, x = np.array([3.0, 3.0]), np.zeros((1, 2))
    # Both flows at capacity for both plans: identical first action.
    assert compare_plans(inst, s, x, np.array([[0.0, 2.0]]), np.array([[0.0, 1.5]]), cfg) == "same"
    assert compare_plans(inst, s, x, np.array([[0.0, 2.0]]), np.array([[3.0, 3.0]]), cfg) == "different"
    r1 = execute(inst, s, x, np.array([[0.0, 2.0]]), cfg)
    r2 = execute(inst, s, x, np.array([[0.0, 1.5]]), cfg)
    r3 = execute(inst, s, x, np.array([[3.0, 3.0]]), cfg)
    assert same_active_set(r1, r2) and not same_active_set(r1, r3)


def test_rank_and_kernel_helpers():
    assert numerical_rank(np.zeros((0, 3)), 1e-6) == 0
    assert kernel_basis(np.zeros((0, 3)), 1e-6).shape == (3, 3)
    J = np.array([[1.0, 0.0, 0.0], [0.0, 1e-9, 0.0]])  # wide: includes the direction beyond min(n, m)
    K = kernel_basis(J, 1e-6)
    assert K.shape == (3, 2) and np.allclose(np.abs(K.T @ np.array([1.0, 0, 0])), 0)
    tall = np.vstack([np.eye(2), np.zeros((3, 2))])
    assert numerical_rank(tall, 1e-6) == 2 and kernel_basis(tall, 1e-6).shape == (2, 0)


def test_unflatten_length_mismatch():
    cfg = ExecutorConfig(horizon=5, block_len=2, mode="tracking")
    u = np.arange(6.0).reshape(3, 2)
    assert np.array_equal(flatten_plan(u), np.arange(6.0))
    with pytest.raises(ValueError):
        unflatten_plan(np.zeros(5), cfg, 2)
