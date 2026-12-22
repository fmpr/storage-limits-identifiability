import numpy as np
import pytest

from rhplan.executor import ExecutorConfig, execute
from rhplan.instance import Instance
from rhplan.recover import class_distance_bound, recover_plan


def chain(cap=1.0):
    B = np.array([[-1.0, 0.0], [1.0, -1.0]])
    return Instance(n_nodes=2, n_regions=2, edges=np.array([[0, 1]]), outlet_nodes=np.array([1]), B=B,
                    capacity=np.array([cap, cap]), storage=np.array([10.0, 10.0]), region=np.array([0, 1]),
                    Phi=np.eye(2), inflow_mean=np.array([0.5, 0.0]), inflow_std=np.zeros(2),
                    s0=np.array([3.0, 3.0]), capacity_scale=1.0, seed=0)


def test_interior_chain_recovers_true_plan():
    # both flows interior: the action reveals the whole plan, so the recovery is the true plan
    inst = chain(cap=5.0)
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    s = np.array([3.0, 3.0]); x = np.zeros((1, 2)); u_true = np.array([[2.5, 2.8]])
    res = execute(inst, s, x, u_true, cfg)
    out = recover_plan(inst, s, x, res.a[0], cfg, res.active, np.array([[1.0, 1.0]]))
    assert out.status == "optimal" and np.allclose(out.u, u_true, rtol=0, atol=1e-5)
    assert out.fit_residual <= 1e-5 and out.ident.status == "ok" and out.ident.rank_m == 2


def test_prior_at_truth_returns_truth():
    inst = chain()
    cfg = ExecutorConfig(horizon=2, block_len=1, mode="bands")
    s = np.array([3.0, 3.0]); x = np.tile(inst.inflow_mean, (2, 1)); u_true = np.array([[2.0, 2.5], [2.0, 2.5]])
    out = class_distance_bound(inst, s, x, u_true, cfg, u_true)
    assert out.status == "optimal" and out.distance <= 1e-5


def test_saturated_chain_closest_to_prior():
    # lock-in: both flows at capacity, the action carries no plan information; the recovery stays in
    # the class and is no farther from the prior than the true plan
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    s = np.array([3.0, 3.0]); x = np.zeros((1, 2)); u_true = np.array([[0.0, 2.0]]); u_prior = np.array([[1.0, 4.0]])
    out = class_distance_bound(inst, s, x, u_true, cfg, u_prior)
    assert out.status == "optimal" and out.fit_residual <= 1e-5
    assert out.distance <= np.linalg.norm(u_true - u_prior) + 1e-5 and out.region_margin >= -1e-6


def test_inconsistent_active_set_is_infeasible():
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    s = np.array([3.0, 3.0]); x = np.zeros((1, 2))
    locked = execute(inst, s, x, np.array([[0.0, 2.0]]), cfg).active  # both flows at capacity 1
    out = recover_plan(inst, s, x, np.array([0.5, 0.5]), cfg, locked, np.array([[1.0, 1.0]]))
    assert out.status == "infeasible" and out.u is None


def test_validation():
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    s = np.array([3.0, 3.0]); x = np.zeros((1, 2))
    act = execute(inst, s, x, np.array([[2.0, 2.0]]), cfg).active
    with pytest.raises(ValueError):
        recover_plan(inst, s, x, np.zeros(3), cfg, act, np.zeros((1, 2)))
    with pytest.raises(ValueError):
        recover_plan(inst, s, x, np.zeros(2), cfg, {k: v for k, v in act.items() if k != "a_lo"}, np.zeros((1, 2)))
