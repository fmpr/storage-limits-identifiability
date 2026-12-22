import numpy as np

from rhplan.executor import ExecutorConfig
from rhplan.influence import (components, constraint_only_fixture, influence, perturb, rank_components, spearman)
from rhplan.instance import Instance, generate_instance


def chain():
    B = np.array([[-1.0, 0.0], [1.0, -1.0]])
    return Instance(n_nodes=2, n_regions=2, edges=np.array([[0, 1]]), outlet_nodes=np.array([1]), B=B,
                    capacity=np.array([1.0, 1.0]), storage=np.array([10.0, 10.0]), region=np.array([0, 1]),
                    Phi=np.eye(2), inflow_mean=np.array([0.5, 0.0]), inflow_std=np.zeros(2),
                    s0=np.array([3.0, 3.0]), capacity_scale=1.0, seed=0)


def test_component_order():
    inst = generate_instance(6, 3, seed=0)
    cfg = ExecutorConfig(horizon=3, block_len=2, mode="tracking")
    comps = components(inst, cfg)
    n, m = 6, inst.n_actions
    assert len(comps) == 3 * n + m + 2 * 3
    assert comps[0] == ("state", 0) and comps[n] == ("inflow", 0) and comps[2 * n] == ("capacity", 0)
    assert comps[2 * n + m] == ("storage", 0) and comps[-1] == ("plan", 5)


def test_perturb_projects_state_into_storage():
    inst = chain()
    s = np.array([0.0, 10.0]); x = np.zeros((1, 2)); u = np.zeros((1, 2))
    _, s2, _, _, applied = perturb(inst, s, x, u, ("state", 0), -0.1)
    assert applied == 0.0 and s2[0] == 0.0
    _, s2, _, _, applied = perturb(inst, s, x, u, ("state", 1), 0.1)
    assert applied == 0.0 and s2[1] == 10.0
    assert s[0] == 0.0 and s[1] == 10.0  # inputs untouched


def test_tie_rule_average_ranks():
    r = rank_components(np.array([1.0, 3.0, 3.0, 0.0]))
    assert np.allclose(r, [3.0, 1.5, 1.5, 4.0])
    assert np.isclose(spearman(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])), 1.0)


def test_influence_report_shapes():
    inst = chain()
    cfg = ExecutorConfig(horizon=2, block_len=1, mode="tracking")
    rep = influence(inst, np.array([3.0, 3.0]), np.tile(inst.inflow_mean, (2, 1)), np.array([[2.0, 2.0], [2.0, 2.0]]),
                    cfg, outcome="action", size=0.1)
    C = len(components(inst, cfg))
    for name in ("step_plus", "step_minus", "change_plus", "change_minus", "scores", "ranks"):
        assert getattr(rep, name).shape == (C,)
    assert rep.infeasible.dtype == bool and np.all(rep.scores >= 0)


def test_constraint_only_fixture_plan_cannot_move_action():
    fx = constraint_only_fixture()
    rep = influence(fx.inst, fx.s, fx.x_forecast, fx.u, fx.cfg, outcome="action", size=0.01)
    plan_scores = [sc for c, sc in zip(rep.components, rep.scores) if c[0] == "plan"]
    assert max(plan_scores) <= 1e-9
    assert rep.scores[rep.components.index(fx.planted["constraint"])] >= 0.005


def test_anchored_ties_do_not_chain():
    r = rank_components(np.array([1.0, 1.0 - 1.5e-7, 1.0 - 3e-7]))  # tolerance 1e-7 * (1 + 1)
    assert np.allclose(r, [1.5, 1.5, 3.0])


def test_capacity_price_on_lock_in_chain():
    from rhplan.influence import price_sensitivity
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking", rho=0.01)
    s = np.array([3.0, 3.0]); x = np.zeros((1, 2)); u = np.array([[0.0, 2.0]])
    p = price_sensitivity(inst, s, x, u, cfg)
    comps = components(inst, cfg)
    assert p.shape == (len(comps),)
    h = 1e-6
    import dataclasses
    from rhplan.executor import execute
    f = lambda c: execute(dataclasses.replace(inst, capacity=c), s, x, u, cfg).objective
    fd = (f(np.array([1.0 + h, 1.0])) - f(np.array([1.0 - h, 1.0]))) / (2 * h)
    assert abs(p[comps.index(("capacity", 0))] - fd) <= 1e-5


def test_infeasible_side_is_reported_not_averaged():
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    # node 0 is full and receives 0.5 > 0.4: lowering the edge capacity by 0.6 is infeasible, raising it is fine
    s = np.array([10.0, 3.0]); x = np.array([[0.5, 0.0]]); u = np.array([[10.0, 5.0]])
    rep = influence(inst, s, x, u, cfg, outcome="objective", size=0.6)
    k = rep.components.index(("capacity", 0))
    assert rep.infeasible[k] and np.isinf(rep.change_minus[k]) and rep.change_plus[k] > 0.1
    assert np.isclose(rep.scores[k], rep.change_plus[k])  # only the feasible side is averaged


def test_episode_base_value():
    from rhplan.influence import episode_influence
    from rhplan.rollout import RolloutConfig, rollout
    inst = chain()
    rcfg = RolloutConfig(n_steps=4, executor=ExecutorConfig(horizon=2, block_len=1, mode="tracking"), noise=False)
    u = np.array([[2.0, 2.0], [2.0, 2.0]])
    rep = episode_influence(inst, u, rcfg, seed=0, size=0.1)
    ep = rollout(inst, lambda t, s: u, rcfg, seed=0)
    kpi = (np.sum((ep.states[1:] @ inst.Phi.T - u[0]) ** 2) + np.sum(ep.overflow + ep.shortfall)) / 4
    assert np.isclose(rep.base_value, kpi)


def test_symmetric_pair_fixture_permutation():
    from rhplan.influence import symmetric_pair_fixture
    fx = symmetric_pair_fixture("tracking")
    pn, pa = np.asarray(fx.planted["node_perm"]), np.asarray(fx.planted["action_perm"])
    assert np.array_equal(fx.inst.B[pn][:, pa], fx.inst.B)
    assert np.array_equal(fx.s[pn], fx.s) and np.array_equal(fx.inst.capacity[pa], fx.inst.capacity)
