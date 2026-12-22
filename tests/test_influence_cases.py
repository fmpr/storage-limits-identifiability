import dataclasses
import math

import networkx as nx
import numpy as np
import pytest

from rhplan.executor import ExecutorConfig, execute, first_action
from rhplan.identify import flatten_plan, identify, same_active_set, unflatten_plan
from rhplan.influence import (MIN_STEP_FRAC, components, constraint_only_fixture, decoy_fixture, episode_influence,
                           influence, perturb, price_sensitivity, rank_components, spearman, symmetric_pair_fixture)
from rhplan.instance import Instance, generate_instance
from rhplan.rollout import RolloutConfig, rollout


def chain():
    B = np.array([[-1.0, 0.0], [1.0, -1.0]])
    return Instance(n_nodes=2, n_regions=2, edges=np.array([[0, 1]]), outlet_nodes=np.array([1]), B=B,
                    capacity=np.array([1.0, 1.0]), storage=np.array([10.0, 10.0]), region=np.array([0, 1]),
                    Phi=np.eye(2), inflow_mean=np.array([0.5, 0.0]), inflow_std=np.zeros(2),
                    s0=np.array([3.0, 3.0]), capacity_scale=1.0, seed=0)


# ------------------------------------------------------------------------------------------------
# components / perturb
# ------------------------------------------------------------------------------------------------


def test_components_full_order():
    inst = chain()
    cfg = ExecutorConfig(horizon=3, block_len=2, mode="bands")
    assert components(inst, cfg) == (("state", 0), ("state", 1), ("inflow", 0), ("inflow", 1), ("capacity", 0),
                                     ("capacity", 1), ("storage", 0), ("storage", 1), ("plan", 0), ("plan", 1),
                                     ("plan", 2), ("plan", 3))


def test_perturb_each_kind_and_inputs_untouched():
    inst = chain()
    s = np.array([3.0, 3.0]); x = np.array([[0.5, 0.2], [0.3, 0.4]]); u = np.array([[1.0, 2.0], [0.05, 4.0]])
    copies = [a.copy() for a in (s, x, u)]

    i2, s2, x2, u2, ap = perturb(inst, s, x, u, ("state", 1), 0.25)
    assert i2 is inst and ap == pytest.approx(0.25) and s2[1] == 3.25 and np.array_equal(x2, x)

    i2, s2, x2, u2, ap = perturb(inst, s, x, u, ("inflow", 0), -1.0)  # clipped at -min column = -0.3
    assert ap == pytest.approx(-0.3) and np.allclose(x2[:, 0], [0.2, 0.0]) and x2[1, 0] == 0.0
    assert np.array_equal(x2[:, 1], x[:, 1]) and i2 is inst

    i2, s2, x2, u2, ap = perturb(inst, s, x, u, ("capacity", 1), -5.0)
    assert i2 is not inst and i2.capacity[1] == 0.0 and ap == -1.0 and inst.capacity[1] == 1.0

    i2, s2, x2, u2, ap = perturb(inst, s, x, u, ("storage", 0), -9.0)  # clipped at s[0] = 3
    assert i2.storage[0] == 3.0 and ap == -7.0

    i2, s2, x2, u2, ap = perturb(inst, s, x, u, ("plan", 2), -0.1)  # entry (1, 0) = 0.05 -> 0
    assert u2[1, 0] == 0.0 and ap == pytest.approx(-0.05) and flatten_plan(u2)[2] == 0.0

    for a, c in zip((s, x, u), copies):
        assert np.array_equal(a, c)


def test_perturb_episode_inflow_moves_mean():
    inst = chain()
    s = inst.s0; u = np.ones((1, 2))
    i2, s2, x2, u2, ap = perturb(inst, s, None, u, ("inflow", 0), -1.0)
    assert x2 is None and i2.inflow_mean[0] == 0.0 and ap == -0.5 and inst.inflow_mean[0] == 0.5
    i2, *_ , ap = perturb(inst, s, None, u, ("inflow", 1), -0.1)  # already 0: no change
    assert ap == 0.0 and i2 is inst


@pytest.mark.parametrize("bad", [
    dict(component=("flow", 0)), dict(component=("state", 2)), dict(component=("plan", 2)),
    dict(component=("state", 1.0)), dict(component=("state", True)), dict(delta=math.nan), dict(delta=math.inf),
    dict(s=np.array([-0.1, 3.0])), dict(s=np.array([3.0, 10.5])), dict(x=np.array([[-0.1, 0.0]])),
    dict(u=np.array([[-1.0, 0.0]])),
])
def test_perturb_validation(bad):
    inst = chain()
    args = dict(s=np.array([3.0, 3.0]), x=np.zeros((1, 2)), u=np.zeros((1, 2)), component=("state", 0), delta=0.1)
    args.update(bad)
    with pytest.raises(ValueError):
        perturb(inst, args["s"], args["x"], args["u"], args["component"], args["delta"])


# ------------------------------------------------------------------------------------------------
# ranks
# ------------------------------------------------------------------------------------------------


def test_rank_infinite_group_and_errors():
    r = rank_components(np.array([0.0, math.inf, 2.0, math.inf, 2.0 + 1e-8]))
    assert np.allclose(r, [5.0, 1.5, 3.5, 1.5, 3.5])
    assert rank_components(np.array([])).shape == (0,)
    for bad in ([1.0, math.nan], [1.0, -math.inf], [1.0, -1e-12]):
        with pytest.raises(ValueError):
            rank_components(np.array(bad))


def test_rank_tolerance_scales_with_max_finite():
    # S = 1000 (inf excluded): tolerance 1e-7 * 1001 ~ 1.0e-4
    r = rank_components(np.array([math.inf, 1000.0, 1000.0 - 0.9e-4, 1000.0 - 2e-4]))
    assert np.allclose(r, [1.0, 2.5, 2.5, 4.0])


def test_spearman_edge_cases():
    assert math.isnan(spearman(np.array([1.0, 1.0]), np.array([1.0, 2.0])))
    assert np.isclose(spearman(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])), -1.0)
    with pytest.raises(ValueError):
        spearman(np.array([1.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        spearman(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))


# ------------------------------------------------------------------------------------------------
# influence
# ------------------------------------------------------------------------------------------------


def test_influence_validation():
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    s = np.array([3.0, 3.0]); x = np.array([[0.5, 0.0]]); u = np.array([[2.0, 2.0]])
    for kw in (dict(outcome="episode"), dict(outcome="foo"), dict(size=0.0), dict(size=-1.0), dict(size=math.nan),
               dict(outcome="objective", mask=np.ones(3, dtype=bool)),
               dict(outcome="objective", mask=np.ones(2)), dict(mask=np.array([1, 0]))):
        with pytest.raises(ValueError):
            influence(inst, s, x, u, cfg, **kw)
    with pytest.raises(ValueError):  # base infeasible: node 0 full and receives more than it can pass on
        influence(inst, np.array([10.0, 3.0]), np.array([[2.0, 0.0]]), u, cfg)


def test_influence_clipped_side_is_normalised_and_nonmoving_side_is_zero():
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    s = np.array([0.03, 3.0]); x = np.array([[0.5, 0.0]]); u = np.array([[2.0, 2.0]])
    rep = influence(inst, s, x, u, cfg, outcome="objective", size=0.1)
    k = rep.components.index(("state", 0))
    assert rep.step_minus[k] == pytest.approx(0.03) and rep.step_plus[k] == pytest.approx(0.1)
    base = execute(inst, s, x, u, cfg).objective
    fp = execute(inst, s + [0.1, 0], x, u, cfg).objective
    fm = execute(inst, s - [0.03, 0], x, u, cfg).objective
    assert rep.change_plus[k] == pytest.approx(abs(fp - base), abs=1e-10)
    assert rep.change_minus[k] == pytest.approx(abs(fm - base), abs=1e-10)
    expected = 0.5 * (rep.change_plus[k] + rep.change_minus[k] * 0.1 / rep.step_minus[k])
    assert rep.scores[k] == pytest.approx(expected, rel=1e-12)
    # inflow at node 1 is 0 everywhere: the minus side cannot move
    k = rep.components.index(("inflow", 1))
    assert rep.step_minus[k] == 0.0 and rep.change_minus[k] == 0.0
    # a side clipped to below MIN_STEP_FRAC * size does not move either
    s2 = np.array([0.5 * MIN_STEP_FRAC * 0.1, 3.0])
    rep2 = influence(inst, s2, x, u, cfg, outcome="action", size=0.1)
    k = rep2.components.index(("state", 0))
    assert rep2.change_minus[k] == 0.0 and rep2.scores[k] == pytest.approx(rep2.change_plus[k])
    assert np.array_equal(rep2.base_value, first_action(execute(inst, s2, x, u, cfg)))


def test_influence_all_sides_infeasible_scores_inf():
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    # node 0 full; edge exactly sufficient: any capacity cut breaks feasibility, any rise is clipped? no: rises
    # are fine, so use storage of node 0 where lowering is clipped (non-moving) and only raising moves.
    s = np.array([10.0, 3.0]); x = np.array([[1.0, 0.0]]); u = np.array([[10.0, 5.0]])
    rep = influence(inst, s, x, u, cfg, outcome="objective", size=0.5)
    k = rep.components.index(("capacity", 0))
    assert rep.infeasible[k] and np.isinf(rep.change_minus[k]) and np.isfinite(rep.scores[k])
    k = rep.components.index(("storage", 0))
    assert rep.step_minus[k] == 0.0 and not rep.infeasible[k]
    # inflow at node 0 shifted up only (minus side moves too) - plus side infeasible
    k = rep.components.index(("inflow", 0))
    assert rep.infeasible[k] and np.isinf(rep.change_plus[k])


def test_score_inf_when_only_moving_side_infeasible():
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    # inflow at node 0 is 0 (minus side cannot move), node 0 full, edge at full use: + side infeasible
    s = np.array([10.0, 3.0]); x = np.array([[0.0, 0.0]]); u = np.array([[10.0, 5.0]])
    inst2 = dataclasses.replace(inst, capacity=np.array([0.05, 1.0]))
    rep = influence(inst2, s, x, u, cfg, outcome="objective", size=0.1)
    k = rep.components.index(("inflow", 0))
    assert rep.step_minus[k] == 0.0 and rep.infeasible[k] and rep.scores[k] == math.inf and rep.ranks[k] == 1.0


def test_influence_deterministic():
    inst = generate_instance(5, 3, seed=2)
    cfg = ExecutorConfig(horizon=3, block_len=2, mode="bands")
    x = np.tile(inst.inflow_mean, (3, 1)); u = np.tile(inst.Phi @ inst.s0, (2, 1))
    r1 = influence(inst, inst.s0, x, u, cfg, "action")
    r2 = influence(inst, inst.s0, x, u, cfg, "action")
    assert np.array_equal(r1.scores, r2.scores) and np.array_equal(r1.ranks, r2.ranks)
    assert np.all(r1.step_plus <= 0.1) and np.all(r1.step_minus <= 0.1)


# ------------------------------------------------------------------------------------------------
# episode
# ------------------------------------------------------------------------------------------------


def test_episode_reference_stays_base_plan_and_validation():
    inst = chain()
    rcfg = RolloutConfig(n_steps=5, executor=ExecutorConfig(horizon=2, block_len=1, mode="tracking"), noise=False)
    u = np.array([[2.0, 2.0], [2.0, 2.0]])
    rep = episode_influence(inst, u, rcfg, seed=0, size=0.1)
    k = rep.components.index(("plan", 0))
    up = u.copy(); up[0, 0] += 0.1
    ep = rollout(inst, lambda t, s: up, rcfg, seed=0)
    kpi = (np.sum((ep.states[1:] @ inst.Phi.T - u[0]) ** 2) + np.sum(ep.overflow + ep.shortfall)) / 5
    assert rep.change_plus[k] == pytest.approx(abs(kpi - rep.base_value), abs=1e-12)
    # inflow perturbation moves inst.inflow_mean
    k = rep.components.index(("inflow", 0))
    i2 = dataclasses.replace(inst, inflow_mean=np.array([0.4, 0.0]))
    ep = rollout(i2, lambda t, s: u, rcfg, seed=0)
    kpi = (np.sum((ep.states[1:] @ inst.Phi.T - u[0]) ** 2) + np.sum(ep.overflow + ep.shortfall)) / 5
    assert rep.change_minus[k] == pytest.approx(abs(kpi - rep.base_value), abs=1e-12)
    with pytest.raises(ValueError):
        episode_influence(inst, u, rcfg, size=0.0)


def test_episode_early_termination():
    inst = chain()
    rcfg = RolloutConfig(n_steps=3, executor=ExecutorConfig(horizon=1, block_len=1, mode="tracking"), noise=False)
    u = np.array([[10.0, 5.0]])
    s0 = np.array([10.0, 3.0])
    inst_full = dataclasses.replace(inst, inflow_mean=np.array([1.0, 0.0]))
    rep = episode_influence(inst_full, u, rcfg, s0=s0, size=0.5)
    k = rep.components.index(("capacity", 0))
    assert rep.infeasible[k] and np.isinf(rep.change_minus[k])
    bad = dataclasses.replace(inst, inflow_mean=np.array([2.0, 0.0]))
    with pytest.raises(ValueError):
        episode_influence(bad, u, rcfg, s0=s0)


# ------------------------------------------------------------------------------------------------
# price_sensitivity vs central finite differences
# ------------------------------------------------------------------------------------------------


def _apply(inst, s, x, u, comp, h):
    kind, i = comp
    s, x, u = s.copy(), x.copy(), u.copy()
    if kind == "state":
        s[i] += h
    elif kind == "inflow":
        x[:, i] += h
    elif kind == "capacity":
        c = np.array(inst.capacity); c[i] += h; inst = dataclasses.replace(inst, capacity=c)
    elif kind == "storage":
        st = np.array(inst.storage); st[i] += h; inst = dataclasses.replace(inst, storage=st)
    else:
        u = u.copy(); u.reshape(-1)[i] += h
    return inst, s, x, u


def _fd_prices(inst, s, x, u, cfg, h):
    out = []
    for comp in components(inst, cfg):
        fp = execute(*_apply(inst, s, x, u, comp, h), cfg).objective
        fm = execute(*_apply(inst, s, x, u, comp, -h), cfg).objective
        out.append((fp - fm) / (2 * h))
    return np.array(out)


def _ok_points(mode, want=2):
    found = []
    for seed in range(300, 360):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(3, 6))
        inst = generate_instance(n, int(rng.integers(1, n + 1)), seed=seed, capacity_scale=float(rng.uniform(0.3, 1.0)))
        H, L = int(rng.integers(1, 4)), int(rng.integers(1, 3))
        cfg = ExecutorConfig(horizon=H, block_len=L, mode=mode, rho=1e-2, slack_quad=1e-2)
        x = np.tile(inst.inflow_mean, (H, 1)) * rng.uniform(0.5, 2.0, (H, n))
        u = (inst.Phi @ inst.s0)[None, :] * rng.uniform(0.2, 1.5, (cfg.n_blocks, inst.n_regions))
        if execute(inst, inst.s0, x, u, cfg).status != "optimal":
            continue
        if identify(inst, inst.s0, x, u, cfg).status != "ok":
            continue
        res = execute(inst, inst.s0, x, u, cfg)
        if not any(np.any(v) for k, v in res.active.items()):
            continue  # want constraint prices in play
        found.append((inst, inst.s0, x, u, cfg))
        if len(found) == want:
            break
    assert found, "no ok point found"
    return found


@pytest.mark.parametrize("mode", ["tracking", "bands"])
def test_price_sensitivity_matches_central_differences(mode):
    for inst, s, x, u, cfg in _ok_points(mode):
        p = price_sensitivity(inst, s, x, u, cfg)
        F1, F2 = _fd_prices(inst, s, x, u, cfg, 1e-5), _fd_prices(inst, s, x, u, cfg, 1e-4)
        assert np.max(np.abs(F1 - F2)) <= 1e-6 * (1 + np.max(np.abs(F1)))  # smooth here
        assert p.shape == (len(components(inst, cfg)),)
        assert np.max(np.abs(p - F1)) <= 1e-6 * (1 + np.max(np.abs(p))), (mode, p, F1)


@pytest.mark.parametrize("mode", ["tracking", "bands"])
def test_price_sensitivity_storage_and_capacity_binding(mode):
    # node 1 wants to rise above its storage (s_hi binds) and node 0 drains at edge capacity (a_hi binds)
    inst = chain()
    cfg = ExecutorConfig(horizon=2, block_len=1, mode=mode, rho=1e-2)
    s = np.array([3.0, 9.5]); x = np.array([[0.5, 0.3], [0.4, 0.2]]); u = np.array([[2.0, 15.0], [2.5, 15.0]])
    assert identify(inst, s, x, u, cfg).status == "ok"
    p = price_sensitivity(inst, s, x, u, cfg)
    comps = components(inst, cfg)
    assert p[comps.index(("storage", 1))] < -1.0
    F = _fd_prices(inst, s, x, u, cfg, 1e-5)
    assert np.max(np.abs(p - F)) <= 1e-6 * (1 + np.max(np.abs(p)))


def test_price_sensitivity_requires_optimal():
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    with pytest.raises(ValueError):
        price_sensitivity(inst, np.array([10.0, 3.0]), np.array([[2.0, 0.0]]), np.array([[1.0, 1.0]]), cfg)


# ------------------------------------------------------------------------------------------------
# fixtures
# ------------------------------------------------------------------------------------------------


def _common_fixture_checks(fx):
    inst = fx.inst
    assert execute(inst, fx.s, fx.x_forecast, fx.u, fx.cfg).status == "optimal"
    assert fx.cfg.rho >= 1e-3 and fx.cfg.slack_quad >= 1e-3
    for arr in (inst.capacity, inst.storage, inst.inflow_mean, fx.s, fx.x_forecast, fx.u):
        assert np.all(np.asarray(arr) >= 0) and np.max(np.abs(arr)) <= 20
    assert np.all(fx.s <= inst.storage)
    assert fx.mask.dtype == bool and fx.mask.shape == (inst.n_actions,)
    assert fx.x_forecast.shape == (fx.cfg.horizon, inst.n_nodes) and fx.u.shape == (fx.cfg.n_blocks, inst.n_regions)
    # instance follows the instance generator's conventions
    E = inst.n_edges
    B = np.zeros_like(inst.B)
    B[inst.edges[:, 0], np.arange(E)] = -1; B[inst.edges[:, 1], np.arange(E)] = 1
    B[inst.outlet_nodes, E + np.arange(inst.n_outlets)] = -1
    assert np.array_equal(B, inst.B)
    Phi = np.zeros((inst.n_regions, inst.n_nodes)); Phi[inst.region, np.arange(inst.n_nodes)] = 1
    assert np.array_equal(Phi, inst.Phi)


def test_decoy_fixture():
    fx = decoy_fixture()
    _common_fixture_checks(fx)
    inst, d = fx.inst, fx.planted["decoy"][1]
    assert fx.name == "decoy" and fx.planted["decoy"][0] == "inflow" and fx.cfg.mode == "tracking"
    assert fx.rollout is not None and fx.rollout.noise and fx.rollout.n_steps >= 20
    assert fx.rollout.executor == fx.cfg

    # (a) structural separation
    G = nx.Graph(); G.add_nodes_from(range(inst.n_nodes)); G.add_edges_from(map(tuple, inst.edges))
    comp = nx.node_connected_component(G, d)
    E = inst.n_edges
    endpoints = set()
    for j in np.flatnonzero(fx.mask):
        endpoints |= set(map(int, inst.edges[j])) if j < E else {int(inst.outlet_nodes[j - E])}
    assert not comp & endpoints
    for r in {int(inst.region[i]) for i in comp}:
        assert set(np.flatnonzero(inst.region == r).tolist()) <= comp

    # (b) causal irrelevance at the snapshot and along the trajectory
    rep = influence(inst, fx.s, fx.x_forecast, fx.u, fx.cfg, outcome="action", size=0.1, mask=fx.mask)
    assert rep.scores[rep.components.index(("inflow", d))] <= 1e-9
    run = lambda i, seed: rollout(i, lambda t, s: fx.u, fx.rollout, seed, s0=fx.s)
    base = run(inst, fx.seed)
    for dl in (0.1, -0.1):
        mean = np.array(inst.inflow_mean); mean[d] += dl
        ep = run(dataclasses.replace(inst, inflow_mean=mean), fx.seed)
        assert ep.terminated_at is None
        assert np.max(np.abs(ep.actions[:, fx.mask].sum(1) - base.actions[:, fx.mask].sum(1))) <= 1e-9

    # (c) statistical correlation
    for seed in fx.seed + np.arange(5):
        ep = run(inst, int(seed))
        assert ep.terminated_at is None
        assert np.corrcoef(ep.inflows[:, d], ep.actions[:, fx.mask].sum(1))[0, 1] >= 0.8

    # (d) something else matters
    others = [sc for c, sc in zip(rep.components, rep.scores) if c != ("inflow", d)]
    assert max(others) >= 1e-3


@pytest.mark.parametrize("mode", ["tracking", "bands"])
def test_symmetric_pair_fixture(mode):
    fx = symmetric_pair_fixture(mode)
    _common_fixture_checks(fx)
    inst, pl = fx.inst, fx.planted
    assert fx.cfg.mode == mode and fx.mask.all() and fx.name == "symmetric_pair"
    pn, pa, pr = (np.asarray(pl[k]) for k in ("node_perm", "action_perm", "region_perm"))
    for p in (pn, pa, pr):
        assert np.array_equal(p[p], np.arange(p.size))  # involution
    assert np.array_equal(inst.B[pn][:, pa], inst.B)
    assert np.array_equal(inst.capacity[pa], inst.capacity)
    for arr in (inst.storage, inst.inflow_mean, fx.s):
        assert np.array_equal(arr[pn], arr)
    assert np.array_equal(fx.x_forecast[:, pn], fx.x_forecast)
    assert np.array_equal(inst.Phi[pr][:, pn], inst.Phi)
    assert np.array_equal(fx.u[:, pr], fx.u)

    # sigma exchanges c1 and c2
    nb = fx.cfg.n_blocks
    def sigma(c):
        kind, i = c
        if kind in ("state", "inflow", "storage"):
            return kind, int(pn[i])
        if kind == "capacity":
            return kind, int(pa[i])
        b, r = divmod(i, inst.n_regions)
        return kind, b * inst.n_regions + int(pr[r])
    kinds = set()
    for c1, c2 in pl["pairs"]:
        assert c1 != c2 and sigma(c1) == c2 and sigma(c2) == c1
        kinds.add(c1[0])
    assert {"state", "capacity"} <= kinds

    for outcome in ("objective", "action"):
        rep = influence(inst, fx.s, fx.x_forecast, fx.u, fx.cfg, outcome=outcome, size=0.1, mask=fx.mask)
        assert not rep.infeasible.any()
        sc = rep.scores
        S = np.max(np.abs(sc))
        for c1, c2 in pl["pairs"]:
            k1, k2 = rep.components.index(c1), rep.components.index(c2)
            assert abs(sc[k1] - sc[k2]) <= 1e-8 * (1 + S)
            assert sc[k1] >= 1e-6 and sc[k2] >= 1e-6
            assert rep.ranks[k1] == rep.ranks[k2]
            for k in range(sc.size):
                if k in (k1, k2):
                    continue
                for kk in (k1, k2):
                    dist = abs(sc[k] - sc[kk])
                    assert not (1e-8 * (1 + S) < dist <= 1e-5 * (1 + S)), (outcome, c1, rep.components[k])

        # the whole report is sigma-invariant (up to solver precision)
        for c in rep.components:
            k1, k2 = rep.components.index(c), rep.components.index(sigma(c))
            assert abs(sc[k1] - sc[k2]) <= 1e-8 * (1 + S)


def test_symmetric_pair_fixture_bad_mode():
    with pytest.raises(ValueError):
        symmetric_pair_fixture("other")


def test_constraint_only_fixture():
    fx = constraint_only_fixture()
    _common_fixture_checks(fx)
    assert fx.name == "constraint_only" and fx.cfg.mode == "tracking" and fx.mask.all()
    kind, j = fx.planted["constraint"]
    assert kind == "capacity"
    inst = fx.inst
    res = execute(inst, fx.s, fx.x_forecast, fx.u, fx.cfg)

    # (a)
    assert abs(res.a[0, j] - inst.capacity[j]) <= 1e-9 and res.multipliers["a_hi"][0, j] >= 1e-3
    rep_id = identify(inst, fx.s, fx.x_forecast, fx.u, fx.cfg)
    assert rep_id.status == "ok" and rep_id.rank_m == 0

    # (b)
    rep = influence(inst, fx.s, fx.x_forecast, fx.u, fx.cfg, outcome="action", size=0.01)
    for c in rep.components:
        if c[0] == "plan" or c == ("capacity", j):
            for dl in (0.01, -0.01):
                r2 = execute(*perturb(inst, fx.s, fx.x_forecast, fx.u, c, dl)[:4], fx.cfg)
                assert r2.status == "optimal" and same_active_set(res, r2)
            k = rep.components.index(c)
            assert not rep.infeasible[k]
            if c[0] == "plan":
                assert rep.scores[k] <= 1e-9
    k = rep.components.index(("capacity", j))
    assert np.isfinite(rep.scores[k]) and rep.scores[k] >= 0.005

    # (c)
    p = price_sensitivity(inst, fx.s, fx.x_forecast, fx.u, fx.cfg)
    assert p[components(inst, fx.cfg).index(("capacity", j))] <= -1e-3
    F = _fd_prices(inst, fx.s, fx.x_forecast, fx.u, fx.cfg, 1e-5)
    assert np.max(np.abs(p - F)) <= 1e-6 * (1 + np.max(np.abs(p)))


def test_fixtures_are_fresh_objects():
    a, b = constraint_only_fixture(), constraint_only_fixture()
    a.u[0, 0] = 99.0
    assert b.u[0, 0] != 99.0
