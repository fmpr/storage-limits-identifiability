import dataclasses

import cvxpy as cp
import numpy as np
import pytest

from rhplan.executor import ACTIVE_TOL, ExecutorConfig, execute, expand_plan, first_action
from rhplan.instance import generate_instance, is_feasible

TRACK_KEYS = {"a_lo", "a_hi", "s_lo", "s_hi"}
BAND_KEYS = TRACK_KEYS | {"b_lo", "b_hi", "xi_lo", "xi_hi"}


def _case(seed, mode, n=12, R=3, H=6, L=2, scale=1.0, **kw):
    rng = np.random.default_rng(seed)
    inst = generate_instance(n, R, seed=seed, capacity_scale=scale)
    cfg = ExecutorConfig(H, L, mode, **kw)
    x = np.clip(inst.inflow_mean + inst.inflow_std * rng.standard_normal((H, n)), 0, None)
    u = (inst.Phi @ inst.storage)[None, :] * rng.uniform(0.0, 1.0, (cfg.n_blocks, R))
    return inst, np.array(inst.s0), x, u, cfg


def _reference(inst, s0, x, t, cfg):
    H, m, n, R = cfg.horizon, inst.n_actions, inst.n_nodes, inst.n_regions
    a, s = cp.Variable((H, m)), cp.Variable((H, n))
    cons = [a >= 0, a <= np.tile(inst.capacity, (H, 1)), s >= 0, s <= np.tile(inst.storage, (H, 1))]
    for k in range(H):
        cons.append(s[k] == (s0 if k == 0 else s[k - 1]) + inst.B @ a[k] + x[k])
    obj = cfg.rho * cp.sum_squares(a)
    if cfg.mode == "tracking":
        obj += cp.sum_squares(s @ inst.Phi.T - t)
    else:
        xl, xh = cp.Variable((H, R)), cp.Variable((H, R))
        w = cfg.band_width
        cons += [s @ inst.Phi.T >= t - w - xl, s @ inst.Phi.T <= t + w + xh, xl >= 0, xh >= 0]
        obj += cfg.slack_lin * cp.sum(xl + xh) + cfg.slack_quad * (cp.sum_squares(xl) + cp.sum_squares(xh))
    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=cp.CLARABEL)
    return prob.value


def _lagrangian(inst, s0, x, t, cfg, a, s, xl, xh, mu):
    """The module-docstring Lagrangian, written out literally."""
    L = cfg.rho * np.sum(a * a)
    if cfg.mode == "tracking":
        L += np.sum((s @ inst.Phi.T - t) ** 2)
    else:
        L += np.sum(cfg.slack_lin * (xl + xh) + cfg.slack_quad * (xl * xl + xh * xh))
    w = cfg.band_width
    for k in range(cfg.horizon):
        prev = s0 if k == 0 else s[k - 1]
        L += mu["nu"][k] @ (s[k] - prev - inst.B @ a[k] - x[k])
        L += mu["a_lo"][k] @ (-a[k]) + mu["a_hi"][k] @ (a[k] - inst.capacity)
        L += mu["s_lo"][k] @ (-s[k]) + mu["s_hi"][k] @ (s[k] - inst.storage)
        if cfg.mode == "bands":
            Ps = inst.Phi @ s[k]
            L += mu["b_lo"][k] @ (t[k] - w - xl[k] - Ps) + mu["b_hi"][k] @ (Ps - t[k] - w - xh[k])
            L += mu["xi_lo"][k] @ (-xl[k]) + mu["xi_hi"][k] @ (-xh[k])
    return L


def _slacks(inst, t, cfg, res):
    out = {"a_lo": res.a, "a_hi": inst.capacity - res.a, "s_lo": res.s, "s_hi": inst.storage - res.s}
    if cfg.mode == "bands":
        Ps = res.s @ inst.Phi.T
        w = cfg.band_width
        out.update({"b_lo": Ps - t + w + res.xi_lo, "b_hi": t + w + res.xi_hi - Ps,
                    "xi_lo": res.xi_lo, "xi_hi": res.xi_hi})
    return out


def test_n_blocks_and_expand_plan_edges():
    assert ExecutorConfig(1, 1, "tracking").n_blocks == 1
    assert ExecutorConfig(4, 7, "tracking").n_blocks == 1
    assert ExecutorConfig(6, 3, "bands").n_blocks == 2
    cfg = ExecutorConfig(4, 7, "tracking")
    u = np.array([[1.0, 2.0, 3.0]])
    assert np.array_equal(expand_plan(u, cfg, 3), np.tile(u, (4, 1)))
    for bad in (np.zeros((1, 2)), np.zeros(3), np.zeros((2, 3)), np.zeros((1, 3, 1))):
        with pytest.raises(ValueError):
            expand_plan(bad, cfg, 3)


@pytest.mark.parametrize("mode", ["tracking", "bands"])
@pytest.mark.parametrize("seed", range(6))
def test_certificate_reference_and_signs(mode, seed):
    scale = [1.0, 0.5, 0.3][seed % 3]
    inst, s0, x, u, cfg = _case(seed, mode, scale=scale, rho=[1e-2, 1e-3, 0.3][seed % 3])
    if not is_feasible(inst, s0, x):
        pytest.skip("infeasible draw")
    res = execute(inst, s0, x, u, cfg)
    assert res.status == "optimal"
    H, R = cfg.horizon, inst.n_regions
    keys = BAND_KEYS if mode == "bands" else TRACK_KEYS
    assert set(res.multipliers) == keys | {"nu"} and set(res.active) == keys
    if mode == "tracking":
        assert res.xi_lo is None and res.xi_hi is None
    else:
        assert res.xi_lo.shape == (H, R) and res.xi_hi.shape == (H, R)

    c = res.certificate
    mmax = max(np.abs(v).max() for v in res.multipliers.values())
    assert c["primal_residual"] < 1e-6
    assert c["stationarity_residual"] < 1e-6 * (1 + mmax)
    assert c["dual_feasibility"] > -1e-8
    assert abs(c["gap"]) <= 1e-7 * (1 + abs(res.objective))
    assert c["dual_value"] == pytest.approx(res.objective - c["complementarity"])

    t = expand_plan(u, cfg, R)
    assert res.objective == pytest.approx(_reference(inst, s0, x, t, cfg), rel=1e-6, abs=1e-6)

    # Stationarity of the literal Lagrangian, by central differences along random directions.
    rng = np.random.default_rng(100 + seed)
    xl = res.xi_lo if mode == "bands" else np.zeros((H, R))
    xh = res.xi_hi if mode == "bands" else np.zeros((H, R))
    point = [res.a, res.s, xl, xh]
    for i in range(4 if mode == "bands" else 2):
        d = rng.standard_normal(point[i].shape)
        hstep = 1e-5
        plus = [p.copy() for p in point]
        minus = [p.copy() for p in point]
        plus[i] += hstep * d
        minus[i] -= hstep * d
        fd = (_lagrangian(inst, s0, x, t, cfg, *plus, res.multipliers)
              - _lagrangian(inst, s0, x, t, cfg, *minus, res.multipliers)) / (2 * hstep)
        assert abs(fd) <= 1e-5 * (1 + mmax) * np.abs(d).sum()

    # Active flags follow the slacks of the returned point; multipliers vanish off the active set.
    for key, sl in _slacks(inst, t, cfg, res).items():
        assert res.active[key].dtype == bool and res.active[key].shape == sl.shape
        assert np.array_equal(res.active[key], sl <= ACTIVE_TOL)
        assert np.all(res.multipliers[key] >= -1e-8)
        assert np.sum(res.multipliers[key] * sl) <= 1e-7 * (1 + abs(res.objective))


def test_objective_recomputed_from_primal():
    inst, s0, x, u, cfg = _case(3, "bands", band_width=0.0)
    res = execute(inst, s0, x, u, cfg)
    t = expand_plan(u, cfg, inst.n_regions)
    f = (cfg.rho * np.sum(res.a ** 2) + cfg.slack_lin * np.sum(res.xi_lo + res.xi_hi)
         + cfg.slack_quad * (np.sum(res.xi_lo ** 2) + np.sum(res.xi_hi ** 2)))
    assert res.objective == pytest.approx(f, rel=1e-12, abs=1e-12)
    assert np.all(res.xi_lo >= -1e-9) and np.all(res.xi_hi >= -1e-9)
    assert t.shape == (cfg.horizon, inst.n_regions)


def test_degenerate_optimum_is_on_the_boundary():
    # Wide bands and no inflow: doing nothing is optimal, every lower action bound is active with a
    # zero multiplier (degenerate). The answer must sit on the bound, not near it.
    inst = generate_instance(10, 3, seed=2)
    cfg = ExecutorConfig(5, 2, "bands", band_width=100.0)
    res = execute(inst, inst.s0, np.zeros((5, 10)), np.tile(inst.Phi @ inst.s0, (3, 1)), cfg)
    assert res.status == "optimal"
    assert np.abs(res.a).max() <= 1e-9
    assert res.active["a_lo"].all() and not res.active["a_hi"].any()
    assert res.objective <= 1e-12


def test_inputs_untouched_and_read_only_ok():
    inst, s0, x, u, cfg = _case(4, "bands")
    for arr in (s0, x, u):
        arr.setflags(write=False)
    copies = [s0.copy(), x.copy(), u.copy()]
    res = execute(inst, s0, x, u, cfg)
    assert res.status == "optimal"
    for orig, cpy in zip((s0, x, u), copies):
        assert np.array_equal(orig, cpy)
    a0 = first_action(res)
    a0[:] = -1.0
    assert np.all(res.a[0] >= -1e-9)


def test_infeasible_result_is_empty():
    inst = generate_instance(8, 2, seed=1, capacity_scale=0.01)
    cfg = ExecutorConfig(3, 2, "bands")
    res = execute(inst, inst.s0, np.full((3, inst.n_nodes), 1e3), np.zeros((2, 2)), cfg)
    assert res.status == "infeasible"
    assert res.a is None and res.s is None and res.xi_lo is None and res.xi_hi is None
    assert res.objective is None
    assert not res.multipliers and not res.active and not res.certificate


def test_feasibility_boundary_still_optimal():
    def mk(sc):
        return generate_instance(12, 3, seed=8, capacity_scale=sc)

    base = mk(1.0)
    x = np.tile(base.inflow_mean, (8, 1)) * 2.5
    s0 = np.asarray(base.storage) * 0.9
    lo, hi = 1e-3, 3.0
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if is_feasible(mk(mid), s0, x) else (mid, hi)
    inst = mk(hi)
    res = execute(inst, s0, x, np.tile(inst.Phi @ s0, (4, 1)), ExecutorConfig(8, 2, "bands"))
    assert res.status == "optimal"
    assert res.certificate["primal_residual"] < 1e-6
    assert abs(res.certificate["gap"]) <= 1e-7 * (1 + abs(res.objective))


def test_validation():
    inst, s0, x, u, cfg = _case(0, "tracking")
    bad_cfgs = [
        dataclasses.replace(cfg, mode="band"),
        dataclasses.replace(cfg, horizon=0),
        dataclasses.replace(cfg, horizon=True),
        dataclasses.replace(cfg, horizon=6.0),
        dataclasses.replace(cfg, block_len=0),
        dataclasses.replace(cfg, rho=0.0),
        dataclasses.replace(cfg, rho=float("nan")),
        dataclasses.replace(cfg, band_width=-0.1),
        dataclasses.replace(cfg, slack_lin=0.0),
        dataclasses.replace(cfg, slack_quad=-1.0),
    ]
    for bad in bad_cfgs:
        with pytest.raises(ValueError):
            execute(inst, s0, x, u, bad)
    with pytest.raises(ValueError):
        execute(inst, s0[:-1], x, u, cfg)
    with pytest.raises(ValueError):
        execute(inst, s0, x[:-1], u, cfg)
    with pytest.raises(ValueError):
        execute(inst, s0, x[:, :-1], u, cfg)
    with pytest.raises(ValueError):
        execute(inst, s0, x, u[:-1], cfg)
    with pytest.raises(ValueError):
        execute(inst, s0, x, u[:, :-1], cfg)
    bad_x = x.copy()
    bad_x[0, 0] = np.inf
    with pytest.raises(ValueError):
        execute(inst, s0, bad_x, u, cfg)
    bad_u = u.copy()
    bad_u[0, 0] = np.nan
    with pytest.raises(ValueError):
        execute(inst, s0, x, bad_u, cfg)
