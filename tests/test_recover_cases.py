import math

import cvxpy as cp
import numpy as np
import pytest

from rhplan.executor import ExecutorConfig, execute
from rhplan.identify import _slacks, identify
from rhplan.instance import Instance, generate_instance
from rhplan.recover import class_distance_bound, recover_plan
from rhplan.executor import _build_qp, _validate_config, expand_plan
from rhplan.identify import _linear_system


def chain(cap=1.0):
    B = np.array([[-1.0, 0.0], [1.0, -1.0]])
    return Instance(n_nodes=2, n_regions=2, edges=np.array([[0, 1]]), outlet_nodes=np.array([1]), B=B,
                    capacity=np.array([cap, cap]), storage=np.array([10.0, 10.0]), region=np.array([0, 1]),
                    Phi=np.eye(2), inflow_mean=np.array([0.5, 0.0]), inflow_std=np.zeros(2),
                    s0=np.array([3.0, 3.0]), capacity_scale=1.0, seed=0)


def random_case(seed, mode):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 9))
    R = int(rng.integers(1, n + 1))
    inst = generate_instance(n, R, seed=seed, capacity_scale=float(rng.choice([0.3, 1.0, 3.0])))
    H, L = int(rng.integers(1, 6)), int(rng.integers(1, 3))
    cfg = ExecutorConfig(horizon=H, block_len=L, mode=mode, rho=float(rng.choice([1e-3, 1e-2, 1e-1])),
                         slack_quad=float(rng.choice([1e-3, 1e-2])), band_width=float(rng.choice([0.0, 0.1, 0.5])))
    x = np.tile(inst.inflow_mean, (H, 1)) * rng.uniform(0.5, 1.5, (H, n))
    base = inst.Phi @ inst.s0
    u_true = np.maximum(base[None, :] * rng.uniform(-0.2, 1.8, (cfg.n_blocks, R)), 0.0)
    u_prior = base[None, :] * rng.uniform(-0.5, 2.0, (cfg.n_blocks, R))
    return inst, inst.s0.copy(), x, u_true, cfg, u_prior


def tol(v):
    return 1e-5 * (1.0 + float(np.max(np.abs(v))))


def reference(inst, s, x, a_obs, cfg, active, u_prior):
    """Independent lifted formulation in cvxpy (u, z, nu, lam), solved by Clarabel. Returns u or None."""
    p = _validate_config(cfg)
    H, R = p["H"], inst.n_regions
    qp = _build_qp(inst, s, x, np.zeros((H, R)), p)
    lin = _linear_system(inst, p, np.zeros((H, R)))
    P, A, G, dq, dh = lin["P"], lin["A_eq"], lin["G"], lin["dq"], lin["dh"]
    mask = np.concatenate([np.asarray(active[k]).reshape(-1) for k in lin["offsets"]])
    ia, ii = np.flatnonzero(mask), np.flatnonzero(~mask)
    d, N, m = lin["d_u"], lin["N"], inst.n_actions
    u, z = cp.Variable(d), cp.Variable(N)
    nu, lam = cp.Variable(A.shape[0]), cp.Variable(ia.size)
    h = qp["h"] + dh @ u
    cons = [P @ z + qp["q"] + dq @ u + A.T @ nu + (G[ia].T @ lam if ia.size else 0) == 0,
            A @ z == qp["b_eq"], z[:m] == a_obs, u >= 0]
    if ia.size:
        cons += [G[ia] @ z == h[ia], lam >= 0]
    if ii.size:
        cons += [G[ii] @ z <= h[ii]]
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(u - u_prior.reshape(-1))), cons)
    prob.solve(solver="CLARABEL", tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11, max_iter=500)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return None
    return u.value.reshape(cfg.n_blocks, R)


# ------------------------------------------------------------------------------------------------
# (i), (ii) on random generated instances, both modes
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["tracking", "bands"])
def test_random_instances_fit_and_distance(mode):
    n_checked = 0
    for seed in range(40):
        inst, s, x, u_true, cfg, u_prior = random_case(seed, mode)
        out = class_distance_bound(inst, s, x, u_true, cfg, u_prior)
        assert out.status == "optimal", seed
        a_obs = execute(inst, s, x, u_true, cfg).a[0]
        # (i) the recovered plan reproduces the observed action
        again = execute(inst, s, x, out.u, cfg)
        assert np.max(np.abs(again.a[0] - a_obs)) <= tol(a_obs), seed
        assert out.fit_residual <= tol(a_obs), seed
        assert out.fit_residual == pytest.approx(float(np.max(np.abs(again.a[0] - a_obs))), abs=1e-12)
        # (ii) no farther from the prior than the true plan
        assert out.distance <= np.linalg.norm(u_true - u_prior) + tol(u_true), seed
        assert out.distance == pytest.approx(float(np.linalg.norm(out.u - u_prior)), abs=1e-12)
        assert out.u.shape == u_prior.shape and np.min(out.u) >= -tol(out.u)
        assert np.array_equal(out.exec_result.a, again.a)
        n_checked += 1
    assert n_checked == 40


@pytest.mark.parametrize("mode", ["tracking", "bands"])
def test_matches_independent_lifted_formulation(mode):
    for seed in range(100, 112):
        inst, s, x, u_true, cfg, u_prior = random_case(seed, mode)
        res = execute(inst, s, x, u_true, cfg)
        out = recover_plan(inst, s, x, res.a[0], cfg, res.active, u_prior)
        ref = reference(inst, s, x, res.a[0], cfg, res.active, u_prior)
        assert out.status == "optimal" and ref is not None
        assert np.max(np.abs(out.u - ref)) <= 1e-4 * (1 + np.max(np.abs(ref))), seed
        # the reference is an interior-point point, so it can only be (slightly) worse
        assert out.distance <= np.linalg.norm(ref - u_prior) + 1e-6 * (1 + out.distance)


# ------------------------------------------------------------------------------------------------
# (iii) identified points: u_hat == u_true
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["tracking", "bands"])
def test_identified_points_recover_truth(mode):
    found = 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(3, 8))
        R = int(rng.integers(1, 3))
        inst = generate_instance(n, R, seed=seed, capacity_scale=3.0)
        H = int(rng.integers(1, 4))
        cfg = ExecutorConfig(horizon=H, block_len=H, mode=mode, rho=1e-2, band_width=0.1,
                             slack_lin=float(rng.choice([0.1, 1.0, 10.0])), slack_quad=float(rng.choice([1e-2, 1.0])))
        x = np.tile(inst.inflow_mean, (H, 1))
        u_true = (inst.Phi @ inst.s0)[None, :] * rng.uniform(0.3, 1.7, (1, R))
        rep = identify(inst, inst.s0, x, u_true, cfg)
        if rep.status != "ok" or rep.rank_m != rep.d_u:
            continue
        u_prior = u_true + rng.normal(0.0, 2.0, u_true.shape)
        out = class_distance_bound(inst, inst.s0, x, u_true, cfg, u_prior)
        assert out.status == "optimal"
        assert np.max(np.abs(out.u - u_true)) <= tol(u_true), seed
        found += 1
        if found >= 6:
            break
    assert found >= 3, "too few identified points"


def test_interior_chain_any_prior_recovers_truth():
    inst = chain(cap=5.0)
    for mode in ("tracking",):
        cfg = ExecutorConfig(horizon=1, block_len=1, mode=mode)
        s, x, u_true = np.array([3.0, 3.0]), np.zeros((1, 2)), np.array([[2.5, 2.8]])
        rep = identify(inst, s, x, u_true, cfg)
        assert rep.status == "ok" and rep.rank_m == rep.d_u
        for u_prior in (np.zeros((1, 2)), np.array([[-3.0, 9.0]]), np.array([[100.0, -100.0]])):
            out = class_distance_bound(inst, s, x, u_true, cfg, u_prior)
            assert out.status == "optimal" and np.max(np.abs(out.u - u_true)) <= 1e-5


# ------------------------------------------------------------------------------------------------
# (iv) active u >= 0 bound and active region boundary
# ------------------------------------------------------------------------------------------------


def test_u_bound_active_saturated_chain():
    # both flows at capacity: the class is large; a negative prior is projected onto u >= 0
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    s, x, u_true = np.array([3.0, 3.0]), np.zeros((1, 2)), np.array([[0.0, 2.0]])
    u_prior = np.array([[-1.0, 2.0]])
    out = class_distance_bound(inst, s, x, u_true, cfg, u_prior)
    assert out.status == "optimal"
    assert abs(out.u[0, 0]) <= 1e-7  # bound active with a positive multiplier
    assert np.min(out.u) >= 0.0
    assert out.fit_residual <= 1e-5
    assert out.distance <= np.linalg.norm(u_true - u_prior) + 1e-5
    ref = reference(inst, s, x, execute(inst, s, x, u_true, cfg).a[0], cfg,
                    execute(inst, s, x, u_true, cfg).active, u_prior)
    assert np.max(np.abs(out.u - ref)) <= 1e-5


def test_prior_on_bound_degenerate():
    # prior sits exactly on u >= 0 (active bound with zero multiplier): an IPM stops short; polish must not
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    s, x, u_true = np.array([3.0, 3.0]), np.zeros((1, 2)), np.array([[0.0, 2.0]])
    u_prior = np.array([[0.0, 2.5]])
    out = class_distance_bound(inst, s, x, u_true, cfg, u_prior)
    assert out.status == "optimal" and out.u[0, 0] >= 0.0 and out.u[0, 0] <= 1e-9
    assert out.fit_residual <= 1e-5


def test_random_negative_priors_hit_bound():
    hits = 0
    for mode in ("tracking", "bands"):
        for seed in range(200, 215):
            inst, s, x, u_true, cfg, _ = random_case(seed, mode)
            u_prior = -np.abs(u_true) - 1.0  # every entry wants to go negative
            out = class_distance_bound(inst, s, x, u_true, cfg, u_prior)
            assert out.status == "optimal"
            assert np.min(out.u) >= -tol(out.u)
            a_obs = execute(inst, s, x, u_true, cfg).a[0]
            assert out.fit_residual <= tol(a_obs)
            assert out.distance <= np.linalg.norm(u_true - u_prior) + tol(u_true)
            hits += int(np.any(np.abs(out.u) <= 1e-9))
    assert hits > 0


def test_region_boundary_active():
    # Saturated chain: the region is "both flows at capacity", i.e. lam_a_hi >= 0. A prior far below the
    # class pushes the recovery onto the region boundary, where a capacity multiplier hits zero.
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    s, x, u_true = np.array([3.0, 3.0]), np.zeros((1, 2)), np.array([[0.0, 2.0]])
    found = False
    for u_prior in (np.array([[5.0, 0.0]]), np.array([[3.0, 3.0]]), np.array([[4.0, 1.0]])):
        out = class_distance_bound(inst, s, x, u_true, cfg, u_prior)
        assert out.status == "optimal" and out.fit_residual <= 1e-5
        assert out.region_margin >= -1e-6
        assert out.distance <= np.linalg.norm(u_true - u_prior) + 1e-5
        res = execute(inst, s, x, u_true, cfg)
        ref = reference(inst, s, x, res.a[0], cfg, res.active, u_prior)
        assert np.max(np.abs(out.u - ref)) <= 1e-5
        if out.region_margin <= 1e-6:
            found = True
            assert out.ident.status == "degenerate"  # on the boundary
    assert found


# ------------------------------------------------------------------------------------------------
# (v) region_margin definition
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["tracking", "bands"])
def test_region_margin_definition(mode):
    for seed in range(300, 315):
        inst, s, x, u_true, cfg, u_prior = random_case(seed, mode)
        res_true = execute(inst, s, x, u_true, cfg)
        out = recover_plan(inst, s, x, res_true.a[0], cfg, res_true.active, u_prior)
        assert out.status == "optimal"
        er = out.exec_result
        p = _validate_config(cfg)
        slk = _slacks(inst, p, expand_plan(out.u, cfg, inst.n_regions), er)
        vals = []
        for key, msk in res_true.active.items():  # the SUPPLIED mask, not er.active
            vals += list(er.multipliers[key][msk]) + list(slk[key][~msk])
        assert set(res_true.active) == set(er.multipliers) - {"nu"}
        expected = min(vals) if vals else math.inf
        assert out.region_margin == pytest.approx(expected, abs=1e-12)
        assert out.region_margin >= -1e-6


def test_region_margin_uses_supplied_mask():
    # mask from one plan, recovery run at a plan whose own executor mask differs on some rows:
    # region_margin must follow the supplied mask
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    s, x = np.array([3.0, 3.0]), np.zeros((1, 2))
    res = execute(inst, s, x, np.array([[0.0, 2.0]]), cfg)
    out = recover_plan(inst, s, x, res.a[0], cfg, res.active, np.array([[3.0, 3.0]]))
    er = out.exec_result
    slk = _slacks(inst, _validate_config(cfg), expand_plan(out.u, cfg, 2), er)
    vals = [v for k, msk in res.active.items() for v in list(er.multipliers[k][msk]) + list(slk[k][~msk])]
    assert out.region_margin == pytest.approx(min(vals), abs=1e-12)


# ------------------------------------------------------------------------------------------------
# Infeasibility, outputs, validation, purity
# ------------------------------------------------------------------------------------------------


def test_infeasible_bands_mode_and_fields_none():
    inst = chain()
    cfg = ExecutorConfig(horizon=2, block_len=1, mode="bands")
    s, x = np.array([3.0, 3.0]), np.tile(inst.inflow_mean, (2, 1))
    res = execute(inst, s, x, np.array([[2.0, 2.5], [2.0, 2.5]]), cfg)
    mask = {k: v.copy() for k, v in res.active.items()}
    mask["a_hi"][0, :] = True  # claims both first flows at capacity
    a_obs = res.a[0].copy()
    if np.all(np.abs(a_obs - inst.capacity) < 1e-3):
        pytest.skip("action already saturated")
    out = recover_plan(inst, s, x, a_obs, cfg, mask, np.zeros((2, 2)))
    assert out.status == "infeasible"
    assert out.u is None and out.distance is None and out.fit_residual is None
    assert out.region_margin is None and out.exec_result is None and out.ident is None


def test_ident_and_exec_result_consistent():
    inst = chain(cap=5.0)
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    s, x, u_true = np.array([3.0, 3.0]), np.zeros((1, 2)), np.array([[2.5, 2.8]])
    out = class_distance_bound(inst, s, x, u_true, cfg, np.zeros((1, 2)))
    ref = identify(inst, s, x, out.u, cfg)
    assert out.ident.status == ref.status and out.ident.rank_m == ref.rank_m
    assert np.allclose(out.exec_result.a, execute(inst, s, x, out.u, cfg).a, atol=1e-12)


def _base():
    inst = chain()
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="tracking")
    s, x = np.array([3.0, 3.0]), np.zeros((1, 2))
    res = execute(inst, s, x, np.array([[2.0, 2.0]]), cfg)
    return inst, cfg, s, x, res


@pytest.mark.parametrize("bad", [np.zeros(3), np.zeros((1, 2)), np.array([np.nan, 0.0]), np.array([np.inf, 0.0]),
                                 np.array([1 + 1j, 0.0]), np.array([True, False]), np.array(["a", "b"]), None])
def test_validation_a_obs(bad):
    inst, cfg, s, x, res = _base()
    with pytest.raises(ValueError):
        recover_plan(inst, s, x, bad, cfg, res.active, np.zeros((1, 2)))


@pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.zeros(2), np.array([[np.nan, 0.0]]),
                                 np.array([[1j, 0.0]]), np.array([[True, False]])])
def test_validation_u_prior(bad):
    inst, cfg, s, x, res = _base()
    with pytest.raises(ValueError):
        recover_plan(inst, s, x, res.a[0], cfg, res.active, bad)


def test_validation_mask():
    inst, cfg, s, x, res = _base()
    act = res.active
    bads = [
        {k: v for k, v in act.items() if k != "s_hi"},
        dict(act, b_lo=np.zeros((1, 2), dtype=bool)),  # bands key in tracking mode
        dict(act, a_lo=np.zeros((2, 2), dtype=bool)),
        dict(act, a_lo=act["a_lo"].astype(int)),
        dict(act, a_lo=act["a_lo"].astype(float)),
        "not a dict",
    ]
    for bad in bads:
        with pytest.raises(ValueError):
            recover_plan(inst, s, x, res.a[0], cfg, bad, np.zeros((1, 2)))
    # tracking mask passed in bands mode
    cfg_b = ExecutorConfig(horizon=1, block_len=1, mode="bands")
    with pytest.raises(ValueError):
        recover_plan(inst, s, x, res.a[0], cfg_b, act, np.zeros((1, 2)))
    # lists of bools are a valid mask
    out = recover_plan(inst, s, x, res.a[0], cfg, {k: v.tolist() for k, v in act.items()}, np.zeros((1, 2)))
    assert out.status == "optimal"


def test_validation_executor_inputs_and_physical_infeasibility():
    inst, cfg, s, x, res = _base()
    u0 = np.zeros((1, 2))
    with pytest.raises(ValueError):
        recover_plan(inst, np.zeros(3), x, res.a[0], cfg, res.active, u0)
    with pytest.raises(ValueError):
        recover_plan(inst, s, np.zeros((2, 2)), res.a[0], cfg, res.active, u0)
    with pytest.raises(ValueError):
        recover_plan(inst, np.array([np.nan, 1.0]), x, res.a[0], cfg, res.active, u0)
    with pytest.raises(ValueError):
        recover_plan(inst, s, x, res.a[0], ExecutorConfig(horizon=1, block_len=1, mode="tracking", rho=0.0),
                     res.active, u0)
    with pytest.raises(ValueError):
        recover_plan(inst, s, x, res.a[0], ExecutorConfig(horizon=1, block_len=1, mode="nope"), res.active, u0)
    with pytest.raises(ValueError):
        recover_plan(inst, s, x, res.a[0], "cfg", res.active, u0)
    # physically infeasible horizon: a flood no outflow can absorb
    flood = np.array([[50.0, 50.0]])
    with pytest.raises(ValueError):
        recover_plan(inst, s, flood, res.a[0], cfg, res.active, u0)
    with pytest.raises(ValueError):
        class_distance_bound(inst, s, flood, u0, cfg, u0)
    with pytest.raises(ValueError):
        class_distance_bound(inst, s, x, u0, cfg, np.zeros((3, 2)))


def test_inputs_not_modified_and_deterministic():
    inst, s, x, u_true, cfg, u_prior = random_case(7, "bands")
    res = execute(inst, s, x, u_true, cfg)
    a_obs, mask = res.a[0].copy(), {k: v.copy() for k, v in res.active.items()}
    copies = (s.copy(), x.copy(), a_obs.copy(), u_prior.copy(), {k: v.copy() for k, v in mask.items()})
    o1 = recover_plan(inst, s, x, a_obs, cfg, mask, u_prior)
    o2 = recover_plan(inst, s, x, a_obs, cfg, mask, u_prior)
    assert np.array_equal(o1.u, o2.u) and o1.region_margin == o2.region_margin
    for a, b in zip((s, x, a_obs, u_prior), copies[:4]):
        assert np.array_equal(a, b)
    for k in mask:
        assert np.array_equal(mask[k], copies[4][k])
    o1.u[0, 0] = -99.0  # the result does not alias inputs
    assert np.array_equal(u_prior, copies[3])
