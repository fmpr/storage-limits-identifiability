"""Validate exact step classification, window identification and the noise-aware strength measure.

Usage: python experiments/fixtures_core.py [--slow]
The default run takes about a minute. --slow includes regressions against logged sweep episodes and rational
degeneracy counts.

Abstract QPs (hand-built reduced PQPs):
  joint switching        a 2-variable counterexample: no single-row drop changes J, dropping both does
  kink                   m = max(theta, 0): one weak row, two pieces
  near-positive          a multiplier of 4e-7 and a slack of 3e-7 are near switches, not weak rows
  LICQ                   certificate valid without LICQ on S+W; unresolved when it fails; singular strong set
  kernel intersection    positive orthant meets ker[1, 1] only at 0
  overlapping selections inconsistent piece choices across steps sharing plan entries
Network fixtures with exact expected values:
  P1  internal transfer, future node bound: rational J, det -625/1294, rank 2 > rank(Phi B) = 1
  P3  identity J_1 = J_0 W holds, J_0 rank deficient, no finite zeros, predicted 39.20 and 262.80
  P4  saturated violation without response; future band row driving today's action (w = 1 and w = 0.1);
      the matched pilot point (12/4, H2, bands, seed 0, event_response, t = 22) has rational action rank 6
Cross-checks: rational J vs the modular ExactJ (6/6 tracking); float J vs identify's J_m (12/4 bands); one-sided differences
on P1; the 12-node instances are the same network for every region count (nested partitions).
"""
from __future__ import annotations

import argparse
import os
import sys
from fractions import Fraction as Fr

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

import core as D  # noqa: E402
from exact import (PQP, Ambiguous, classify, cone_span, kkt, masks, mod_p, network_pqp, rank_q,  # noqa: E402
                       window_identification)
from episodes import analyse_step, fd_forward, make_episode, p3_check, p4_coords, step_record  # noqa: E402
from rhplan.executor import ExecutorConfig, execute  # noqa: E402
from rhplan.identify import identify  # noqa: E402
from rhplan.instance import Instance, generate_instance  # noqa: E402
from rhplan.plans import FAMILIES, sample_schedule  # noqa: E402
from rhplan.rollout import EventSpec, RolloutConfig, forecast, rollout  # noqa: E402
from paths import results  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""), flush=True)


def S(rows):
    return [[str(v) for v in r] for r in rows]


def pqp(Q, c0, Dc, C, d0, Dd, obs):
    return PQP(Q=np.array(Q), c0=c0, Dc=np.array(Dc), C=np.array(C), d0=d0, Dd=np.array(Dd), obs=np.array(obs))


# ---------------------------------------------------------------- abstract QPs

def joint_switching():
    # min 1/2 z'[[1,-1],[-1,2]]z - theta z2, z >= 0, m = z1, at theta = 0 (both rows weakly active).
    P = pqp([[1, -1], [-1, 2]], [0, 0], [[0], [-1]], [[-1, 0], [0, -1]], [0, 0], [[0], [0]], [0])
    J = {A: kkt(P, list(A)).Jy[0][0] for A in ((0, 1), (0,), (1,), ())}
    check("joint switching: single drops agree, the double drop differs",
          J[(0, 1)] == J[(0,)] == J[(1,)] == 0 and J[()] == 1, str(J))
    sc = classify(P, [], [0, 1])
    check("joint switching: classified as a switching witness, not inert",
          sc.status == "switching" and sc.weak == [0, 1] and sc.witness is not None,
          f"{sc.status} W={sc.weak} pieces={[pc.T for pc in sc.pieces or []]} witness={sc.witness}")


def kink():
    P = pqp([[1]], [0], [[-1]], [[-1]], [0], [[0]], [0])
    sc = classify(P, [], [0])
    maps = sorted(str(pc.Jobs[0][0]) for pc in sc.pieces or [])
    check("kink max(theta, 0): two full pieces with maps 0 and 1", sc.status == "switching" and maps == ["0", "1"],
          f"{sc.status} {maps}")


def near_positive():
    P = pqp([[1]], [Fr(4e-7)], [[-1]], [[-1]], [0], [[0]], [0])
    sc = classify(P, [], [0])
    check("near-positive multiplier 4e-7: strong, reported as near switch, not weak",
          sc.status == "smooth" and sc.strong == [0] and not sc.weak and sc.near and sc.near[0][1] == "multiplier"
          and abs(sc.near[0][2] - 4e-7) < 1e-20, f"{sc.status} {sc.near}")
    P = pqp([[1]], [Fr(-3e-7)], [[-1]], [[-1]], [0], [[0]], [0])
    sc = classify(P, [], [0])
    check("near-positive slack 3e-7: inactive, reported as near switch, not weak",
          sc.status == "smooth" and not sc.strong and not sc.weak and sc.near and sc.near[0][1] == "slack",
          f"{sc.status} {sc.near}")


def licq():
    # y2 pinned by y2 <= 0 and -y2 <= 0 (dependent rows); theta moves y1 only: the certificate holds without LICQ.
    P = pqp([[1, 0], [0, 1]], [0, 0], [[-1], [0]], [[0, 1], [0, -1]], [0, 0], [[0], [0]], [0, 1])
    sc = classify(P, [], [0, 1])
    check("LICQ fails on S+W but the certificate holds: inert_cert", sc.status == "inert_cert" and sc.licq_weak is False,
          f"{sc.status} licq_weak={sc.licq_weak}")
    # theta pushes y2: certificate fails, LICQ fails -> unresolved, never inert by default.
    P = pqp([[1, 0], [0, 1]], [0, 0], [[0], [-1]], [[0, 1], [0, -1]], [0, 0], [[0], [0]], [0, 1])
    sc = classify(P, [], [0, 1])
    check("LICQ fails and the certificate fails: unresolved (licq_weak)",
          sc.status == "unresolved" and sc.reasons[0] == "licq_weak", f"{sc.status} {sc.reasons}")
    # A dependent strong set (general rows): the KKT matrix is singular.
    P = pqp([[1, 0], [0, 1]], [1, 1], [[0], [0]], [[1, 1], [2, 2]], [-1, -2], [[0], [0]], [0])
    sc = classify(P, [0, 1], [])
    check("dependent strong rows: unresolved (licq_strong)", sc.status == "unresolved" and sc.reasons[0] == "licq_strong",
          f"{sc.status} {sc.reasons}")


def new_certificates():
    """Check action-map certificate and basic-multiplier reduction."""
    # theta moves y0 (observed) up and y1 (unobserved) down onto y1 >= 0: the full solution switches, the action not.
    P = pqp([[1, 0], [0, 1]], [0, 0], [[-1], [1]], [[0, -1]], [0], [[0]], [0])
    sc = classify(P, [], [0])
    check("action certificate: full map switches, observed map certified linear (inert_act, J_obs = [1])",
          sc.status == "inert_act" and S(sc.Jobs) == [["1"]], f"{sc.status} {S(sc.Jobs or [])}")
    P = pqp([[1, -1], [-1, 2]], [0, 0], [[0], [-1]], [[-1, 0], [0, -1]], [0, 0], [[0], [0]], [0])
    sc = classify(P, [], [0, 1])
    check("action certificate does not fire on the joint-switching QP", sc.status == "switching", sc.status)
    # Two copies of one constraint, both strong: reduce to one, the copy becomes weak, the certificate holds.
    P = pqp([[1, 0], [0, 1]], [-1, -1], [[-1], [0]], [[1, 1], [2, 2]], [1, 2], [[0], [0]], [0, 1])
    sc = classify(P, [0, 1], [])
    check("dependent strong rows reduced to a basic multiplier: inert_cert, one row weak",
          sc.status == "inert_cert" and sc.basic_reduced and len(sc.weak) == 1 and sc.licq_weak is False
          and S(sc.Jobs) == [["1/2"], ["-1/2"]], f"{sc.status} reduced={sc.basic_reduced} W={sc.weak} J={S(sc.Jobs or [])}")


def kernel_intersection():
    orth = [[Fr(1), Fr(0)], [Fr(0), Fr(1)]]
    K = D.null_rational([[Fr(1), Fr(1)]], 2)
    a, b = cone_span(orth, 2, K), cone_span(orth, 2)
    check("implicit equalities after the kernel intersection: orthant meets ker[1,1] at 0 only",
          len(a) == 0 and len(b) == 2, f"dim(orthant cap ker) = {len(a)}, dim(orthant) = {len(b)}")


def overlapping_selections():
    I2 = np.eye(2, dtype=np.int64)
    f = lambda *r: [[Fr(v) for v in row] for row in r]  # noqa: E731
    step0 = [(f([0, 0]), f([1, 0])), (f([1, 0]), f([-1, 0]))]  # min(theta1, 0)
    step1 = [(f([1, 0]), f([1, 0])), (f([0, 0]), f([-1, 0]))]  # max(theta1, 0)
    wi = window_identification([step0, step1], [I2, I2])
    ident = [[str(v) for v in c] for c in wi["I_cur"]]
    check("inconsistent piece choices across overlapping selections: theta1 identified, cone-free bound 0",
          wi["d_cur"] == 1 and wi["d_lb"] == 0 and wi["n_combos"] == 4 and ident == [["1", "0"]],
          f"d_cur={wi['d_cur']} d_lb={wi['d_lb']} I_cur={ident}")
    wi = window_identification([step0], [I2])
    check("one step min(theta1, 0) alone identifies nothing at 0", wi["d_cur"] == 0, f"d_cur={wi['d_cur']}")


def audit_counterexamples():
    """Check that an LP value below LP_ZERO cannot be used as evidence of an exact equality."""
    N = 10 ** 9
    P = pqp([[2, 1], [1, 1]], [0, 0], [[-N, 0], [-2 * N, 1]], [[-1, 0], [0, -1]], [0, 0], [[0, 0], [0, 0]], [0])
    sc = classify(P, [], [0, 1])
    check("thin switching cone (N = 1e9) is not reported inert", sc.status in ("switching", "unresolved"),
          f"{sc.status} {sc.reasons}")
    e = Fr(1, 10 ** 9)
    f = lambda *r: [[Fr(v) for v in row] for row in r]  # noqa: E731
    pieces = [  # m = max(0, x, -x + e y, -y + e z): each linear piece with its cone {rows . v >= 0}
        (f([0, 0, 0]), f([-1, 0, 0], [1, -e, 0], [0, 1, -e])),
        (f([1, 0, 0]), f([1, 0, 0], [2, -e, 0], [1, 1, -e])),
        (f([-1, e, 0]), f([-1, e, 0], [-2, e, 0], [-1, 1 + e, -e])),
        (f([0, -1, e]), f([0, -1, e], [-1, -1, e], [1, -1 - e, e])),
    ]
    try:
        d = window_identification([pieces], [np.eye(3, dtype=np.int64)])["d_cur"]
        ok, det = d == 0, f"d_cur={d}"
    except Ambiguous as ex:
        ok, det = True, f"Ambiguous: {ex}"
    check("thin zero-fibre cone (eps = 1e-9) never overstates identification (truth 0)", ok, det)
    r = rank_q([[-17, 11, 6], [-3, -3, 15], [-128, 68, 87]], 3)
    check("rank_q exact on integer input (rank 2)", r == 2, f"rank {r}")


# ---------------------------------------------------------------- network fixtures

def instance(B, Phi, s0, storage=None, capacity=None):
    B, Phi = np.asarray(B, float), np.asarray(Phi, float)
    n, m = B.shape
    edges, out = [], []
    for v in B.T:
        neg, pos = np.flatnonzero(v < 0), np.flatnonzero(v > 0)
        (edges.append((int(neg[0]), int(pos[0]))) if len(pos) else out.append(int(neg[0])))
    return Instance(n, Phi.shape[0], np.array(edges, int).reshape(-1, 2), np.array(out, int), B,
                    np.array(capacity if capacity is not None else [20] * m, float),
                    np.array(storage if storage is not None else [20] * n, float), np.argmax(Phi, axis=0), Phi,
                    np.zeros(n), np.zeros(n), np.array(s0, float), 1, 0)


def classify_at(inst, cfg, u, x=None):
    x = np.zeros((cfg.horizon, inst.n_nodes)) if x is None else x
    res = execute(inst, inst.s0, x, u, cfg)
    P, sc = analyse_step(inst, cfg, inst.s0, x, u, res)
    return P, sc, res


def fixture_p1():
    inst = instance([[-1, 0], [1, -1]], [[1, 1]], [2, 0])
    cfg = ExecutorConfig(horizon=2, block_len=1, mode="tracking")
    u = np.array([[2.], [.5]])
    P, sc, _ = classify_at(inst, cfg, u)
    J = sc.Jobs
    det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
    rec = step_record(0, inst, cfg, P, sc)
    check("P1: rational J and determinant",
          sc.status == "smooth" and S(J) == [["-25/5176", "-1275/2588"], ["-5075/5176", "-25/2588"]]
          and det == Fr(-625, 1294), f"{sc.status} J={S(J)} det={det}")
    check("P1: rank 2 > rank(Phi B_free) = 1 with a node storage bound active",
          rec["rank_obs"] == 2 and rec["rank_phib_free"] == 1 and rec["state_bound"], str({k: rec[k] for k in (
              "rank_obs", "rank_phib_free", "state_bound")}))
    worst = 0.0
    Jf = np.array([[float(v) for v in r] for r in J])
    for k in range(2):
        for sgn in (1.0, -1.0):
            d = np.zeros(2)
            d[k] = sgn
            for h in (1e-4, 1e-5):
                fd = fd_forward(inst, cfg, inst.s0, np.zeros((2, 2)), u, d, h)
                worst = max(worst, float(np.max(np.abs(fd - Jf @ d))))
    check("P1: one-sided differences (both signs, two scales) match J", worst < 1e-6, f"max err {worst:.1e}")


def fixture_p3():
    B = np.array([[-1., 0.], [1., -1.]])
    inst = Instance(2, 2, np.array([[0, 1]]), np.array([1]), B, np.array([20., 1.]), np.array([20., 20.]),
                    np.array([0, 1]), np.eye(2), np.zeros(2), np.zeros(2), np.array([5., 5.]), 1., 0)
    cfg = ExecutorConfig(horizon=2, block_len=1, mode="tracking")
    P, sc, _ = classify_at(inst, cfg, np.array([[2., 5.], [1.5, 7.]]))
    want = [["-1030100/2080701", "1030100/2080701", "-100/20601", "100/2080701"], ["0", "0", "0", "0"]]
    check("P3: rational J", sc.status == "smooth" and S(sc.Jobs) == want, f"{sc.status} {S(sc.Jobs)}")
    q = p3_check(inst, cfg, P, sc)
    check("P3: identity exact, J_0 rank deficient, no finite zeros, predicted 39.20 and 262.80",
          (q["identity_S"] or q["identity_SW"]) and q["rank_J0"] == 1 and q["found_z"] == []
          and q["pred_z"] == [39.1966, 262.8034], str(q))


def fixture_p4():
    inst = instance([[-1]], [[1]], [5], capacity=[1])
    cfg = ExecutorConfig(horizon=1, block_len=1, mode="bands")
    P, sc, _ = classify_at(inst, cfg, np.array([[0.]]))
    bhi = P.offsets["b_hi"][0].start
    lam = sc.lam.get(bhi, None)
    c = p4_coords(inst, cfg, P, sc)
    check("P4 saturated: action 1, xi_hi 39/10, multiplier M + 2 eps xi exactly, no response",
          sc.status in ("smooth", "inert_cert") and sc.y[0] == 1 and sc.y[2] == Fr(39, 10)
          and lam is not None and lam / P.sigma == 10 + 2 * Fr(1, 100) * Fr(39, 10) and c == [(0, 0, "violation", False)],
          f"{sc.status} y={S([sc.y])} lam/sigma={None if lam is None else lam / P.sigma} p4={c}")
    inst = instance([[-1]], [[1]], [5], capacity=[20])
    for w, u in ((1.0, [[4.], [2.]]), (0.1, [[4.05], [3.]])):
        cfg = ExecutorConfig(horizon=2, block_len=1, mode="bands", band_width=w)
        P, sc, _ = classify_at(inst, cfg, np.array(u))
        c = p4_coords(inst, cfg, P, sc)
        check(f"P4 future (w = {w}): J = [0, -1/2], today's band inactive and silent, tomorrow's drives it",
              sc.status in ("smooth", "inert_cert") and S(sc.Jobs) == [["0", "-1/2"]]
              and c == [(0, 0, "inactive", False), (1, 0, "boundary", True)], f"{sc.status} {S(sc.Jobs)} {c}")
    cfg = ExecutorConfig(horizon=2, block_len=1, mode="bands", rho=.01, slack_quad=.015)
    P = network_pqp(inst, cfg, inst.s0, np.zeros((2, 1)), np.array([[4.], [2.]]))
    check("bands scaling with rho = .01, eps = .015: sigma 100, Q diagonals 2 and 3",
          P.sigma == 100 and sorted(set(np.diag(P.Q).tolist())) == [2, 3], f"sigma={P.sigma} diag={np.diag(P.Q)}")


def pilot_point_rank6():
    inst, cfg, sched, rcfg, ep = make_episode(0, "event_response", "H2b1", "bands", 12, 4)
    t = 22
    x = forecast(inst, t, 2, rcfg.events)
    u = sched.plan_at(t, cfg)
    res = execute(inst, ep.states[t], x, u, cfg)
    P, sc = analyse_step(inst, cfg, ep.states[t], x, u, res)
    r = rank_q(sc.Jobs, P.d) if sc.Jobs is not None else None
    check("pilot point 12/4 H2 bands seed 0 event_response t = 22: rational action rank 6 with 4 regions",
          sc.status in ("smooth", "inert_cert", "inert_enum") and r == 6, f"{sc.status} rank={r}")


# ---------------------------------------------------------------- cross-checks

def cross_modular_tracking():
    inst, cfg, sched, rcfg, ep = D.make_episode(0, "constant", "H2b1")
    exJ = D.ExactJ(inst, cfg)
    n_ok = n_eq = 0
    for t in range(12):
        x = forecast(inst, t, cfg.horizon, rcfg.events)
        u = sched.plan_at(t, cfg)
        rep = identify(inst, ep.states[t], x, u, cfg)
        if rep.status != "ok":
            continue
        _, sc = analyse_step(inst, cfg, ep.states[t], x, u, rep.result)
        n_ok += 1
        n_eq += sc.status == "smooth" and all(np.array_equal(mod_p(sc.Jobs, rep.d_u, p), exJ(rep.result)[p] % p)
                                              for p in D.PRIMES)
    check("rational J (reduced PQP) = ExactJ mod every prime, 6/6 tracking H2b1", n_ok > 0 and n_eq == n_ok,
          f"{n_eq}/{n_ok} steps")


def cross_float_bands():
    inst, cfg, sched, rcfg, ep = make_episode(0, "event_response", "H2b1", "bands", 12, 4)
    n_ok = n_eq = 0
    worst = 0.0
    for t in range(0, int(ep.actions.shape[0]), 2):
        x = forecast(inst, t, 2, rcfg.events)
        u = sched.plan_at(t, cfg)
        rep = identify(inst, ep.states[t], x, u, cfg)
        if rep.status != "ok":
            continue
        _, sc = analyse_step(inst, cfg, ep.states[t], x, u, rep.result)
        n_ok += 1
        Jf = np.array([[float(v) for v in r] for r in sc.Jobs])
        err = float(np.max(np.abs(Jf - rep.J_m)) / (1 + np.max(np.abs(rep.J_m))))
        worst = max(worst, err)
        n_eq += sc.status == "smooth" and err < 1e-8
    check("float J = J_m from identify at every step with status ok, 12/4 bands H2b1", n_ok > 0 and n_eq == n_ok,
          f"{n_eq}/{n_ok} steps, worst {worst:.1e}")


def nested_partitions():
    seed = D.int_seed(D.stream(0, 0))
    a, b, c = (generate_instance(12, R, seed=seed) for R in (12, 6, 4))
    same = all(np.array_equal(getattr(a, k), getattr(x, k)) for x in (b, c)
               for k in ("edges", "outlet_nodes", "B", "capacity", "storage", "inflow_mean", "inflow_std", "s0"))
    check("12-node instances share the network across region counts; 12/6 and 12/4 merge the 12/12 regions",
          same and np.array_equal(b.region, a.region % 6) and np.array_equal(c.region, a.region % 4))


def licq_data_point():
    """Check that failed LICQ with |W| = 0 is unresolved on (12,6), seed 1, step, t = 8, H3 tracking."""
    n, R, seed, fam, t = 12, 6, 1, "step", 8
    inst = generate_instance(n, R, seed=D.int_seed(D.stream(seed, 0)))
    cfg = ExecutorConfig(3, 1, "tracking")
    re = np.random.default_rng(D.stream(seed, 1))
    events = (EventSpec(int(re.integers(6, 21)), 4, tuple(int(v) for v in sorted(re.choice(n, 2, replace=False))), 2.),)
    sched = sample_schedule(inst, fam, 40, np.random.default_rng(D.stream(seed, 2, D.FAMILIES.index(fam))), events=events)
    ep = rollout(inst, sched.as_plan_fn(cfg), RolloutConfig(n_steps=30, executor=cfg, noise=True, events=events),
                 seed=D.int_seed(D.stream(seed, 3)))
    x = forecast(inst, t, 3, events)
    u = sched.plan_at(t, cfg)
    res = execute(inst, ep.states[t], x, u, cfg)
    _, sc = analyse_step(inst, cfg, ep.states[t], x, u, res)
    check("LICQ data point (12/6 seed 1 step t = 8): not counted inert vacuously",
          sc.status == "unresolved" and sc.reasons[0].startswith("licq"), f"{sc.status} {sc.reasons} W={len(sc.weak)}")


# ---------------------------------------------------------------- regime sweep

def sweep_regime():
    """Check sweep parameter effects, including that per-region band widths enter only the offsets."""
    import dataclasses
    from episodes import make_instance, regime_of
    # Defaults reproduce the instance from the generator exactly.
    a, b = make_instance(12, 4, 3), generate_instance(12, 4, seed=D.int_seed(D.stream(3, 0)))
    check("sweep: default regime reproduces the generator's instance", all(np.array_equal(getattr(a, k), getattr(b, k))
          for k in ("B", "capacity", "storage", "s0", "Phi")), "")
    # Spread: alpha = 0 is one fill fraction; every alpha keeps the network total; partitions share s0.
    sp0 = [make_instance(12, R, 3, dict(spread=0.0)) for R in (12, 6, 4)]
    f = np.asarray(sp0[2].s0) / np.asarray(sp0[2].storage)
    sh = make_instance(12, 4, 3, dict(spread=0.5))
    check("sweep: spread 0 -> one fill fraction; totals kept at 0 and 0.5; same s0 across 12/12, 12/6, 12/4",
          np.ptp(f) < 1e-12 and abs(sp0[2].s0.sum() - b.s0.sum()) < 1e-9 and abs(sh.s0.sum() - b.s0.sum()) < 1e-9
          and all(np.array_equal(x.s0, sp0[0].s0) for x in sp0), f"ptp {np.ptp(f):.1e}")
    # band_rel: w_r = band_rel x (Phi s0)_r; rho passes through.
    inst, cfg, *_ = make_episode(3, "constant", "H2b1", "bands", 12, 4, regime=dict(band_rel=0.02, rho=0.1))
    ref = np.asarray(inst.Phi) @ np.asarray(inst.s0)
    check("sweep: band width per region = 0.02 x Phi s0, rho = 0.1",
          np.allclose(cfg.band_width, 0.02 * ref, rtol=0, atol=1e-15) and cfg.rho == 0.1, f"{cfg.band_width}")
    # Scalar vs per-region width 0.1: same executor action; same exact Q, C, Dc, Dd; offsets within 1e-15.
    inst, cfg, sched, rcfg, ep = make_episode(0, "event_response", "H2b1", "bands", 12, 4)
    cfg_v = dataclasses.replace(cfg, band_width=(0.1,) * 4)
    t = 22
    x, u = forecast(inst, t, 2, rcfg.events), sched.plan_at(t, cfg)
    r1, r2 = execute(inst, ep.states[t], x, u, cfg), execute(inst, ep.states[t], x, u, cfg_v)
    P1, P2 = network_pqp(inst, cfg, ep.states[t], x, u), network_pqp(inst, cfg_v, ep.states[t], x, u)
    same = all(np.array_equal(getattr(P1, k), getattr(P2, k)) for k in ("Q", "C", "Dc", "Dd"))
    dd = max(abs(float(a_ - b_)) for a_, b_ in zip(P1.d0, P2.d0))
    check("sweep: scalar 0.1 == (0.1,)*R: executor action, exact Q/C/Dc/Dd, offsets", np.array_equal(r1.a, r2.a)
          and same and dd < 1e-15, f"same={same} max|d0 diff|={dd:.1e}")
    try:
        execute(inst, ep.states[t], x, u, dataclasses.replace(cfg, band_width=(0.1,) * 3))
        bad = False
    except ValueError:
        bad = True
    try:
        execute(inst, ep.states[t], x, u, dataclasses.replace(cfg, mode="tracking", band_width=(0.1,) * 3))
        bad_t = False
    except ValueError:
        bad_t = True
    wv = np.full(4, 0.1)
    execute(inst, ep.states[t], x, u, dataclasses.replace(cfg, band_width=wv))
    check("sweep: a band-width vector of the wrong length is refused in both modes; the caller's array stays writable",
          bad and bad_t and wv.flags.writeable, f"bands {bad}, tracking {bad_t}, writable {wv.flags.writeable}")
    # 24 nodes at edge probability 0.15 x 11 / 23 keeps the mean degree of the 12-node networks (8 seeds).
    deg = lambda n, p: np.mean([2 * generate_instance(n, 1, seed=D.int_seed(D.stream(s, 0)),  # noqa: E731
                                                      **({} if p is None else dict(extra_edge_prob=p))).n_edges / n
                                for s in range(8)])
    d12, d24 = deg(12, None), deg(24, round(0.15 * 11 / 23, 4))
    check("sweep: 24-node mean degree within 15% of 12-node", abs(d24 / d12 - 1) < 0.15, f"{d12:.2f} vs {d24:.2f}")
    regime_of(dict(spread=0.0))


def sweep_kappa():
    """Node buffer (kappa > 0): the exact reduced PQP's optimum is the executor's action, and the scaling is integral."""
    worst, n_ok, n_tot, bad = 0.0, 0, 0, []
    for kap in (0.0003, 1.0):
        for mode in ("tracking", "bands"):
            inst, cfg, sched, rcfg, ep = make_episode(0, "event_response", "H2b1", mode, 12, 4,
                                                      regime=dict(kappa=kap, band_rel=0.02))
            assert cfg.node_buffer == kap and 0 < cfg.buffer_frac < 1
            m = inst.n_actions
            for t in range(0, int(ep.actions.shape[0]), 5):
                x, u = forecast(inst, t, 2, rcfg.events), sched.plan_at(t, cfg)
                res = execute(inst, ep.states[t], x, u, cfg)
                P, sc = analyse_step(inst, cfg, ep.states[t], x, u, res)
                n_tot += 1
                if sc.y is None or sc.status == "switching":
                    bad.append((kap, mode, t, sc.status))
                    continue
                err = max(abs(float(sc.y[j]) - res.a[0][j]) for j in range(m))
                worst = max(worst, err)
                n_ok += err < 1e-7
    check("sweep: kappa in {3e-4, 1}: exact optimum = executor first action (12/4 H2, both modes)",
          n_ok == n_tot and not bad, f"{n_ok}/{n_tot}, worst {worst:.1e}, other {bad}")
    inst, cfg, sched, rcfg, ep = make_episode(0, "constant", "H2b1", "tracking", 12, 4, regime=dict(kappa=0.0003))
    P = network_pqp(inst, cfg, ep.states[0], forecast(inst, 0, 2, rcfg.events), sched.plan_at(0, cfg))
    check("sweep: kappa = 3e-4 tracking: sigma 5000 (lcm of 2 rho and 2 kappa denominators)", P.sigma == 5000,
          f"sigma={P.sigma}")


def precision_spectrum_cases():
    """Hand-solvable cases for the noise-aware measure using the factor form and exact identified basis."""
    from exact import certified_kernel
    from episodes import precision_spectrum

    def ps(M, E0):
        M, E0 = np.asarray(M, float), np.asarray(E0, float)
        K = certified_kernel([[Fr(float(v)) for v in row] for row in M], M.shape[1])[0]
        d_ex = E0.shape[0] - rank_q([[sum((Fr(int(E0[i, c])) * k[c] for c in range(M.shape[1])), Fr(0))
                                      for i in range(E0.shape[0])] for k in K], E0.shape[0]) if K else E0.shape[0]
        return precision_spectrum(M, E0, K, d_ex)[0]
    a = ps(np.diag([1.0, 1e-3]), np.eye(2))  # direct gains
    b = ps([[1.0, 1.0], [0.0, 1.0]], [[1.0, 0.0]])  # nuisance v: (F^-1)_uu = 2
    c = ps([[1.0, 1.0]], [[1.0, 0.0]])  # u confounded with v: nothing identified
    d = ps([[1.0, 0, 0], [0, 1.0, 1.0]], [[1.0, 0, 0], [0, 1.0, 0]])  # only u1
    e = ps([[1.0, 0, 0, 0], [0, 1e-30, -1.0, -1.0]], np.eye(3, 4))  # Confounded subspace: u1 only, strength 1
    f = ps([[1.0, 1.0, 0.0]], np.eye(3))  # non-axis: (1, 1, 0)/sqrt 2, strength sqrt 2
    g = ps([[1.0, 1.0, 0.0]] * 4, np.eye(3))  # repeated four times: strength 2 sqrt 2
    rng = np.random.default_rng(3)
    U, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    V, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    sv = np.array([0.83, 0.4, 0.1, 1e-3, 1e-6, 5e-9])
    h = ps(U @ np.diag(sv) @ V.T, np.eye(6))  # E0 = I, full rank: strengths = singular values of M
    check("precision spectrum: gains, nuisance, confounded, partial, confounded subspace case, non-axis, repeats, "
          "ill-conditioned (strengths = singular values to 1e-6 relative)",
          np.allclose(a, [1, 1e-3]) and np.allclose(b, [2 ** -0.5]) and c == [] and np.allclose(d, [1.0])
          and np.allclose(e, [1.0]) and np.allclose(f, [2 ** 0.5]) and np.allclose(g, [2 * 2 ** 0.5])
          and h is not None and np.allclose(h, sv, rtol=1e-6, atol=0),
          f"{a} {b} {c} {d} {e} {f} {g} {h}")


def sweep_reproduces_logged_h2():
    """--slow. The default regime (recovery off) reproduces a logged sweep episode step by step and window by window."""
    import json
    import os
    from episodes import run_episode
    path = results("sweep-h2/12-4/episodes.jsonl")
    if not os.path.exists(path):
        check("sweep: reproduces the logged episode (skipped, no file)", True, "")
        return
    ref = next(r for r in map(json.loads, open(path)) if (r["episode"]["seed"], r["episode"]["family"],
               r["episode"]["mode"], r["episode"]["config"]) == (0, "constant", "tracking", "H2b1"))
    new = run_episode((0, "constant", "tracking", "H2b1", 12, 4, False, dict(recovery=False)))
    st = [s["status"] for s in ref["steps"]] == [s["status"] for s in new["steps"]]
    key = lambda r: [(w["t"], w["Hp"], w.get("d_exact"), w["exact_kind"]) for w in r["windows"]]  # noqa: E731
    check("sweep: default regime reproduces the logged 12/4 tracking H2 seed 0 constant episode (statuses, window counts)",
          st and key(ref) == key(new), f"steps {st}, windows {key(ref) == key(new)}")


# Expected exact status counts for the probe. Assert each status count, including near switches and unresolved steps.
# At 12/3, twelve steps with dependent active rows are certified without LICQ on S+W.
LEDGER = {(12, 6): {"inert_cert": 142, "unresolved/licq_strong": 1, "inert_cert+near": 1},
          (12, 4): {"inert_cert": 170, "inert_cert+near": 1},  # Two dependent strong sets certified via basic multipliers
          (12, 3): {"inert_cert": 170, "inert_cert+near": 2}}


def probe_regression():
    """Check exact status counts for H3 tracking, four seeds and every second step with probe schedules.

    The rational all-subsets calculation gives 142 certified and 2 LICQ failures at 12/6, 168 certified,
    2 LICQ failures and 1 non-inert point at 12/4, and 158 certified, 13 LICQ failures and 1 non-inert point
    at 12/3. The near-positive multipliers (4.0e-7 at 12/4 and 6.6e-7 at 12/3) must be classified as near
    switches with smooth or inert action maps, never switching."""
    import collections
    for n, R in ((12, 6), (12, 4), (12, 3)):
        tab = collections.Counter()
        for seed in range(4):
            inst = generate_instance(n, R, seed=D.int_seed(D.stream(seed, 0)))
            cfg = ExecutorConfig(3, 1, "tracking")
            re = np.random.default_rng(D.stream(seed, 1))
            events = (EventSpec(int(re.integers(6, 21)), 4, tuple(int(v) for v in sorted(re.choice(n, 2, replace=False))), 2.),)
            for fam in FAMILIES:
                sched = sample_schedule(inst, fam, 40, np.random.default_rng(D.stream(seed, 2, FAMILIES.index(fam))), events=events)
                ep = rollout(inst, sched.as_plan_fn(cfg), RolloutConfig(n_steps=30, executor=cfg, noise=True, events=events),
                             seed=D.int_seed(D.stream(seed, 3)))
                if ep.terminated_at is not None:
                    continue
                for t in range(0, 30, 2):
                    x = forecast(inst, t, 3, events)
                    u = sched.plan_at(t, cfg)
                    rep = identify(inst, ep.states[t], x, u, cfg)
                    if rep.status == "ok":
                        continue
                    _, sc = analyse_step(inst, cfg, ep.states[t], x, u, rep.result)
                    tab[sc.status + ("+near" if sc.near else "") + ("/" + sc.reasons[0] if sc.reasons else "")] += 1
        want = LEDGER[(n, R)]
        check(f"probe regression {n}/{R}: status ledger", dict(tab) == want, f"got {dict(tab)} want {want}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow", action="store_true")
    a = ap.parse_args()
    for f in (joint_switching, kink, near_positive, licq, new_certificates, kernel_intersection, overlapping_selections,
              audit_counterexamples, fixture_p1,
              fixture_p3, fixture_p4, pilot_point_rank6, cross_modular_tracking, cross_float_bands, nested_partitions, licq_data_point,
              sweep_regime, sweep_kappa, precision_spectrum_cases):
        try:
            f()
        except Exception as e:  # a crash is a failure, reported with its name
            import traceback
            traceback.print_exc()
            check(f.__name__ + " (crashed)", False, repr(e))
    if a.slow:
        probe_regression()
        sweep_reproduces_logged_h2()
    nf = sum(not ok for _, ok in RESULTS)
    print(f"\n{len(RESULTS) - nf}/{len(RESULTS)} fixtures pass")
    sys.exit(1 if nf else 0)
