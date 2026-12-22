"""Reproduce the two-node worked case and verify its predicted responses and identification counts.

One region, two nodes (transfer, outlet), H = 2, rho 0.01, kappa 0, capacity 5, storage 20, inflow (1, 0), noise off.

Usage: python experiments/worked_case.py [--report PATH]
Requires python-flint for profiled information. Prints the report and writes it to results/worked-case/report.md by default.

Each check computes its values from the rollout, executor, exact classification or exact KKT solve. The DESIGN
constants give analytical pass criteria where used. final_comparisons() reads the frozen predictions in
data/worked-case/pieces.json and data/worked-case/corrected_expectations.json after all checks, and reports any
discrepancies.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from fractions import Fraction as Fr

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from core import selections  # noqa: E402
from exact import (classify, exact_point, fr, kkt, lift, network_pqp, null_rational, rank_q, row_key,  # noqa: E402
                       sources, window_identification, PQP, certified_kernel)
from fixtures_core import instance  # noqa: E402
from episodes import analyse_step, fd_forward  # noqa: E402
from prop_constraint import T_times, row_analysis  # noqa: E402
from sweep_exact_strength import profiled_information  # noqa: E402
from rhplan.executor import ExecutorConfig, execute  # noqa: E402
from rhplan.rollout import RolloutConfig, rollout  # noqa: E402
from paths import results  # noqa: E402

BENCH = results("worked-case")
PRED = os.path.join(os.path.dirname(_HERE), "data", "worked-case")

# ---------------------------------------------------------------- the case
B_INC = [[-1, 0], [1, -1]]  # edge 0: node 0 -> node 1 (transfer); edge 1: node 1 -> outside (drain)
PHI = [[1, 1]]
CAP = [5, 5]
S0 = [1.5, 11.5]
X = np.array([1.0, 0.0])
CFG = ExecutorConfig(horizon=2, block_len=1, mode="tracking")  # rho 0.01, kappa 0 (defaults)
XF = np.tile(X, (2, 1))
LEVEL = 13.0
SPIKE = 15.0
TWIN_T11 = 13.75
T_DAYS = 11  # days 0..10; day 10 is the first binding day
SIGMA_NOISE = 0.05  # 1% of the median capacity (5)
THRESH = 0.13  # noise-aware threshold: 1% of the regional reference (13)

INST0 = instance(B_INC, PHI, S0, capacity=CAP)
INST = dataclasses.replace(INST0, inflow_mean=X.copy(), inflow_std=np.zeros(2))

# Analytical values used as pass criteria for the piece maps and predictions.
DESIGN_J = {
    "F": [[Fr(0), Fr(0)], [Fr(-10100, 10301), Fr(-100, 10301)]],
    "B": [[Fr(-25, 5176), Fr(-1275, 2588)], [Fr(-5075, 5176), Fr(-25, 2588)]],
    "Z": [[Fr(0), Fr(0)], [Fr(0), Fr(0)]],
    "Y": [[Fr(0), Fr(0)], [Fr(-100, 201), Fr(-100, 201)]],
}
DESIGN_P = [Fr(-50), Fr(50, 10301)]  # p in the closed form's units (the computed p is this / 50)
DESIGN_Q = [Fr(-100, 10301), Fr(-10200, 10301)]
DESIGN_TAU_STAR = 0.659934628
SEQ = {
    ("W1", "run"): "FFFFFFFFFFB", ("W1", "twin"): "F" * 11,
    ("W2", "run"): "FFYZFFFFFFB", ("W2", "twin"): "FFYZFFFFFFF",
}

OUT = []  # report lines
RESULTS = []  # (id, ok, detail)
FINDINGS = []


def say(s=""):
    OUT.append(s)


def check(cid, ok, detail=""):
    RESULTS.append((cid, bool(ok), detail))
    say(f"- **{cid}: {'PASS' if ok else 'FAIL'}**. {detail}")
    return ok


def finding(text):
    FINDINGS.append(text)
    say(f"- FINDING: {text}")


def fmt(v):
    return str(v) if isinstance(v, Fr) else f"{v:.6g}"


def fmtJ(J):
    return "[" + ", ".join("[" + ", ".join(str(v) for v in r) + "]" for r in J) + "]"


def rk(P, i):
    key, k, j = row_key(P, i)
    return f"{key}[{k},{j}]"


def label(P, sc):
    """Return the matching piece letter from the status and active rows, or "?" when no piece matches."""
    strong = sorted(rk(P, i) for i in sc.strong)
    weak = sorted(rk(P, i) for i in sc.weak)
    tw = ["a_lo[0,0]", "a_lo[1,0]"]
    if strong == [] and sc.status == "inert_cert" and weak == tw:
        return "F"
    if strong == ["s_lo[1,1]"] and sc.status == "smooth" and weak == [] and sc.lam[sc.strong[0]] > 0:
        return "B"
    if strong == ["a_lo[0,1]"] and sc.status == "inert_cert" and weak == tw:
        return "Z"
    if strong == ["a_lo[1,1]"] and sc.status == "inert_cert" and weak == tw:
        return "Y"
    return "?"


def plan_array(theta, t):
    return np.array([[theta[t]], [theta[t + 1]]], float)


def theta_for(case, t11=None):
    th = [LEVEL] * 40
    if case == "W2":
        th[3] = SPIKE
    if t11 is not None:
        th[11] = t11
    return th


def run(theta, s0=None, T=T_DAYS):
    """Roll out with rollout() (noise off) and analyse every day at its logged state."""
    ep = rollout(INST, lambda t, s: plan_array(theta, t), RolloutConfig(n_steps=T, executor=CFG, noise=False),
                 seed=0, s0=None if s0 is None else np.asarray(s0, float))
    assert ep.terminated_at is None and ep.actions.shape[0] == T
    days = []
    for t in range(T):
        s, u = ep.states[t].copy(), plan_array(theta, t)
        res = execute(INST, s, XF, u, CFG)
        P, sc = analyse_step(INST, CFG, s, XF, u, res)
        days.append(dict(t=t, s=s, u=u, res=res, P=P, sc=sc, lab=label(P, sc), a0=res.a[0].copy()))
        assert np.array_equal(res.a[0], ep.actions[t]), "rollout action differs from a direct execute call"
    return dict(ep=ep, days=days, theta=theta, seq="".join(d["lab"] for d in days))


# ---------------------------------------------------------------- exact helpers
def shifted(P, dth=None, ds=None):
    """PQP with the plan moved by dth (Fractions, length d) and/or the state by ds (Fractions, length n).
    Recentres a QP built from binary floats onto rational data (network_pqp reads every input as a binary float)."""
    c0, d0 = list(P.c0), list(P.d0)
    if dth is not None:
        for v in range(P.n):
            c0[v] += sum((int(P.Dc[v, j]) * dth[j] for j in range(P.d) if P.Dc[v, j]), Fr(0))
        for i in range(P.mc):
            d0[i] += sum((int(P.Dd[i, j]) * dth[j] for j in range(P.d) if P.Dd[i, j]), Fr(0))
    if ds is not None:
        H, n = 2, len(ds)
        dcs = [ds[i] for _ in range(H) for i in range(n)]
        Bm = np.array(B_INC, np.int64)
        S = np.kron(np.tril(np.ones((H, H), dtype=np.int64)), Bm)
        Pt = np.kron(np.eye(H, dtype=np.int64), np.array(PHI, np.int64))
        PS = Pt @ S
        twoS = int(2 * P.sigma)
        Ptd = [sum((int(Pt[r, c]) * dcs[c] for c in range(Pt.shape[1]) if Pt[r, c]), Fr(0)) for r in range(Pt.shape[0])]
        for v in range(P.n):
            c0[v] += twoS * sum((int(PS[r, v]) * Ptd[r] for r in range(PS.shape[0]) if PS[r, v]), Fr(0))
        lo, hi = P.offsets["s_lo"][0], P.offsets["s_hi"][0]
        for k, i in enumerate(range(lo.start, lo.stop)):
            d0[i] += dcs[k]
        for k, i in enumerate(range(hi.start, hi.stop)):
            d0[i] -= dcs[k]
    return PQP(Q=P.Q, c0=c0, Dc=P.Dc, C=P.C, d0=d0, Dd=P.Dd, obs=P.obs, sigma=P.sigma, offsets=P.offsets)


def pqp_at(s_rat, u_rat):
    """Reduced executor QP at a rational state and a rational plan (u_rat: [theta_today, theta_tomorrow])."""
    sf = np.array([float(v) for v in s_rat])
    uf = np.array([[float(u_rat[0])], [float(u_rat[1])]])
    P = network_pqp(INST, CFG, sf, XF, uf)
    ds = [Fr(s_rat[i]) - fr(sf[i]) for i in range(2)]
    dth = [Fr(u_rat[0]) - fr(uf[0, 0]), Fr(u_rat[1]) - fr(uf[1, 0])]
    return shifted(P, dth=dth, ds=ds)


def prim(v):
    """Primitive integer vector proportional to v (Fractions), first nonzero entry positive."""
    from math import gcd, lcm
    v = [Fr(x) for x in v]
    if not any(v):
        return tuple(0 for _ in v)
    den = lcm(*(x.denominator for x in v))
    iv = [int(x * den) for x in v]
    g = 0
    for x in iv:
        g = gcd(g, abs(x))
    iv = [x // g for x in iv]
    first = next(x for x in iv if x)
    return tuple(x if first > 0 else -x for x in iv)


def spans_str(Icur):
    if not Icur:
        return "none"
    if len(Icur) == 2:
        return "all"
    return str(prim(Icur[0]))


# ---------------------------------------------------------------- windows
def window_stats(jobs_by_day, t0, Hp, sigma=SIGMA_NOISE):
    Es, cols, cur = selections(CFG, t0, Hp, 1)
    d_u = CFG.n_blocks
    src0 = [int(np.flatnonzero(Es[0][k])[0]) for k in range(d_u)]
    models = [[(jobs_by_day[t0 + j], [])] for j in range(Hp)]
    wi = window_identification(models, Es)
    Mq = [row for j in range(Hp) for row in lift(jobs_by_day[t0 + j], sources(Es[j]))]
    dim = len(Mq[0])
    pi = profiled_information(Mq, src0)
    ev = [float(v) for v in pi["eigvals"]]
    strengths = [float(np.sqrt(v)) for v in ev]
    F = pi["F"]
    u0 = np.array([1.0, -101.0]) / np.hypot(1.0, 101.0)
    q0 = float(u0 @ F @ u0)
    estimable = rank_q([list(v) for v in wi["I_cur"]] + [[Fr(1), Fr(-101)]], d_u) == rank_q([list(v) for v in wi["I_cur"]], d_u) if wi["I_cur"] else False
    if not estimable:
        q0 = 0.0
    return dict(t0=t0, Hp=Hp, Es=Es, src0=src0, Mq=Mq, dim=dim, rankM=rank_q(Mq, dim), d_cur=wi["d_cur"],
                d_lb=wi["d_lb"], estimable=estimable, Icur=wi["I_cur"], span=spans_str(wi["I_cur"]), rank_F=pi["rank"], strengths=strengths,
                se_weak=(sigma / min(strengths) if strengths else float("inf")),
                se_blind=(sigma / np.sqrt(q0) if q0 > 0 else float("inf")), F=F)


def indep_profiled(Mq, src0):
    """Independent exact profiled information (Fractions only, rational pivoting, no FLINT, computed independently of the main profiler):
    F = A'A - A'N (N'N)^-1 N'A over the independent nuisance columns N; returns F as Fractions (d_u x d_u)."""
    from exact import solve_exact
    dim = len(Mq[0])
    nuis = [c for c in range(dim) if c not in set(src0)]
    A = [[Fr(r[c]) for c in src0] for r in Mq]
    Ncols = [[Fr(r[c]) for r in Mq] for c in nuis]
    N, basis = [], []  # independent nuisance columns chosen by exact rational elimination (no primes)
    for col in Ncols:
        v = list(col)
        for b, piv in basis:
            if v[piv]:
                f = v[piv] / b[piv]
                v = [x - f * y for x, y in zip(v, b)]
        piv = next((i for i, x in enumerate(v) if x), None)
        if piv is not None:
            basis.append((v, piv))
            N.append(col)
    dot = lambda a, b: sum((x * y for x, y in zip(a, b) if x and y), Fr(0))  # noqa: E731
    k = len(src0)
    Acols = [[A[r][c] for r in range(len(A))] for c in range(k)]
    AA = [[dot(Acols[a], Acols[b]) for b in range(k)] for a in range(k)]
    if not N:
        return AA
    NN = [[dot(N[a], N[b]) for b in range(len(N))] for a in range(len(N))]
    NA = [[dot(N[a], Acols[b]) for b in range(k)] for a in range(len(N))]
    from math import lcm
    L = lcm(*(v.denominator for row in NN for v in row))
    X = solve_exact([[int(v * L) for v in row] for row in NN], [[v * L for v in row] for row in NA])
    return [[AA[a][b] - sum((NA[m][a] * X[m][b] for m in range(len(N))), Fr(0)) for b in range(k)] for a in range(k)]


def jobs_map(run_, final_jobs=None):
    out = {d["t"]: d["sc"].Jobs for d in run_["days"]}
    if final_jobs is not None:
        out[10] = final_jobs
    return out


# ---------------------------------------------------------------- worked-case checks
def main(report_path):
    say("# Worked-case verification report")
    say()
    say("Script: `experiments/worked_case.py`. Everything below is computed by the released code "
        "(rollout, executor, exact KKT classification, exact window identification). The two frozen prediction files are "
        "compared only in the last section.")
    say()

    # ============================================================ C1 / C3: runs, classification, twins
    say("## C1, C3: rollouts, classification, twins")
    runs = {}
    for case in ("W1", "W2"):
        runs[(case, "run")] = run(theta_for(case))
        runs[(case, "twin")] = run(theta_for(case, TWIN_T11))
    say()
    say("| case | run | day sequence (F free, B binding, Z break, Y before break) | day 10 state | day 10 first action |")
    say("|---|---|---|---|---|")
    for (case, kind), r in runs.items():
        d = r["days"][10]
        say(f"| {case} | {kind} | {r['seq']} | {np.round(d['s'], 6).tolist()} | {np.round(d['a0'], 6).tolist()} |")
    say()
    ok1 = True
    for key, r in runs.items():
        good = r["seq"] == SEQ[key]
        ok1 &= good
        if not good:
            finding(f"C1 sequence {key}: got {r['seq']}, expected {SEQ[key]}")
    maxdiff = 0.0
    for key, r in runs.items():
        for d in r["days"]:
            sc = d["sc"]
            y = np.array([float(v) for v in sc.y])
            e = float(np.max(np.abs(y - d["res"].a.ravel())))
            maxdiff = e if not np.isfinite(e) else max(maxdiff, e)
    ok1 &= bool(np.isfinite(maxdiff)) and maxdiff < 1e-7
    # strong-set facts on the labelled pieces
    facts = []
    for key, r in runs.items():
        for d in r["days"]:
            facts.append((d["lab"], sorted(rk(d["P"], i) for i in d["sc"].strong), sorted(rk(d["P"], i) for i in d["sc"].weak),
                          d["sc"].status))
    uniq = sorted({(a, tuple(b), tuple(c), s) for a, b, c, s in facts})
    check("C1", ok1, f"sequences match expectations: {all(r['seq'] == SEQ[k] for k, r in runs.items())}. Max |executor action schedule - exact primal solution| = {maxdiff:.2e}. "
          "Piece facts (letter, strong, weak, status): " + "; ".join(f"{a}: strong {list(b)}, weak {list(c)}, {s}" for a, b, c, s in uniq))
    mult = [d["sc"].lam[d["sc"].strong[0]] for d in runs[("W1", "run")]["days"] if d["lab"] == "B"]
    say(f"  - binding-day floor multiplier (solver-scaled units, exact): {[str(m) for m in mult]}")

    # C1x exact rollout
    def exact_roll(theta, T=T_DAYS):
        s = [Fr(S0[0]), Fr(S0[1])]
        labs, states = [], []
        for t in range(T):
            P = pqp_at(s, [Fr(theta[t]), Fr(theta[t + 1])])
            sc = exact_point(P)
            labs.append(label(P, sc))
            states.append(list(s))
            a0 = sc.y[:2]
            s = [s[0] - a0[0] + Fr(1), s[1] + a0[0] - a0[1]]
        states.append(list(s))
        return "".join(labs), states

    ok1x, detail = True, []
    for key, r in runs.items():
        case, kind = key
        th = r["theta"]
        labs, st = exact_roll(th)
        gaps_ = [abs(float(st[t][i]) - r["ep"].states[t][i]) for t in range(T_DAYS + 1) for i in range(2)]
        dmax = max(gaps_) if all(np.isfinite(gaps_)) else float("inf")
        good = labs == r["seq"] and dmax < 1e-9
        ok1x &= good
        detail.append(f"{case} {kind}: {labs}, max state gap {dmax:.1e}")
        if not good:
            finding(f"C1x {key}: exact rollout {labs} vs float {r['seq']}, state gap {dmax:.2e}")
    check("C1x", ok1x, "exact rational rollout (each exact first action propagated as a rational): " + "; ".join(detail))

    # C3 twin vs run
    ok3, det3 = True, []
    for case in ("W1", "W2"):
        a, b = runs[(case, "run")], runs[(case, "twin")]
        same = all(a["days"][t]["s"].tobytes() == b["days"][t]["s"].tobytes() and a["days"][t]["a0"].tobytes() == b["days"][t]["a0"].tobytes()
                   and a["days"][t]["res"].a.tobytes() == b["days"][t]["res"].a.tobytes() for t in range(10))
        cls = all((sorted(a["days"][t]["sc"].strong), sorted(a["days"][t]["sc"].weak), a["days"][t]["sc"].status)
                  == (sorted(b["days"][t]["sc"].strong), sorted(b["days"][t]["sc"].weak), b["days"][t]["sc"].status)
                  for t in range(10))
        d10 = b["days"][10]["lab"]
        good = same and cls and d10 == "F"
        ok3 &= good
        det3.append(f"{case}: days 0-9 bitwise equal (state, first action, full schedule) {same}, same exact classification {cls}, twin day 10 {d10}")
    check("C3", ok3, "; ".join(det3))

    # ============================================================ C2: piece maps (computed first-action rows)
    say()
    say("## C2: exact first-action map of each piece")
    maps = {}
    w1r, w1t, w2r = runs[("W1", "run")], runs[("W1", "twin")], runs[("W2", "run")]
    maps["F"] = w1t["days"][10]["sc"].Jobs
    maps["B"] = w1r["days"][10]["sc"].Jobs
    maps["Z"] = w2r["days"][3]["sc"].Jobs
    maps["Y"] = w2r["days"][2]["sc"].Jobs
    say()
    say("| piece | source step | O J (rows: transfer, drain; columns: today's target, tomorrow's) | matches analytical map |")
    say("|---|---|---|---|")
    src = {"F": "W1 twin, day 10", "B": "W1 run, day 10", "Z": "W2 run, day 3", "Y": "W2 run, day 2"}
    ok2 = True
    for k in "FBZY":
        eq = maps[k] == DESIGN_J[k]
        ok2 &= eq
        say(f"| {k} | {src[k]} | {fmtJ(maps[k])} | {eq} |")
    say()
    say("Also every other day of the same letter gives the same map: "
        + str(all(d["sc"].Jobs == maps[d["lab"]] for r in runs.values() for d in r["days"] if d["lab"] in maps)))
    c2_internal = ok2
    check("C2 against the analytical maps (comparison with pieces.json in the last section)", c2_internal,
          "F, B, Z, Y maps equal the analytical rational values")

    # ============================================================ C4 adjacency
    say()
    say("## C4: adjacency of B and F (day 10, theta_11 = 13 + 0.75 tau)")
    d10 = w1r["days"][10]
    Pb, scb = d10["P"], d10["sc"]
    floor_i = scb.strong[0]
    kb = kkt(Pb, [floor_i])
    lam0, dlam = kb.lam[floor_i], kb.dlam[floor_i]
    delta_star = -lam0 / dlam[1]
    tau_star = delta_star / Fr(3, 4)
    say(f"- floor multiplier on B: {lam0} + ({dlam[1]}) x delta (delta = change of theta_11); delta* = {delta_star}, "
        f"tau* = {tau_star} = {float(tau_star):.9f}")
    check_tau = abs(float(tau_star) - DESIGN_TAU_STAR) < 5e-10
    Pstar = shifted(Pb, dth=[Fr(0), delta_star])
    ks = kkt(Pstar, [floor_i])
    slk, _ = Pstar.slacks(ks.y)
    say(f"- at tau*: floor multiplier {ks.lam[floor_i]}; slacks of a_lo[0,0], a_lo[1,0], floor: "
        f"{[str(slk[Pstar.offsets['a_lo'][0].start + k]) for k in (0, 2)]}, {slk[floor_i]}; min slack over all rows {min(slk)}")
    sc_star = exact_point(Pstar)
    say(f"- exact classification at tau* (rationally recentred): status {sc_star.status}; strong {[rk(Pstar, i) for i in sc_star.strong]}, "
        f"weak {[rk(Pstar, i) for i in sc_star.weak]}, LICQ on strong+weak {sc_star.licq_weak}, near {sc_star.near}")
    mB = [list(r) for r in kkt(Pb, [floor_i]).Jy[:2]]
    mF = [list(r) for r in kkt(Pb, []).Jy[:2]]
    full_maps = {}
    for pc in (sc_star.pieces or []):
        if pc.full:
            full_maps.setdefault(fmtJ(pc.Jobs), []).append(tuple(rk(Pstar, i) for i in pc.T))
    say(f"- incident pieces (T = weak rows held): {len(sc_star.pieces or [])}; full-dimensional pieces' distinct maps: "
        + "; ".join(f"{m} (T = {ts})" for m, ts in full_maps.items()))
    adj_ok = (sc_star.status == "switching" and set(full_maps) == {fmtJ(mB), fmtJ(mF)}
              and fmtJ(mB) == fmtJ(maps["B"]) and fmtJ(mF) == fmtJ(maps["F"]))
    # sides, exact and executor
    side_ok = True
    for sgn, want in ((-1, "B"), (+1, "F")):
        tau = tau_star + sgn * Fr(5, 100)
        Pt = shifted(Pb, dth=[Fr(0), Fr(3, 4) * tau])
        sct = exact_point(Pt)
        ex_lab = label(Pt, sct)
        th11 = 13.0 + 0.75 * float(tau)
        u = np.array([[13.0], [th11]])
        res = execute(INST, d10["s"], XF, u, CFG)
        Pe, sce = analyse_step(INST, CFG, d10["s"], XF, u, res)
        ex2 = label(Pe, sce)
        # the executor's own output, independent of the classification seeded from it
        fl = res.multipliers["s_lo"][1, 1]
        fsl = float(d10["s"][1] + (np.array(B_INC) @ res.a[0])[1] + X[1] + (np.array(B_INC) @ res.a[1])[1] + X[1])  # node 1 level at horizon end
        direct = (res.active["s_lo"][1, 1] and np.isfinite(fl) and fl > 1e-6 and abs(fsl) < 1e-6) if want == "B" else (
            (not res.active["s_lo"][1, 1]) and np.isfinite(fl) and abs(fl) < 1e-9 and fsl > 1e-6)
        yex = np.array([float(v) for v in sct.y])
        sched_gap = float(np.max(np.abs(yex - res.a.ravel())))
        direct = bool(direct) and np.isfinite(sched_gap) and sched_gap < 1e-7
        say(f"  - executor direct: floor active {bool(res.active['s_lo'][1, 1])}, floor multiplier {fl:.3e}, horizon-end node-1 level {fsl:.4f}, "
            f"schedule vs exact solve {sched_gap:.1e}")
        ok_side = ex_lab == want and ex2 == want and direct
        side_ok &= ok_side
        say(f"- tau = tau* {'-' if sgn < 0 else '+'} 0.05: exact classification {ex_lab}, executor {ex2} (want {want}) "
            f"[theta_11 = {th11:.6f}]")
    # exact KKT signs on both held systems at the facet and at the outer endpoints (affine in tau, so the sign checks cover the sides)
    def slacks_ok(P_, A_):
        k_ = kkt(P_, A_)
        sl_, _ = P_.slacks(k_.y)
        return all(v >= 0 for v in sl_), all(k_.lam[i] >= 0 for i in A_), k_
    P_end = shifted(Pb, dth=[Fr(0), Fr(3, 4)])  # tau = 1 (the twin's data)
    sB0 = slacks_ok(Pb, [floor_i])  # tau = 0
    sBs = slacks_ok(Pstar, [floor_i])  # facet, held B
    sFs = slacks_ok(Pstar, [])  # facet, held F
    sF1 = slacks_ok(P_end, [])  # tau = 1
    signs_ok = all(a and b for a, b, _ in (sB0, sBs, sFs, sF1)) and sBs[2].lam[floor_i] == 0 and sB0[2].lam[floor_i] > 0
    say(f"- exact KKT feasibility and multiplier signs: B at tau = 0 {sB0[:2]}, B at the facet {sBs[:2]} (floor multiplier {sBs[2].lam[floor_i]}), "
        f"F at the facet {sFs[:2]}, F at tau = 1 {sF1[:2]}; both systems are affine in tau, so B holds on [0, tau*] and F on [tau*, 1]")
    adj_ok = adj_ok and signs_ok
    check("C4", adj_ok and side_ok and check_tau, f"tau* = {float(tau_star):.9f} (matches expected 0.659934628: {check_tau}); at tau* status "
          f"{sc_star.status} with maps {{O J_B, O J_F}} exactly: {adj_ok}; B below, F above in exact and executor (two probes, executor output checked directly): {side_ok}; exact signs on [0,1]: {signs_ok}")

    # ============================================================ C5 release = visited piece
    say()
    say("## C5: formal release equals the visited slack piece")
    rel = kkt(Pb, [i for i in scb.strong if i != floor_i])
    t10 = w1t["days"][10]
    Pt10, sct10 = t10["P"], t10["sc"]
    same_J = rel.Jy == sct10.Jy
    same_O = [rel.Jy[v] for v in Pb.obs] == sct10.Jobs and [rel.Jy[v] for v in Pb.obs] == DESIGN_J["F"]
    held = [i for i in scb.strong if i != floor_i]  # binding run's strong set minus the floor, carried to the twin's data
    relt = kkt(Pt10, held)
    slt, _ = Pt10.slacks(relt.y)
    feas = all(v >= 0 for v in slt) and all(relt.lam[i] >= 0 for i in held)
    same_sol = relt.y == sct10.y and not sct10.strong and held == []
    relb = kkt(Pb, [i for i in scb.strong if i != floor_i])
    slb, _ = Pb.slacks(relb.y)
    say(f"- released KKT (floor dropped) at the binding run's data violates the floor: floor slack {slb[floor_i]} "
        f"(so the release is not the solution there; that is the counterfactual)")
    check("C5", same_J and same_O and feas and same_sol,
          f"full schedule sensitivity of kkt(P, strong minus floor) equals the twin's day-10 one: {same_J}; first-action rows equal "
          f"the twin's and F: {same_O}; the released KKT solution at the twin's data is feasible ({feas}) and is the twin's solution ({same_sol})")

    # ============================================================ C6 proposition
    say()
    say("## C6: Proposition 2 at day 10")
    ra = row_analysis(Pb, scb.strong, floor_i)
    Am = sorted(set(scb.strong) - {floor_i})
    h = [int(v) for v in Pb.C[floor_i]]
    Th = T_times(Pb, Am, h)
    p_t = [Th[v] for v in Pb.obs]
    Jm = kkt(Pb, Am).Jy
    q_t = [sum((h[v] * Jm[v][j] for v in range(Pb.n) if h[v]), Fr(0)) for j in range(Pb.d)]
    p_closed = [Fr(50) * x for x in p_t]
    q101 = q_t[0] - 101 * q_t[1]
    say(f"- identity {ra['identity']}; (i) p not in col(O J): {ra['c1']}; (ii) q not in row(O J): {ra['c2']}; step rank "
        f"{ra['rank_minus']} -> {ra['rank_plus']}; predicted change {ra['pred']:+d}")
    say(f"- p = ({', '.join(str(v) for v in p_t)}), 50 p = ({', '.join(str(v) for v in p_closed)}); "
        f"q = ({', '.join(str(v) for v in q_t)}); q(1, -101) = {q101}")
    okp = (ra["identity"] and ra["c1"] and ra["c2"] and ra["pred"] == 1 and ra["rank_plus"] - ra["rank_minus"] == 1
           and p_closed == DESIGN_P and q_t == DESIGN_Q and q101 == 100)
    check("C6", okp, "identity exact, (i) and (ii) true, predicted and actual change +1; 50 p and q equal the closed form; q(1,-101) = 100")

    # ============================================================ C7 / C8 windows
    say()
    say("## C7: windows (all steps single-piece; window_identification and profiled_information)")
    # slack jobs at day 10: the twin's day-10 map (== released F, C5)
    win = {}
    for case in ("W1", "W2"):
        r_run, r_twin = runs[(case, "run")], runs[(case, "twin")]
        Hlist = (1, 2, 3, 10) if case == "W1" else range(1, 11)
        for Hp in Hlist:
            t0 = 10 - Hp + 1
            win[(case, Hp, "slack")] = window_stats(jobs_map(r_twin), t0, Hp)
            win[(case, Hp, "bind")] = window_stats(jobs_map(r_run), t0, Hp)
    say()
    say("| case | H' | start | pieces (days t0..10, binding run) | rank M slack -> bind | d_ex slack -> bind | d_cur = rank F | span slack -> bind | strengths (bind) | SE weaker dir | directional SE along (1,-101), other current direction held fixed |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    for (case, Hp, kind), w in win.items():
        if kind != "bind":
            continue
        s = win[(case, Hp, "slack")]
        seq = runs[(case, "run")]["seq"][w["t0"]:11]
        say(f"| {case} | {Hp} | {w['t0']} | {seq} | {s['rankM']} -> {w['rankM']} | {s['d_cur']} -> {w['d_cur']} | "
            f"{w['d_cur']} / {w['rank_F']} | {s['span']} -> {w['span']} | {', '.join(f'{v:.5f}' for v in w['strengths'])} | "
            f"{w['se_weak']:.4f} | {(f'{w[chr(115)+chr(101)+chr(95)+chr(98)+chr(108)+chr(105)+chr(110)+chr(100)]:.4f}' if w['estimable'] else 'n/a (outside the identified span)')} |")
    say()
    consist = all(w["d_cur"] == w["rank_F"] for w in win.values())
    est_ok = all(w["estimable"] == (not (case == "W2" and Hp in (8, 9, 10))) for (case, Hp, kind), w in win.items() if kind == "bind")
    thr_ok = all(w["se_weak"] <= THRESH for (c, h_, k), w in win.items() if k == "bind" and c == "W1")
    say(f"- d_cur (window_identification) equals rank of the profiled information in every window: {consist}")
    say(f"- noise-aware threshold {THRESH}: SE of the weaker identified direction at sigma {SIGMA_NOISE}, W1 binding run: "
        + ", ".join(f"H'={h_}: {win[('W1', h_, 'bind')]['se_weak']:.4f}" for h_ in (1, 2, 3, 10)) + f"; all pass: {thr_ok}")
    slack_str = {Hp: win[("W1", Hp, "slack")]["strengths"] for Hp in (1, 2, 3, 10)}
    say("- slack twin strengths (W1): " + "; ".join(f"H'={h_}: {[round(v, 5) for v in s]}" for h_, s in slack_str.items()))

    # Check the expected ranks, dimensions and spans before comparing against the full-precision frozen inputs.
    design_rows = {  # (case, H') -> (rankM slack, rankM bind, d slack, d bind, span slack, span bind)
        **{("W1", h_): (h_, h_ + 1, 1, 2, "(101, 1)", "all") for h_ in (1, 2, 3, 10)},
        **{("W2", h_): (h_, h_ + 1, 1, 2, "(101, 1)", "all") for h_ in range(1, 8)},
        ("W2", 8): (7, 8, 0, 1, "none", "(0, 1)"),
        ("W2", 9): (8, 9, 1, 1, "(1, 1)", "(1, 1)"),
        ("W2", 10): (9, 10, 1, 1, "(101, 1)", "(101, 1)"),
    }
    ok7 = consist and thr_ok and est_ok
    bad7 = []
    for (case, Hp), exp in design_rows.items():
        s, b = win[(case, Hp, "slack")], win[(case, Hp, "bind")]
        got = (s["rankM"], b["rankM"], s["d_cur"], b["d_cur"], s["span"], b["span"])
        if got != exp:
            ok7 = False
            bad7.append(f"{case} H'={Hp}: got {got}, expected {exp}")
    for b in bad7:
        finding("C7 differs from the reference values for " + b)
    check("C7 against the reference values (comparison with corrected_expectations.json in the last section)", ok7,
          "rank M, d_ex and identified spans match the W1 and W2 reference values" if not bad7 else "; ".join(bad7))

    # ---- C8 corollary
    say()
    say("## C8: corollary per window, (ii') and (iii) with the lifted q E_j")
    q_floor = q_t  # q = h'J of the released system at the binding step (d_u entries)
    say()
    say("| case | H' | (ii') some invisible change moves the floor | (iii) no invisible change with current plan fixed moves it | predicted d_ex change | actual | match |")
    say("|---|---|---|---|---|---|---|")
    ok8, witness = True, {}
    for (case, Hp, kind), w in win.items():
        if kind != "slack":
            continue
        K, _ = certified_kernel(w["Mq"], w["dim"])
        Elast = w["Es"][Hp - 1]
        qE = lift([q_floor], sources(Elast))[0]
        dotq = lambda v: sum((qE[c] * v[c] for c in range(w["dim"]) if qE[c] and v[c]), Fr(0))  # noqa: E731
        ii = any(dotq(k) != 0 for k in K)
        cur_unit = [[Fr(int(c == s0)) for c in range(w["dim"])] for s0 in w["src0"]]
        Nn = null_rational([list(r) for r in w["Mq"]] + cur_unit, w["dim"])  # kernel of M with the current plan fixed
        iii = all(dotq(k) == 0 for k in Nn)
        pred = 1 if (ii and iii) else 0
        act = win[(case, Hp, "bind")]["d_cur"] - w["d_cur"]
        good = pred == act
        ok8 &= good
        if (case, Hp) in (("W2", 9), ("W2", 10)):
            bad = [k for k in Nn if dotq(k) != 0]
            if bad:
                v = bad[0]
                last = v[w["dim"] - 1]
                vn = [x / last for x in v]
                witness[(case, Hp)] = (vn, dotq(vn))
        say(f"| {case} | {Hp} | {ii} | {iii} | {pred} | {act} | {good} |")
    say()
    for (case, Hp), (vn, qv) in witness.items():
        say(f"- witness for (iii) failing, {case} H' = {Hp}: kernel vector with theta_11 = 1 and current plan unchanged, entries "
            f"(from the window's first plan entry) {[str(x) for x in vn[:3]]} ... {[str(x) for x in vn[-3:]]}; q E_{Hp - 1} v = {qv} (= {float(qv):.6f}, expected -100/101)")
    w9 = witness.get(("W2", 9))
    ok_w = all(k in witness for k in (("W2", 9), ("W2", 10))) and all(v[1] == Fr(-100, 101) for v in witness.values())
    check("C8", ok8 and ok_w, "d_ex change equals (ii') and (iii) in every window (W1 H' 1,2,3,10 and W2 H' 1-10); W2 H' = 9, 10: (ii') true, (iii) false with "
          f"q E_{{H'-1}} v = -100/101 (window-relative) on the explicit witness: {ok_w}")

    # ============================================================ C9 finite differences
    say()
    say("## C9: finite differences of the day-10 first action at the logged state")
    ok9, worst = True, {}
    for name, rr, Jm_ in (("B (binding run)", w1r, maps["B"]), ("F (twin)", w1t, maps["F"])):
        d = rr["days"][10]
        Jf = np.array([[float(v) for v in r] for r in Jm_])
        w_ = 0.0
        for k in range(2):
            for sg in (1.0, -1.0):
                dv = np.zeros(2)
                dv[k] = sg
                for hh in (1e-4, 1e-5):
                    fd = fd_forward(INST, CFG, d["s"], XF, d["u"], dv, hh)
                    e = float(np.max(np.abs(fd - Jf @ dv)))
                    w_ = e if not np.isfinite(e) else max(w_, e)
        worst[name] = w_
        ok9 &= bool(np.isfinite(w_)) and w_ < 1e-6
    check("C9", ok9, "forward differences in theta_10 and theta_11, both signs, h = 1e-4 and 1e-5: max error "
          + ", ".join(f"{k}: {v:.1e}" for k, v in worst.items()))

    # ============================================================ C10 affine kernel and SE
    say()
    say("## C10: affine-kernel column and standard errors (slack twin, W1)")
    say()
    say("| H' | largest invisible change of (today's, tomorrow's) target, tail entries bounded by 1 | closed form 101^-H', 101^(1-H') | equal |")
    say("|---|---|---|---|")
    ok10 = True
    for Hp in (1, 2, 3, 10):
        w = win[("W1", Hp, "slack")]
        K, _ = certified_kernel(w["Mq"], w["dim"])
        assert len(K) == 1, f"kernel dimension {len(K)}"
        k = K[0]
        if Hp == 1:
            unb = k[0] != 0 and k[1] != 0 and len(k) == 2  # both current coordinates move along the kernel line, no tail to bound it
            ok10 &= unb
            say(f"| 1 | unbounded (no tail entries) | unbounded | {unb} |")
            continue
        tail = max(abs(k[c]) for c in range(2, w["dim"]))
        v0, v1 = abs(k[0]) / tail, abs(k[1]) / tail
        cf0, cf1 = Fr(1, 101 ** Hp), Fr(1, 101 ** (Hp - 1))
        eq = (v0 == cf0 and v1 == cf1)
        ok10 &= eq
        say(f"| {Hp} | ({float(v0):.3g}, {float(v1):.3g}) | ({float(cf0):.3g}, {float(cf1):.3g}) | {eq} (exact rationals) |")
    say()
    say("The C7 table gives the binding run's standard errors from the computed profiled information at sigma = 0.05. Reference values for the weaker direction: "
        "0.1015, 0.0513, 0.0512, 0.0512; along (1, -101): 0.1015, 0.0510, 0.0510, 0.0510.")
    ok_ind = True
    ind_rows = []
    for h_ in (1, 2, 3, 10):
        w = win[("W1", h_, "bind")]
        # Build the reference window matrix from the analytical F and B piece maps.
        Mq_d = []
        for j in range(h_):
            Jd = DESIGN_J["B"] if j == h_ - 1 else DESIGN_J["F"]
            Mq_d += lift(Jd, sources(w["Es"][j]))
        Fq = indep_profiled(Mq_d, w["src0"])
        tr, det = Fq[0][0] + Fq[1][1], Fq[0][0] * Fq[1][1] - Fq[0][1] * Fq[1][0]
        disc = float(tr * tr - 4 * det) ** 0.5
        lam_min = (float(tr) - disc) / 2
        # more accurate small eigenvalue: det / lam_max
        lam_max = (float(tr) + disc) / 2
        lam_min = float(det) / lam_max
        se_w = SIGMA_NOISE / lam_min ** 0.5
        uFu = float(Fq[0][0] - 2 * 101 * Fq[0][1] + 101 * 101 * Fq[1][1]) / (1 + 101 * 101)
        se_b = SIGMA_NOISE / uFu ** 0.5
        rel_w, rel_b = abs(se_w - w["se_weak"]) / se_w, abs(se_b - w["se_blind"]) / se_b
        ind_rows.append((h_, se_w, w["se_weak"], rel_w, se_b, w["se_blind"], rel_b))
        ok_ind &= rel_w < 1e-12 and rel_b < 1e-12
    say()
    say("Relative differences in standard errors using an independent exact profiled-information calculation with Fractions and rational pivoting on a window matrix from the analytical F and B maps. "
        + "; ".join(f"H'={h_}: weaker {rw:.1e}, along (1,-101) {rb:.1e}" for h_, _, _, rw, _, _, rb in ind_rows))
    se_design_weak = {1: 0.1015, 2: 0.0513, 3: 0.0512, 10: 0.0512}
    se_design_blind = {1: 0.1015, 2: 0.0510, 3: 0.0510, 10: 0.0510}
    ok_se = all(abs(win[("W1", h_, "bind")]["se_weak"] - se_design_weak[h_]) < 6e-5 and
                abs(win[("W1", h_, "bind")]["se_blind"] - se_design_blind[h_]) < 6e-5 for h_ in (1, 2, 3, 10))
    check("C10", ok10 and ok_se and ok_ind,
          f"affine-kernel numbers equal 101^-H' and 101^(1-H') as exact rationals: {ok10}; SEs match the reference values to 4 digits: {ok_se}; "
          f"SEs equal an independent exact profiled-information calculation on a window matrix built from the analytical F and B maps, within 1e-12 relative: {ok_ind} "
          "(the frozen JSON holds strengths only, no SEs)")

    # ============================================================ C11 cross-piece alias
    say()
    say("## C11: cross-piece alias in the slack twin")
    twin = w1t
    th_t = list(twin["theta"])
    d10t = twin["days"][10]
    a_tw = d10t["sc"].y[:2]  # exact twin day-10 action
    # Y piece at the alias plan: theta_10 = 13 + delta, theta_11 = 14.5
    s10 = [Fr(float(v)) for v in d10t["s"]]
    P0 = pqp_at(s10, [Fr(13), Fr(29, 2)])
    ssc = exact_point(P0)
    P0_lab = label(P0, ssc)
    Yrow = next(i for i in range(P0.mc) if rk(P0, i) == "a_lo[1,1]")
    ky = kkt(P0, [Yrow])
    slope = ky.Jy[1][0]
    delta = (a_tw[1] - ky.y[1]) / slope
    transfer_match = (ky.y[0] == a_tw[0])
    say(f"- alias plan: Delta theta_11 = +3/4; day-10 drain match on the Y piece gives Delta theta_10 = {delta} = {float(delta):.8f} "
        f"(expected about -0.49517); Y-piece transfer equals the twin's: {transfer_match}; twin day-10 exact action {[str(v) for v in a_tw]}")
    dth = [Fr(0)] * 12
    dth[11] = Fr(3, 4)
    dth[10] = delta
    for j in range(9, -1, -1):
        dth[j] = -dth[j + 1] / 101
    th_a = [th_t[j] + float(dth[j]) if j < 12 else th_t[j] for j in range(40)]
    al = run(th_a)
    gaps = [float(np.max(np.abs(al["days"][t]["a0"] - twin["days"][t]["a0"]))) for t in range(T_DAYS)]
    sgaps = [float(np.max(np.abs(al["days"][t]["s"] - twin["days"][t]["s"]))) for t in range(T_DAYS)]
    cur_change = (float(dth[9]), float(dth[10]))
    say(f"- alias run piece sequence {al['seq']} (twin {twin['seq']}); max |action - twin action| per day: "
        f"{max(gaps):.2e} (days 0-9: {max(gaps[:10]):.2e}, day 10: {gaps[10]:.2e}); max state gap {max(sgaps):.2e}")
    applied = [th_a[j] - th_t[j] for j in range(12)]
    say(f"- current-plan change at H' = 2 (theta_9, theta_10), rational: ({cur_change[0]:.4f}, {cur_change[1]:.4f}); rational Delta theta_0 = {float(dth[0]):.3e}. "
        f"Applied float shift (theta' - theta, entries 0..11): {['%.3e' % v for v in applied]}; entries below float resolution at 13 are applied as zero, and the replay is the test")
    ok11 = (max(gaps) < 1e-10 and al["seq"] == "F" * 10 + "Y" and transfer_match and abs(float(delta) + 0.49517) < 1e-4
            and abs(cur_change[0] - 0.0049) < 5e-5 and abs(cur_change[1] + 0.4952) < 5e-5)
    check("C11", ok11, f"all logged actions equal to {max(gaps):.1e}; day 10 on {al['seq'][-1]} (expected Y); Delta theta_10 = {float(delta):.6f}")

    # ============================================================ N1 negative control
    say()
    say("## N1: negative control (a limit on today's level never adds a direction)")
    sN = [Fr(25, 2), Fr(1, 2)]
    uN = np.array([[12.0], [13.0]])
    sNf = np.array([12.5, 0.5])
    resN = execute(INST, sNf, XF, uN, CFG)
    PN, scN = analyse_step(INST, CFG, sNf, XF, uN, resN)
    strongN = sorted(rk(PN, i) for i in scN.strong)
    say(f"- state (12.5, 0.5), plan (12, 13): status {scN.status}; strong rows {strongN}; weak {[rk(PN, i) for i in scN.weak]}; "
        f"slack of both node-1 floors: {[str(PN.slacks(scN.y)[0][i]) for i in range(PN.mc) if rk(PN, i) in ('s_lo[0,1]', 's_lo[1,1]')]}")
    today = next((i for i in scN.strong if rk(PN, i) == "s_lo[0,1]"), None)
    endf = next((i for i in scN.strong if rk(PN, i) == "s_lo[1,1]"), None)
    okN = False
    if today is not None and endf is not None and sorted(scN.strong) == sorted([today, endf]):
        rN = row_analysis(PN, scN.strong, today)
        # step rank with only the end floor held (today's floor removed) -> with it added
        say(f"- adding today's floor to the held set: step rank {rN['rank_minus']} -> {rN['rank_plus']}; (i) {rN['c1']}; (ii) {rN['c2']}; "
            f"q = 0: {rN['q_zero']}; classification {rN['pred']:+d}")
        okN = rN["rank_minus"] == 2 and rN["rank_plus"] == 1 and rN["pred"] == -1 and (rN["rank_plus"] - rN["rank_minus"]) == -1 and not rN["c2"]
        # the same row at the binding step of the worked case, for contrast
    else:
        finding(f"N1: the strong set at (12.5, 0.5) is {strongN}; not exactly the two node-1 floors")
    check("N1", okN, "holding the end-of-horizon floor and adding today's floor drops the step rank 2 -> 1; Proposition classification -1")

    # ============================================================ final comparisons
    final_comparisons(win, maps, runs)

    # ---------------------------------------------------------------- summary
    say()
    say("## Summary")
    say()
    say("| check | result |")
    say("|---|---|")
    for cid, ok, _ in RESULTS:
        say(f"| {cid} | {'PASS' if ok else 'FAIL'} |")
    say()
    nfail = sum(not ok for _, ok, _ in RESULTS)
    say(f"Failed checks: {nfail}. Findings (mismatches against the frozen predictions or reference values): {len(FINDINGS)}")
    for f in FINDINGS:
        say(f"- {f}")
    text = "\n".join(OUT) + "\n"
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as fh:
        fh.write(text)
    print(text)
    return 0 if all(ok for _, ok, _ in RESULTS) else 1


def _sha(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _subspace_equal(A, Bv, d):
    A = [[Fr(x) for x in v] for v in A]
    Bv = [[Fr(x) for x in v] for v in Bv]
    rA = rank_q(A, d) if A else 0
    rB = rank_q(Bv, d) if Bv else 0
    rU = rank_q(A + Bv, d) if (A or Bv) else 0
    return rA == rB == rU


def final_comparisons(win, maps, runs):
    """The only place the frozen prediction files are read. Never edited (hashes are checked before and after)."""
    say()
    say("## Final comparisons against the frozen predictions")
    say()
    say("`data/worked-case/pieces.json` and `data/worked-case/corrected_expectations.json` are loaded here only, read-only; "
        "SHA-256 is checked before and after.")
    pj, cj = os.path.join(PRED, "pieces.json"), os.path.join(PRED, "corrected_expectations.json")
    h0 = (_sha(pj), _sha(cj))
    pieces = json.load(open(pj))
    exp = json.load(open(cj))
    # C2 against pieces.json
    bad2 = []
    for k in "FBZY":
        want = [[Fr(v) for v in r] for r in pieces[k]]
        if maps[k] != want:
            bad2.append(k)
            finding(f"C2 vs pieces.json: piece {k} differs: computed {fmtJ(maps[k])}, frozen {pieces[k]}")
    check("C2 vs pieces.json", not bad2, "first-action map of F, B, Z, Y equal as rationals" if not bad2 else f"differs for {bad2}")
    # C7 against corrected_expectations.json
    say()
    say("| window | seq | rank M | d_ex | span | strength max abs diff | result |")
    say("|---|---|---|---|---|---|---|")
    expected_keys = {f"{c} H'={h_} {'slack' if k == 'slack' else 'binding'}" for (c, h_, k) in win}
    missing, extra = sorted(expected_keys - set(exp)), sorted(set(exp) - expected_keys)
    ok7, worst = not missing and not extra and len(exp) == 28, 0.0
    if missing or extra:
        finding(f"C7 keys: missing {missing}, unexpected {extra}")
    for key, e in ((k, exp[k]) for k in sorted(expected_keys & set(exp))):
        case, rest = key.split(" H'=")
        Hp, kind = rest.split(" ")
        Hp = int(Hp)
        w = win[(case, Hp, "slack" if kind == "slack" else "bind")]
        rr = runs[(case, "twin" if kind == "slack" else "run")]
        seq = rr["seq"][w["t0"]:11]
        span_ok = _subspace_equal(w["Icur"], [[Fr(x) for x in v] for v in e["span"]], 2)
        sd = [abs(a - float(b)) for a, b in zip(w["strengths"], e["strengths"])] if len(w["strengths"]) == len(e["strengths"]) else [float("inf")]
        sdm = max(sd) if sd else 0.0
        if not all(np.isfinite(sd)):
            sdm = float("inf")
        worst = max(worst, sdm)
        good = seq == e["seq"] and w["rankM"] == e["rank_M"] and w["d_cur"] == e["d_ex"] and span_ok and sdm < 1e-9
        ok7 &= good
        if not good:
            finding(f"C7 vs corrected_expectations.json {key}: seq {seq}/{e['seq']}, rank M {w['rankM']}/{e['rank_M']}, d_ex {w['d_cur']}/{e['d_ex']}, "
                    f"span equal {span_ok}, strengths {w['strengths']} vs {e['strengths']}")
        say(f"| {key} | {seq} | {w['rankM']} | {w['d_cur']} | {span_ok} | {sdm:.1e} | {'ok' if good else 'MISMATCH'} |")
    say()
    check("C7 vs corrected_expectations.json", ok7, f"{len(exp)} windows (sequence, rank M, d_ex, identified span, strengths within 1e-9); worst strength difference {worst:.1e}")
    h1 = (_sha(pj), _sha(cj))
    check("prediction files untouched", h0 == h1, "SHA-256 of both files equal before and after the comparison")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=os.path.join(BENCH, "report.md"))
    sys.exit(main(ap.parse_args().report))
