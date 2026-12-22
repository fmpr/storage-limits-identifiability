"""Test the outlet-reserve experiment and report on network episodes and synthetic grids.

    python experiments/outlets_fixtures.py [synthetic]       (default: all; "synthetic" skips the real-plumbing fixtures)

Network fixtures (about 5 min): 1 M = 0 reproduces the baseline fingerprints bitwise; 2 shift invariance
of the first action and the exact first-action map at logged baseline steps with strictly slack outlet floors; 3 the noise-aware
reference is the unshifted one; 4 the gate (planted M too small, violation only on the last forecast horizon); 5 rebuilds by the
control, strength and attribution passes reproduce the first pass's fingerprints and a dropped reserve is refused; 9 row-level
release semantics. Report fixtures (synthetic grids with hand-computed answers): 6 stale or mixed arms refused; 7 missing control
coverage is reported, not dropped; 8 Q, transitions, control shares, bounds and every reading rule fired once.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from paths import results  # noqa: E402

RESULTS = []
FAMS = ("constant", "step", "event_response")
BASE_GRID = results("connected")


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""), flush=True)


def near(a, b, tol=1e-9):
    return a is not None and abs(a - b) <= tol


# ====================================================================== part A: real plumbing

def part_a():
    import episodes as P
    from exact import exact_point, network_pqp, row_key
    from rhplan.executor import execute
    from rhplan.rollout import forecast

    REG = dict(kappa=0.0, partition="connected", recovery=False, band_rel=0.02)
    args = (100, "step", "H3b1", "tracking", 12, 6, False)

    # 1 -----------------------------------------------------------------------------------------------
    fps = {}
    for M in (None, 0.0):
        inst, cfg, sched, rcfg, ep = P.make_episode(*args, dict(REG, outlet_reserve=M))
        fps[M] = P.episode_fingerprint(inst, sched, ep)
    logged = None
    p = os.path.join(BASE_GRID, "connected", "k0.0", "12-6", "episodes.jsonl")
    if os.path.exists(p):
        for l in open(p):
            e = json.loads(l)["episode"]
            if e["seed"] == 100 and e["family"] == "step" and e["mode"] == "tracking":
                logged = e["fingerprint"]
    check("1 M = 0 reproduces the no-reserve fingerprints bitwise" + (" and the logged baseline" if logged else " (no logged grid here)"),
          fps[None] == fps[0.0] and (logged is None or logged == fps[None]), f"{fps[None]} {fps[0.0]} {logged}")

    # shared objects
    inst_b, cfg, sched_b, rcfg, ep_b = P.make_episode(*args, dict(REG))
    inst_s, _, sched_s, _, ep_s = P.make_episode(*args, dict(REG, outlet_reserve=300.0))
    outl = np.unique(np.asarray(inst_b.outlet_nodes, int))
    out = np.zeros(inst_b.n_nodes)
    out[outl] = 300.0

    # 2 -----------------------------------------------------------------------------------------------
    # seed 101 step: seed 100's outlets sit on their floor at every step, so it has no strictly slack step to test
    a2 = (101, "step", "H3b1", "tracking", 12, 6, False)
    inst_b, cfg, sched_b, rcfg, ep_b = P.make_episode(*a2, dict(REG))
    inst_s, _, sched_s, _, _ = P.make_episode(*a2, dict(REG, outlet_reserve=300.0))
    outl = np.unique(np.asarray(inst_b.outlet_nodes, int))
    out = np.zeros(inst_b.n_nodes)
    out[outl] = 300.0
    n_ok, ok_all, worst = 0, True, 0.0
    for t in range(int(ep_b.actions.shape[0])):
        x = forecast(inst_b, t, cfg.horizon, rcfg.events)
        rb = execute(inst_b, ep_b.states[t], x, sched_b.plan_at(t, cfg), cfg)
        if np.asarray(rb.active["s_lo"])[:, outl].any() or np.min(np.asarray(rb.s)[:, outl]) <= 1e-6:
            continue  # outlet floors not strictly slack at this logged baseline step
        rs = execute(inst_s, ep_b.states[t] + out, x, sched_s.plan_at(t, cfg), cfg)
        Pb, scb = P.analyse_step(inst_b, cfg, ep_b.states[t], x, sched_b.plan_at(t, cfg), rb)
        Ps, scs = P.analyse_step(inst_s, cfg, ep_b.states[t] + out, x, sched_s.plan_at(t, cfg), rs)
        gap = float(np.max(np.abs(np.asarray(rb.a[0]) - np.asarray(rs.a[0]))))
        worst = max(worst, gap)
        same_map = scb.status == scs.status and scb.Jobs == scs.Jobs and sorted(scb.strong) == sorted(scs.strong)
        ok_all &= same_map and gap <= 1e-8  # rtol = 0
        n_ok += 1
        if n_ok == 3:
            break
    check("2 shifted executor: first action (atol 1e-8, rtol 0) and exact first-action map equal the baseline's at 3 strictly slack steps",
          n_ok == 3 and ok_all, f"steps {n_ok}, worst action gap {worst:.2e}")

    inst_b, cfg, sched_b, rcfg, ep_b = P.make_episode(*args, dict(REG))
    inst_s, _, sched_s, _, ep_s = P.make_episode(*args, dict(REG, outlet_reserve=300.0))
    outl = np.unique(np.asarray(inst_b.outlet_nodes, int))

    # 3 and 4 and 5 use one reserve episode record (anchors cut to one window, as the unit of the record is what is tested)
    P.ANCHORS, P.HPS = (0,), (1,)
    reg_res = P.regime_of(dict(REG, outlet_reserve=300.0))
    reg_base = P.regime_of(dict(REG))
    rec = P.run_episode((100, "step", "tracking", "H3b1", 12, 6, False, reg_res))
    rec_b = P.run_episode((100, "step", "tracking", "H3b1", 12, 6, False, reg_base))
    E, Eb = rec["episode"], rec_b["episode"]
    shifted_ref_median = float(np.median(np.asarray(inst_s.Phi, float) @ np.asarray(inst_s.s0, float)))
    check("3 the noise-aware reference and capacity scale are the unshifted ones (equal to the baseline's, not the shifted instance's)",
          E["ref_median"] == Eb["ref_median"] and E["ref"] == Eb["ref"] and E["cap_median"] == Eb["cap_median"]
          and E["reserve"]["ref_median_unshifted"] == Eb["ref_median"] and abs(shifted_ref_median - Eb["ref_median"]) > 1.0
          and E["partition"]["ref"] == Eb["partition"]["ref"] and E["partition"]["schedule_rel"] == Eb["partition"]["schedule_rel"]
          and E["partition"]["event_response_low"] == Eb["partition"]["event_response_low"],
          f"{E['ref_median']:.4f} vs shifted {shifted_ref_median:.1f}")

    # 4 -----------------------------------------------------------------------------------------------
    inst_f = types.SimpleNamespace(outlet_nodes=np.array([1]), n_nodes=3)

    def fake(floor_active=False, s=None, H=2):
        lo = np.zeros((H, 3), bool)
        lo[0, 1] = floor_active
        return types.SimpleNamespace(active=dict(s_lo=lo, s_hi=np.zeros((H, 3), bool)), s=np.full((H, 3), 5.0) if s is None else s)

    def gate(calls, shortfall=0.0):
        acc, rows = dict(floor_active=0, min_slack=np.inf, calls=0), []
        for r in calls:
            P.gate_update(acc, rows, inst_f, r)
        ep = types.SimpleNamespace(shortfall=np.full((len(calls), 3), shortfall))
        return P.outlet_gate(inst_f, ep, acc, 300.0, 299.0, len(calls))["ok"]

    last_only = np.full((2, 3), 5.0)
    last_only[1, 1] = -1e-3  # only the last call's last forecast day dips below the floor
    check("4a gate: clean passes; floor row active, a slack <= 0 only on the last call's last forecast day, and a shortfall each fail",
          gate([fake(), fake(), fake()]) and not gate([fake(), fake(True), fake()]) and not gate([fake(), fake(), fake(s=last_only)])
          and not gate([fake()], shortfall=0.1) and not gate([fake(s=np.zeros((2, 3)))]))
    # 4d: the gate cannot pass vacuously (empty accumulator: infinite slack; fewer calls than executed steps; non-finite slack)
    ep0 = types.SimpleNamespace(shortfall=np.zeros((2, 3)))
    g_empty = P.outlet_gate(inst_f, ep0, dict(floor_active=0, min_slack=np.inf, calls=0), 300.0, 299.0, 2)
    g_short = P.outlet_gate(inst_f, ep0, dict(floor_active=0, min_slack=5.0, calls=1), 300.0, 299.0, 2)
    g_zero_T = P.outlet_gate(inst_f, types.SimpleNamespace(shortfall=np.zeros((0, 3))), dict(floor_active=0, min_slack=5.0, calls=0), 300.0, 299.0, 0)
    nan_last = np.full((2, 3), 5.0)
    nan_last[1, 1] = np.nan  # a NaN on the last forecast day after clean calls that Python's min can miss
    term = types.SimpleNamespace(shortfall=np.zeros((2, 3)), terminated_at=2)
    acc_t, rows_t = dict(floor_active=0, min_slack=np.inf, calls=0), []
    for r_ in (fake(), fake()):
        P.gate_update(acc_t, rows_t, inst_f, r_)
    check("4d gate: an empty accumulator, fewer calls than executed steps, an empty episode, a NaN on the last forecast day, and a "
          "terminated episode do not pass",
          not g_empty["ok"] and not g_empty["slack_finite"] and not g_short["ok"] and not g_short["calls_ok"] and not g_zero_T["ok"]
          and not gate([fake(), fake(s=nan_last)]) and gate([fake(), fake()])
          and not P.outlet_gate(inst_f, term, acc_t, 300.0, 299.0, 2)["ok"])
    inst_t, cfg_t, sched_t, rcfg_t, ep_t = P.make_episode(*args, dict(REG, outlet_reserve=0.5))
    acc, rows = dict(floor_active=0, min_slack=np.inf, calls=0), []
    for t in range(int(ep_t.actions.shape[0])):
        P.gate_update(acc, rows, inst_t, execute(inst_t, ep_t.states[t], forecast(inst_t, t, cfg_t.horizon, rcfg_t.events),
                                               sched_t.plan_at(t, cfg_t), cfg_t))
    g_small = P.outlet_gate(inst_t, ep_t, acc, 0.5, P.reserve_bound(P.episode_parts(*args, dict(REG))[0], cfg_t.horizon), int(ep_t.actions.shape[0]))
    check("4b gate: a planted M = 0.5 fails on a real episode, M = 300 passes and meets the capacity bound",
          not g_small["ok"] and E["reserve"]["gate"]["ok"] and E["reserve"]["gate"]["M_ge_bound"],
          f"M 0.5: floor-active calls {g_small['floor_active_calls']}, min slack {g_small['min_pred_outlet_slack']:.3f}")
    check("4c reserve record: inflows equal the baseline rollout's over the common prefix, overflow/shortfall by node type, shifted fingerprints",
          E["reserve"]["inflow_match"] and E["reserve"]["prefix_steps"] >= 1 and set(E["reserve"]["overflow"]) == {"outlet", "interior"}
          and set(E["reserve"]["shortfall"]) == {"outlet", "interior"} and set(E["reserve"]["shifted_fp"]) == {"s0", "storage", "targets"}
          and E["fill_coords"] == "reserve" and Eb["fill_coords"] == "original")

    # 5 -----------------------------------------------------------------------------------------------
    import est_grade
    import limits_removed
    inst_c, _, sched_c, _, ep_c = P.make_episode(E["seed"], E["family"], E["config"], E["mode"], E["nodes"], E["regions"], E["nested"], E["regime"])
    ok_ctl = P.check_fingerprint(E, inst_c, sched_c, ep_c) is True  # controls and strengths rebuild from the logged regime
    inst_a, _, sched_a, ep_a, _, _ = est_grade.episode(100, "step", "k0.0/12-6", "connected", 300.0)  # attribution
    ok_att = P.check_fingerprint(E, inst_a, sched_a, ep_a) is True
    inst_n, _, sched_n, ep_n, _, _ = est_grade.episode(100, "step", "k0.0/12-6", "connected")  # reserve dropped
    try:
        P.check_fingerprint(E, inst_n, sched_n, ep_n)
        refused = False
    except AssertionError:
        refused = True
    r = limits_removed.run((rec, "interior"))
    check("5 reserve episode rebuilt by the control, strength and attribution paths reproduces the first pass's fingerprints; a dropped reserve is refused",
          ok_ctl and ok_att and refused and r["episode"]["fingerprint_ok"] is True and r["episode"]["release"] == "interior"
          and r["episode"]["regime"]["outlet_reserve"] == 300.0 and r["episode"]["outlet_reserve"] == 300.0
          and r["episode"]["source_fingerprint"] == E["fingerprint"], f"control {ok_ctl} attribution {ok_att} refused {refused}")
    try:
        P.reserve_of(dict(outlet_reserve=300.0, regime=dict(outlet_reserve=None)))
        conflict = False
    except AssertionError:
        conflict = True
    no_fp = dict(E, fingerprint=None)
    try:
        P.check_fingerprint(no_fp, inst_c, sched_c, ep_c)
        legacy = True
    except AssertionError:
        legacy = False
    check("5b a record whose top-level reserve disagrees with its regime is refused; a reserve record without a fingerprint is refused "
          "(including older records)", conflict and not legacy)

    # 9 -----------------------------------------------------------------------------------------------
    # Released rows are physically deleted: the block keeps its key and shape, rowmap lists the kept rows, the released rows' keys
    # can no longer appear in any row set, and a release that touches no active row changes nothing. A finite
    # right-hand side can change the exact certification even when the released row is inactive.
    n_done, ok9, notes = 0, True, []
    for t in range(int(ep_b.actions.shape[0])):
        u, x = sched_b.plan_at(t, cfg), forecast(inst_b, t, cfg.horizon, rcfg.events)
        rb = execute(inst_b, ep_b.states[t], x, u, cfg)
        if not np.asarray(rb.active["s_lo"])[:, outl].any():
            continue
        P0, sc0 = P.analyse_step(inst_b, cfg, ep_b.states[t], x, u, rb)
        strong_out = [i for i in sc0.strong if row_key(P0, i)[0] == "s_lo" and row_key(P0, i)[2] in set(outl.tolist())]
        if not strong_out:
            continue
        Pall = network_pqp(inst_b, cfg, ep_b.states[t], x, u, drop=limits_removed.DROP)
        via_release, via_drop = limits_removed.classify_relaxed(inst_b, cfg, ep_b.states[t], x, u, "all")[1], exact_point(Pall)
        P1 = network_pqp(inst_b, cfg, ep_b.states[t], x, u, release={"s_lo": outl.tolist()})
        sc1 = exact_point(P1)
        left = [i for i in sc1.strong if row_key(P1, i)[0] == "s_lo" and row_key(P1, i)[2] in set(outl.tolist())]
        nrel = len(outl) * cfg.horizon
        any_ceil_out = np.asarray(rb.active["s_hi"])[:, outl].any()
        sc_oc = limits_removed.classify_relaxed(inst_b, cfg, ep_b.states[t], x, u, "outlet_ceiling")[1]
        P_oc = network_pqp(inst_b, cfg, ep_b.states[t], x, u, release={"s_hi": outl.tolist()})
        P_none = network_pqp(inst_b, cfg, ep_b.states[t], x, u, release={"s_hi": []})
        keep = P1.rowmap["s_lo"]
        ok9 &= (sc1.status != "unresolved" and sc_oc.status != "unresolved" and limits_removed.classify_relaxed(inst_b, cfg, ep_b.states[t], x, u, "interior")[1].status != "unresolved")
        ok9 &= (via_release.Jobs == via_drop.Jobs and not left and len(P1.d0) == len(P0.d0) - nrel and P1.C.shape[0] == len(P1.d0)
                and P1.offsets["s_lo"][1] == P0.offsets["s_lo"][1] and len(keep) == P0.offsets["s_lo"][0].stop - P0.offsets["s_lo"][0].start - nrel
                and not (set(int(v) % inst_b.n_nodes for v in keep) & set(outl.tolist()))
                and len(P_oc.d0) == len(P0.d0) - nrel
                and np.array_equal(P_none.C, P0.C) and P_none.d0 == P0.d0  # an empty release is the unreleased system
                and (any_ceil_out or (sc_oc.Jobs == sc0.Jobs and sc_oc.status == sc0.status)))
        n_done += 1
        if n_done == 2:
            break
    check("9 release deletes the rows: 'all' equals the drop path; releasing outlet floors leaves no outlet floor row strong, deletes exactly "
          "the outlet rows (rowmap, shape kept); an empty release is the unreleased system; releasing outlet ceilings that are not "
          "binding leaves the classification unchanged", n_done == 2 and ok9, f"steps {n_done}")


# ====================================================================== part B: synthetic report

def write_cell(G, arm, R, seeds, spec, reserve=None, relax=None, ctl_release="all", ctl_dir=None, anchors=20, tweak=None, gate_ok=lambda s, f: True,
               relax_tweak=None):
    """spec(seed, fam, t) -> dict(exact, full); relax = {stem: spec2(seed, fam, t) -> (both_exact, relaxed_full)}."""
    d = os.path.join(G, arm, "k0.0", f"12-{R}")
    os.makedirs(d, exist_ok=True)
    du = 3 * R
    eps = []
    for s in seeds:
        for f in FAMS:
            info = {} if arm == "random" else dict(arm=arm, n_candidates=5)
            regime = dict(rho=0.01, band_rel=0.02, spread=1.0, edge_prob=None, recovery=False, kappa=0.0, partition=arm,
                          outlet_reserve=reserve)
            ep = dict(seed=s, family=f, mode="tracking", config="H3b1", nodes=12, regions=R, nested=False, regime=regime,
                      partition=dict(info=info), excluded=False, fingerprint=dict(instance="a", schedule="b", rollout="c"),
                      terminated_at=None)
            if reserve is not None:
                ep["reserve"] = dict(M=reserve, bound=299.2, inflow_match=True, baseline_fingerprint=dict(instance="a", schedule="b", rollout="c"),
                                     gate=dict(ok=gate_ok(s, f), M_ge_bound=True, calls_ok=True, slack_finite=True))
                ep["contact"] = dict(calls=30, any=20, out_floor=0, out_ceil=3, int_floor=18, int_ceil=9, int_floor_today=3,
                                     int_floor_future=18, int_ceil_today=1, int_ceil_future=9)
            wins = []
            for t in range(anchors):
                p = spec(s, f, t)
                wins.append(dict(t=t, Hp=10, exact_kind="exact" if p["exact"] else "lower_bound", d_exact=du if p["full"] else du - 1))
            eps.append(dict(episode=ep, steps=[dict(node_bound_exec=True)], windows=wins))
    if tweak:
        tweak(eps)
    with open(os.path.join(d, "episodes.jsonl"), "w") as fh:
        for r in eps:
            fh.write(json.dumps(r) + "\n")
    outd = d if ctl_dir is None else os.path.join(ctl_dir, arm, "k0.0", f"12-{R}")
    for stem, sp in (relax or {}).items():
        os.makedirs(outd, exist_ok=True)
        rels = []
        rel_name = {"relax": "all", "relax_interior": "interior", "relax_outlet_ceiling": "outlet_ceiling", "relax_outlet_floor": "outlet_floor"}[stem]
        for s in seeds:
            for f in FAMS:
                rw = []
                for t in range(anchors):
                    p = spec(s, f, t)
                    both, rfull = sp(s, f, t)
                    rw.append(dict(t=t, Hp=10, d_relaxed=du if rfull else du - 1, kind_relaxed="exact" if both else "lower_bound",
                                   d_orig=du if p["full"] else du - 1, kind_orig="exact" if p["exact"] else "lower_bound"))
                rels.append(dict(episode=dict(seed=s, family=f, mode="tracking", config="H3b1", nodes=12, regions=R, nested=False,
                                              regime=dict(rho=0.01, band_rel=0.02, spread=1.0, edge_prob=None, recovery=False, kappa=0.0,
                                                          partition=arm, outlet_reserve=reserve), partition=arm, release=rel_name,
                                              outlet_reserve=reserve, fingerprint_ok=True,
                                              source_fingerprint=dict(instance="a", schedule="b", rollout="c")), windows=rw))
        if relax_tweak:
            relax_tweak(stem, rels)
        with open(os.path.join(outd, stem + ".jsonl"), "w") as fh:
            for r in rels:
                fh.write(json.dumps(r) + "\n")


def frac(k, offset=0):
    """First k of a seed's 60 windows (family-major, anchor-minor) are True."""
    return lambda s, f, t: FAMS.index(f) * 20 + t < k


def build(tmp, name, base_k, res_k, x_k, xi_k=None, xo_k=None, xof_k=None, seeds=range(100, 116), res_spec=None, base_tweak=None, **kw):
    """Baseline full on the first base_k windows, reserve on the first res_k (or res_spec), controls on the first x_k / xi_k / xo_k."""
    G, B, C = (os.path.join(tmp, name, d) for d in ("res", "base", "ctl"))
    seeds = list(seeds)
    bf = frac(base_k)
    rf = res_spec or (lambda s, f, t: dict(exact=True, full=frac(res_k)(s, f, t)))
    write_cell(B, "connected", 6, seeds, lambda s, f, t: dict(exact=True, full=bf(s, f, t)), relax=None, tweak=base_tweak)
    rel = {"relax": lambda s, f, t: (True, frac(x_k)(s, f, t))}
    if xi_k is not None:
        rel["relax_interior"] = lambda s, f, t: (True, frac(xi_k)(s, f, t))
    if xo_k is not None:
        rel["relax_outlet_ceiling"] = lambda s, f, t: (True, frac(xo_k)(s, f, t))
    write_cell(G, "connected", 6, seeds, rf, reserve=300.0, relax=rel, **kw)
    if xof_k is not None:  # baseline outlet-floor control goes to the controls dir
        write_cell(B, "connected", 6, seeds, lambda s, f, t: dict(exact=True, full=bf(s, f, t)),
                   relax={"relax_outlet_floor": lambda s, f, t: (True, frac(xof_k)(s, f, t))}, ctl_dir=C, tweak=base_tweak)
    return G, B, C


def run(G, B, C, seed_list=None):
    import outlets_report as OR
    extra = list(range(100, 116)) if seed_list is None else seed_list
    cells, problems = OR.analyse(G, B, C, 300.0, 20, extra)
    problems = [p for p in problems if "cell directory" not in p]  # the synthetic grid holds one cell only
    return next(c for c in cells if c["arm"] == "connected" and c["R"] == 6), problems


def part_b():
    import outlets_report as OR
    import episodes as P
    tmp = tempfile.mkdtemp(prefix="outrep-")

    # 8a survives, interior carries: base 40, reserve 30 (subset of base's), X 10, X_int 5, X_oc 25, X_of 30
    c, pr = run(*build(tmp, "s_int", 40, 30, 10, 5, 25, 30))
    m = c["cmp"]
    F, Xi, Xo = m["controls"]["X"], m["controls"]["X_int"], m["controls"]["X_oc"]
    check("8a Q 0.75, transitions 30/10/0/20 per seed, F 1/3, X_int 5/60, X_oc 25/60, F_of 1/6, bounds, survives: interior carries it",
          near(m["base"], 40 / 60) and near(m["reserve"], 0.5) and near(m["Q"], 0.75) and m["n_pairs"] == 16
          and m["transitions"] == {"full->full": 480, "full->partial": 160, "partial->full": 0, "partial->partial": 320}
          and all(t == {"full->full": 30, "full->partial": 10, "partial->partial": 20} for t in m["transitions_by_seed"].values())
          and near(F["F"], 0.5 - 10 / 60) and near(Xi["X"], 5 / 60) and near(Xo["X"], 25 / 60)
          and near(m["F_of_baseline"]["F"], 40 / 60 - 30 / 60) and near(m["bounds"]["reserve"]["lo"], 0.5) and near(m["bounds"]["reserve"]["hi"], 0.5)
          and near(m["bounds"]["Q_lo"], 0.75) and near(m["coverage"], 1.0) and near(m["loo_Q_min"], 0.75)
          and c["reading"] == "survives" and c["which"] == "interior limits carry it" and not pr,
          f"{c['reading']} {c['which']} Q {m['Q']} problems {pr}")

    # 8b outlet ceilings carry it; 8c jointly
    c, _ = run(*build(tmp, "s_oc", 40, 30, 10, 28, 5, 30))
    c2, _ = run(*build(tmp, "s_joint", 40, 30, 10, 28, 25, 30))
    check("8b X_int 28/60 and X_oc 5/60 -> outlet ceilings carry it; 8c X_int 28/60 and X_oc 25/60 -> jointly",
          c["which"] == "outlet ceilings carry it" and c2["which"].startswith("jointly"), f"{c['which']} | {c2['which']}")

    # 8d depends (reserve share 3/60 = 0.05 < 0.10)
    c, _ = run(*build(tmp, "dep", 40, 3, 0, 0, 0))
    check("8d reserve share 0.05 -> depends on reachable outlet floors", c["reading"] == "depends on reachable outlet floors", c["why"])

    # 8e anomaly: reserve 0.5 but X 28/60 -> F 2/60 < 0.10
    c, _ = run(*build(tmp, "anom", 40, 30, 28, 0, 0))
    check("8e reserve share 0.5, F 2/60 -> anomaly", c["reading"] == "anomaly" and near(c["cmp"]["controls"]["X"]["F"], 2 / 60), c["why"])

    # 8f partly dependent by Q (12/60 against 40/60 -> Q 0.3, F 0.2)
    c, _ = run(*build(tmp, "partly", 40, 12, 0, 0, 0))
    check("8f Q 0.3 -> partly dependent", c["reading"] == "partly dependent" and near(c["cmp"]["Q"], 0.3), f"{c['reading']} {c['why']}")

    # 8g partly dependent by the leave-one-out: base 0.5, one seed 1.0 and fifteen at 0.2 -> Q exactly 0.5, loo 0.4
    def lop(s, f, t):
        return dict(exact=True, full=(frac(60)(s, f, t) if s == 100 else frac(12)(s, f, t)))
    c, _ = run(*build(tmp, "loo", 30, 0, 0, 0, 0, res_spec=lop))
    check("8g Q = 0.5 but leaving the 1.0 seed out gives 0.4 -> partly dependent", c["reading"] == "partly dependent"
          and near(c["cmp"]["Q"], 0.5) and near(c["cmp"]["loo_Q_min"], 0.4), f"{c['reading']} Q {c['cmp']['Q']} loo {c['cmp']['loo_Q_min']}")

    # 8h inconclusive: 11 retained pairs
    c, _ = run(*build(tmp, "few", 40, 30, 10, 5, 25, seeds=range(100, 111)), seed_list=list(range(100, 111)))
    check("8h 11 retained pairs -> inconclusive", c["reading"] == "inconclusive" and "11 retained pairs" in c["why"], c["why"])

    # 8i bounds straddle: 25% of the reserve's windows inexact (t >= 15), exact ones 3.6% full -> pooled [~0.06, ~0.31] straddles 0.10
    def straddle(s, f, t):
        return dict(exact=t < 15, full=t < 15 and FAMS.index(f) * 20 + t < 4)
    c, _ = run(*build(tmp, "strad", 40, 0, 0, 0, 0, res_spec=straddle))
    check("8i all-window bounds straddle 0.10 -> inconclusive, before the 'depends' rule", c["reading"] == "inconclusive"
          and "straddle 0.10" in c["why"], c["why"])

    # 8j invalid: one episode fails the gate
    c, _ = run(*build(tmp, "inval", 40, 30, 10, 5, 25, 30, gate_ok=lambda s, f: not (s == 103 and f == "step")))
    check("8j one reserve episode fails the gate -> invalid", c["reading"] == "invalid" and c["integrity_failures"] == 1, c["why"])

    # 6 stale or mixed arms refused at every join
    def bad_reserve(eps):
        eps[0]["episode"]["regime"]["outlet_reserve"] = 100.0
        eps[0]["episode"]["reserve"]["M"] = 100.0
    c, pr = run(*build(tmp, "stale", 40, 30, 10, 5, 25, 30, tweak=bad_reserve))
    check("6a an episode with another reserve than the cell's is refused (invalid reading, named in the problems)",
          c["reading"] == "invalid" and any("reserve 100" in p for p in pr), f"{c['reading']}")
    G, B, C = build(tmp, "mix", 40, 30, 10, 5, 25, 30)
    d = os.path.join(G, "connected", "k0.0", "12-6")
    lines = open(os.path.join(d, "relax_interior.jsonl")).read().splitlines()
    rec0 = json.loads(lines[0])
    rec0["episode"]["release"] = "all"  # a mislabelled control
    open(os.path.join(d, "relax_interior.jsonl"), "w").write("\n".join([json.dumps(rec0)] + lines[1:]) + "\n")
    c, pr = run(G, B, C)
    check("6b a relax record whose release does not match its file is refused", any("release 'all', expected 'interior'" in p for p in pr), str(pr[:2]))
    recs = [dict(episode=dict(regime=dict(outlet_reserve=300.0))), dict(episode=dict(regime={}))]
    try:
        P.assert_one_reserve(recs, "cell")
        mixed = False
    except AssertionError:
        mixed = True
    strength_rows = [dict(episode=dict(outlet_reserve=300.0)), dict(episode=dict(outlet_reserve=None))]
    try:
        P.assert_one_reserve(strength_rows, "rows")
        mixed2 = False
    except AssertionError:
        mixed2 = True
    check("6c a baseline record in a reserve cell directory (episodes, or strength rows carrying the reserve) is refused", mixed and mixed2)

    # 7 missing control coverage reported, not dropped
    c, pr = run(*build(tmp, "nocov", 40, 30, 10, xi_k=None, xo_k=25, xof_k=30))
    Xi = c["cmp"]["controls"]["X_int"]
    txt = OR.render([c], pr, "G", "B", 300.0, 20)
    check("7 a missing X_int control is shown as 'control file missing' in the table and gives 'which limits: inconclusive', not a silent drop",
          Xi is None and c["reading"] == "survives" and "inconclusive" in c["which"] and "| X_int | control file missing |" in txt
          and "| F_of (baseline, outlet floors released) |" in txt, f"{c['which']}")
    c, pr = run(*build(tmp, "noxof", 40, 30, 10, 5, 25))  # no baseline control at all: reported as missing too
    txt = OR.render([c], pr, "G", "B", 300.0, 20)
    check("7b a missing baseline X_of control is a table row 'control file missing', not an absent row",
          c["cmp"]["F_of_baseline"] is None and "F_of (baseline, outlet floors released) | control file missing" in txt)


def part_d():
    """Check that an episode terminating at step 0 can be included in the pilot summary."""
    import episodes as P
    full = dict(episode=dict(seed=1, family="step", mode="tracking", config="H3b1", terminated_at=None, band_width_rel=0.02,
                             regime=dict(P.REGIME0), profile=dict(executor=1.0)), steps=[], windows=[])
    zero = dict(episode=dict(seed=2, family="step", mode="tracking", config="H3b1", terminated_at=0, T_eff=0, regime=dict(P.REGIME0),
                             reserve=dict(M=300.0, gate=dict(ok=False))), steps=[], windows=[])
    try:
        txt = P.summarise_all([full, zero], "t")
        ok = "2/step/tracking@0" in txt
    except Exception as e:  # noqa: BLE001
        ok, txt = False, repr(e)
    check("8 the pilot summary accepts a record terminated at step 0", ok, txt[:80])


def part_c():
    """Check control provenance, baseline and pairing checks, exact thresholds, Q veto precedence and resume identity."""
    import outlets_report as OR
    import sweep_exact_strength as SES
    tmp = tempfile.mkdtemp(prefix="outrep2-")

    # 2: a control record from another first-pass episode, a wrong release, and a d_orig disagreement never feed F
    clean_c, _ = run(*build(tmp, "ok2", 40, 30, 10, 5, 25, 30))
    n_clean = clean_c["cmp"]["controls"]["X"]["n_windows"]

    def stale(stem, rels):
        if stem == "relax":
            rels[0]["episode"]["source_fingerprint"] = dict(instance="OTHER", schedule="b", rollout="c")
            rels[1]["episode"]["fingerprint_ok"] = False
            rels[2]["episode"]["release"] = "interior"
            rels[3]["episode"].pop("outlet_reserve")
            rels[4]["windows"][0]["d_orig"] += 1  # one window whose original dimension disagrees with the episode's
    c, pr = run(*build(tmp, "stale2", 40, 30, 10, 5, 25, 30, relax_tweak=stale))
    nx = c["cmp"]["controls"]["X"]["n_windows"]
    check("2 stale control (source fingerprint), unmatched rebuild, wrong release, missing reserve, d_orig disagreement: each flagged, "
          "its windows dropped from F, reading invalid",
          c["reading"] == "invalid" and nx == n_clean - 4 * 20 - 1 and sum("control record" in p for p in pr) == 4
          and any("disagrees with the episode" in p for p in pr), f"windows {nx} of {n_clean}; problems {len(pr)}")

    # 3: baseline pairing
    def base_has_reserve(eps):
        eps[0]["episode"]["reserve"] = dict(M=300.0)

    def base_fp(eps):
        eps[1]["episode"]["fingerprint"] = dict(instance="a", schedule="OTHER", rollout="c")

    def base_cfg(eps):
        eps[2]["episode"]["nodes"] = 10
        eps[3]["episode"]["partition"] = dict(info=dict(arm="connected", n_candidates=7))
    c1, p1 = run(*build(tmp, "b1", 40, 30, 10, 5, 25, 30, base_tweak=base_has_reserve))
    c2, p2 = run(*build(tmp, "b2", 40, 30, 10, 5, 25, 30, base_tweak=base_fp))
    c3, p3 = run(*build(tmp, "b3", 40, 30, 10, 5, 25, 30, base_tweak=base_cfg))
    check("3 baseline holding a reserve record, a baseline fingerprint that is not the reserve arm's unshifted rebuild, a config or "
          "partition difference between arms: each flagged and reads invalid",
          all(c["reading"] == "invalid" for c in (c1, c2, c3)) and any("carries an outlet reserve" in p for p in p1)
          and any("does not reproduce the baseline" in p for p in p2) and any("'nodes' differs" in p for p in p3)
          and any("'partition' differs" in p for p in p3), f"{[len(p) for p in (p1, p2, p3)]}")

    # exact thresholds: twelve seeds exactly at baseline share 18/60 pass the inclusive 0.30 gate; X_int exactly half is not "below half"
    c, pr = run(*build(tmp, "edge", 18, 12, 2, 5, 5, None, seeds=range(100, 112)), seed_list=list(range(100, 112)))
    check("exact thresholds a: 12 seeds at baseline share 18/60 are not below the 0.30 gate (float mean was 0.29999999999999993)",
          "baseline share" not in c["why"] and c["cmp"]["base"] == OR.Fr(3, 10), f"{c['reading']} {c['why']}")
    c, _ = run(*build(tmp, "half", 40, 30, 10, 15, 25, 30))
    check("exact thresholds b: X_int exactly half the reserve share (15/60 against 30/60) is not 'below half': jointly, not interior",
          c["which"].startswith("jointly"), c["which"])

    # no Q veto: reserve windows 20% inexact, reserve share bounds [0.40, 0.60] clear 0.10, Q bounds [0.4, 0.6] straddle 0.5, Q = 0.5
    def partial(s, f, t):
        return dict(exact=t < 16, full=t < 16 and FAMS.index(f) * 20 + t < 28)
    c, _ = run(*build(tmp, "veto", 60, 0, 5, 5, 5, res_spec=partial))
    q = c["cmp"]["bounds"]
    check("rule 2: all-window bounds on Q straddle 0.5 (reserve [0.40, 0.60] against baseline 1) -> inconclusive",
          c["reading"] == "inconclusive" and "straddle 0.5" in c["why"] and q["Q_lo"] < OR.Q_MIN <= q["Q_hi"], f"{c['reading']} {c['why']}")
    # ... but the Q veto does not suppress an anomaly (rule 4 does not depend on Q): same windows, X = reserve -> F 0
    c, _ = run(*build(tmp, "vetoanom", 60, 0, 0, 0, 0, res_spec=lambda s_, f_, t_: dict(exact=t_ < 16, full=t_ < 16 and FAMS.index(f_) * 20 + t_ < 28)))
    c2, _ = run(*build(tmp, "vetoanom2", 60, 0, 60, 0, 0, res_spec=partial))
    check("rule 2: the Q veto comes after rules 3 and 4, so the same cell with F = 0 still reads anomaly",
          c2["reading"] == "anomaly", f"{c2['reading']} {c2['why']}")

    # which limits needs only the control it credits: interior credited although X_oc is missing
    c, _ = run(*build(tmp, "intonly", 40, 30, 10, 5, None, 30))
    check("which limits: interior credited from X_int alone when X_oc is missing; outlet-ceiling credit needs X_int too",
          c["which"] == "interior limits carry it", c["which"])

    # transitions list zero counts; ledger present
    check("transitions list the zero counts; the ledger splits missing windows", set(clean_c["cmp"]["transitions"]) ==
          {"full->full", "full->partial", "partial->full", "partial->partial"} and clean_c["cmp"]["ledger"]["reserve"]["planned"] == 16 * 60
          and clean_c["cmp"]["ledger"]["reserve"]["missing"] == 0)


    # 3: a control record whose logged regime or config is not its episode's is refused
    def ctl_regime(stem, rels):
        if stem == "relax":
            rels[0]["episode"]["regime"] = dict(rels[0]["episode"]["regime"], outlet_reserve=None)
            rels[1]["episode"]["config"] = "H2b1"
    c, pr = run(*build(tmp, "ctlreg", 40, 30, 10, 5, 25, 30, relax_tweak=ctl_regime))
    check("3b a control whose logged regime (reserve dropped) or config differs from its episode is refused and dropped",
          c["reading"] == "invalid" and c["cmp"]["controls"]["X"]["n_windows"] == n_clean - 40
          and any("regime" in p and "control record" in p for p in pr) and any("config 'H2b1'" in p for p in pr), str(len(pr)))

    # 5: windows outside the planned grid never enter the numerator; out-of-study records are problems
    def extra_family(eps):
        e = json.loads(json.dumps(eps[0]))
        e["episode"]["family"] = "mystery"
        eps.append(e)
    c, pr = run(*build(tmp, "extrafam", 40, 30, 10, 5, 25, 30, tweak=extra_family))
    check("5 an unknown family in the reserve grid adds no matched window and is flagged as outside the plan",
          c["cmp"]["n_matched"] == clean_c["cmp"]["n_matched"] and any("outside the planned roster" in p for p in pr), str(pr[:1]))
    c, pr = run(*build(tmp, "extraseed", 40, 30, 10, 5, 25, 30, seeds=range(100, 117)), seed_list=list(range(100, 116)))
    check("5b a seed outside --seed-list is flagged and adds no matched window", c["cmp"]["n_pairs"] == 16
          and any("outside the planned roster" in p for p in pr))
    def bad_cfg(eps):
        eps[0]["episode"]["config"] = "H2b1"
        eps[1]["episode"]["regime"]["kappa"] = 0.003
    c, pr = run(*build(tmp, "studycfg", 40, 30, 10, 5, 25, 30, tweak=bad_cfg))
    check("5c a reserve record outside the study settings (config, kappa) is flagged, reading invalid", c["reading"] == "invalid"
          and any("config 'H2b1'" in p for p in pr) and any("kappa" in p for p in pr))

    # 4: attribution joined to the first pass, complete, today-row gains are failures
    from core import ANCHORS
    G, B, C = build(tmp, "attr", 40, 30, 10, 5, 25, 30)
    d = os.path.join(G, "connected", "k0.0", "12-6")
    fpd = dict(instance="a", schedule="b", rollout="c")
    def arow(s_, f_, t_, **kw):
        r = dict(seed=s_, family=f_, t=t_, outlet_reserve=300.0, source_fingerprint=fpd, fingerprint_ok=True, d_ex=18, rows=1,
                 detail=[dict(key="s_hi", horizon_day=2, node=3, outlet=False, rank_change=1, d_ex_without=17)])
        r.update(kw)
        return r
    planned = [(s_, f_, t_) for s_ in (100, 101, 102, 103) for f_ in FAMS for t_ in ANCHORS if t_ < 20]
    def write_attr(rows):
        open(os.path.join(d, "attribution.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in rows))
    write_attr([arow(*k) for k in planned])
    c_ok, pr_ok = run(G, B, C)
    rows = [arow(*k) for k in planned]
    rows[0] = arow(*planned[0], source_fingerprint=dict(instance="OTHER"))
    rows[1] = arow(*planned[1], fingerprint_ok=False)
    rows[2]["detail"] = [dict(key="s_hi", horizon_day=0, node=3, outlet=False, rank_change=1, d_ex_without=17)]
    write_attr(rows[:-5])
    c, pr = run(G, B, C)
    check("4 attribution: a clean file passes; a stale source fingerprint, a failed rebuild, a today-level rank gain and a truncated "
          "file are each integrity failures, raised before the reading (invalid)",
          c_ok["reading"] == "survives" and not pr_ok and c["reading"] == "invalid"
          and sum("not rebuilt from its first-pass" in p for p in pr) == 2 and any("today's level raise" in p for p in pr)
          and any("truncated or stale" in p for p in pr), f"{c_ok['reading']} {pr_ok[:1]} | {len(pr)}")

    rows = [arow(*k) for k in planned]
    rows[0] = dict(seed=planned[0][0], family=planned[0][1], t=planned[0][2], outlet_reserve=300.0, skipped="excluded network: fabricated")
    rows[1] = arow(*planned[1], outlet_reserve=0.0)
    write_attr(rows)
    c, pr = run(G, B, C)
    check("9 an attribution row claiming an excluded network for a retained seed, and a row of another reserve, are failures and "
          "not counted", c["reading"] == "invalid" and any("claims an excluded network" in p for p in pr)
          and any("reserve 0.0" in p and "not counted" in p for p in pr) and c["attribution"]["n_windows"] == len(planned) - 2,
          f"{c['attribution']['n_windows']} {len(pr)}")
    write_attr([arow(*k) for k in planned])

    # 2: a flagged strength row is never used
    import outlets_strength as OS
    G, B, C = build(tmp, "str", 40, 30, 10, 5, 25, 30)
    for root, M in ((G, 300.0), (B, None)):
        dd = os.path.join(root, "connected", "k0.0", "12-6")
        eps = [json.loads(l) for l in open(os.path.join(dd, "episodes.jsonl"))]
        for e in eps:
            e["episode"].update(cap_median=1.0, ref_median=1.0)
            for w in e["windows"]:
                w.update(method="smooth", strength=None)
        open(os.path.join(dd, "episodes.jsonl"), "w").write("".join(json.dumps(e) + "\n" for e in eps))
        rows = []
        for e in eps:
            E = e["episode"]
            for w in e["windows"]:
                if w["exact_kind"] != "exact":
                    continue
                rows.append(dict(episode=dict(seed=E["seed"], family=E["family"], mode="tracking", config="H3b1", nodes=12, regions=6,
                                              partition="connected", fingerprint_ok=True, outlet_reserve=M, source_fingerprint=fpd),
                                 t=w["t"], Hp=10, d_exact=w["d_exact"], rank_F=w["d_exact"], strength_exact=[2.0] * w["d_exact"]))
        if M is not None:  # one partial window of seed 100: stale row claiming 18 strong directions
            i = next(i for i, r in enumerate(rows) if r["d_exact"] == 17 and r["episode"]["seed"] == 100)
            rows[i]["episode"]["source_fingerprint"] = dict(instance="OTHER")
            rows[i]["episode"]["outlet_reserve"] = 100.0
            rows[i]["strength_exact"] = [9.0] * 18
            bad_key = (100, rows[i]["episode"]["family"], rows[i]["t"])
        open(os.path.join(dd, "strength_exact.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in rows))
    scells, sprobs = OS.analyse(G, B, 300.0, 20, list(range(100, 116)))
    sc = next(x for x in scells if x["arm"] == "connected" and x["R"] == 6)
    check("2b a strength row flagged stale (source fingerprint, reserve) is dropped, not counted as noise-aware full",
          any("dropped" in p for p in sprobs) and sc["coverage"]["reserve"]["n_missing"] == 1
          and sc["noise_aware"]["n_windows"] == sc["exact_same_subset"]["n_windows"] == 16 * 60 - 1, str(sc["noise_aware"]["n_windows"]))
    # a row whose strength vector is longer than its dimension (d_exact = rank_F = 17, 18 strengths) is dropped too
    dd = os.path.join(G, "connected", "k0.0", "12-6")
    rows = [json.loads(l) for l in open(os.path.join(dd, "strength_exact.jsonl"))]
    i = next(i for i, r in enumerate(rows) if r["d_exact"] == 17 and r["episode"]["seed"] == 101)
    rows[i]["strength_exact"] = [9.0] * 18
    open(os.path.join(dd, "strength_exact.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in rows))
    scells, sprobs = OS.analyse(G, B, 300.0, 20, list(range(100, 116)))
    check("2c a strength row with more strengths than its dimension is dropped", any("18 strengths for d_exact 17" in p for p in sprobs))

    # 7: launcher guards (no computation: each case must stop before any stage runs)
    import subprocess
    sh = os.path.join(_HERE, "run_outlets.sh")
    def launch(env):
        return subprocess.run(["bash", sh, "id"], env=dict(os.environ, PYA="false", **env), capture_output=True, text=True)
    base = os.path.join(tmp, "L", "base")
    os.makedirs(base, exist_ok=True)
    r1 = launch(dict(G=os.path.join(base, "sub"), BASE=base, BCTL=os.path.join(tmp, "L", "bc")))
    r2 = launch(dict(G=os.path.join(tmp, "L", "g"), BASE=base, BCTL=os.path.join(base, "x")))
    r3 = launch(dict(G=os.path.join(tmp, "L", "g3"), BASE=base, BCTL=os.path.join(tmp, "L", "bc3"), ONLY="connected 7"))
    gd = os.path.join(tmp, "L", "g4")
    cd = os.path.join(gd, "connected", "k0.0", "12-6")
    os.makedirs(cd, exist_ok=True)
    open(os.path.join(cd, "episodes.jsonl"), "w").write("{}\n")
    open(os.path.join(cd, ".done-id"), "w").write("M=100 SEEDS=1 stale\n")
    r4 = launch(dict(G=gd, BASE=base, BCTL=os.path.join(tmp, "L", "bc4"), ONLY="connected 6"))
    st4 = open(os.path.join(gd, "status")).read()
    check("7 launcher: an output root inside the baseline or a BCTL inside it is refused; an ONLY matching no cell fails; a done "
          "marker from another reserve or build is refused, not skipped",
          r1.returncode == 2 and r2.returncode == 2 and r3.returncode == 2 and r4.returncode != 0 and "does not match" in st4,
          f"{r1.returncode} {r2.returncode} {r3.returncode} {r4.returncode}")

    # resume identity: a duplicated row cannot stand in for a missing one; the reserve is part of the resume key
    ep = dict(episode=dict(seed=1, family="step", mode="tracking", config="H3b1", regime=dict(outlet_reserve=300.0), fingerprint=dict(a=1)),
              windows=[dict(t=0, Hp=3, method="smooth", strength=[1.0], d_exact=1), dict(t=1, Hp=3, method="smooth", strength=[1.0], d_exact=1)])

    def row(t):
        return dict(episode=dict(seed=1, family="step", mode="tracking", config="H3b1", outlet_reserve=300.0, source_fingerprint=dict(a=1),
                                 partition="random", fingerprint_ok=True), t=t, Hp=3)
    try:
        SES.plan_tasks([ep], [row(0), row(0)], 2)
        refused = False
    except SystemExit:
        refused = True
    done = SES.plan_tasks([ep], [row(0), row(1)], 2)
    noflag = [row(0), row(1)]
    noflag[1]["episode"].pop("fingerprint_ok")
    try:
        SES.plan_tasks([ep], noflag, 2)
        refused = refused and False
    except SystemExit:
        pass
    check("strength resume: two rows for the same (t, Hp) do not stand in for a missing window; a reserve row without fingerprint_ok "
          "is refused; the complete set is skipped",
          refused and done == [] and SES.key(ep["episode"]) != SES.key(dict(ep["episode"], regime=dict(outlet_reserve=None))))


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which != "synthetic":
        part_a()
    part_b()
    part_c()
    part_d()
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} checks pass" + (f"; FAILED: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
