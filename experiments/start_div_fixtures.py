"""Test the start-strategy experiments and reporting.

Each check prints PASS/FAIL. The script exits with status 1 on any failure. Run with OPENBLAS_NUM_THREADS=1.
    python experiments/start_div_fixtures.py            fast checks (plan, draws, re-scoring identity, carry, D2 rule, validation)
    python experiments/start_div_fixtures.py --smoke    also real tasks on one C2 row (C, H, one G part) and one D2 start's setup
"""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

import est_fit  # noqa: E402
import est_grade as G  # noqa: E402
import start_div as S  # noqa: E402
import start_div_report as SR  # noqa: E402
from est_fit import Window  # noqa: E402
from core import selections  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def plan_checks(rows):
    info = S.plan(rows)
    cases = [(c[0], tuple(c[1:])) for c in info["cases"]]
    T = [k for g, k in cases if g == "T"]
    check("T: 18 rows, 17 windows", len(T) == 18 and len({k[:4] for k in T}) == 17)
    check("T: 9 at kappa 0.003, 16 partially identified, 10 at s = 0.01",
          sum(k[0].startswith("k0.003") for k in T) == 9 and sum(rows[k]["d_ex"] < rows[k]["d_u"] for k in T) == 16
          and sum(k[4] == 0.01 for k in T) == 10)
    check("T: 7 from seed 2, 4 from seed 7", sum(k[1] == 2 for k in T) == 7 and sum(k[1] == 7 for k in T) == 4)
    check("T: every row z2/d_ex > 10 at s > 0, every such row included",
          all(S.zd(rows[k]) > 10 and k[4] > 0 for k in T)
          and len(T) == sum(1 for k, r in rows.items() if k[4] > 0 and S.zd(r) > 10))
    lo = [k for g, k in cases if g == "C1_below"]
    mid = [k for g, k in cases if g == "C1_intermediate"]
    tw = {k[:4] for k in T}
    check("C1: 8 below the 0.99 quantile, one per cell x s",
          len(lo) == 8 and len({(k[0], k[4]) for k in lo}) == 8
          and all(rows[k]["arms"]["truth_free"]["est"]["z2"] <= S.q99(rows[k]["d_ex"]) for k in lo))
    check("C1: 4 intermediate, one per cell, above the quantile and z2/d_ex <= 10",
          len(mid) == 4 and len({k[0] for k in mid}) == 4
          and all(S.q99(rows[k]["d_ex"]) < rows[k]["arms"]["truth_free"]["est"]["z2"] and S.zd(rows[k]) <= 10 for k in mid))
    check("C1: no T window, no window twice, both identification statuses",
          not ({k[:4] for k in lo + mid} & tw) and len({k[:4] for k in lo + mid}) == 12
          and 0 < sum(rows[k]["d_ex"] == rows[k]["d_u"] for k in lo + mid) < 12)
    c2 = [(g, k) for g, k in cases if g.startswith("C2")]
    mf = lambda k: rows[k]["arms"]["truth_free"]["matched"] is None or rows[k]["arms"]["truth_free"]["matched"]["err_id_rel"] > 1e-5  # noqa: E731
    gp = lambda k: rows[k]["arms"]["truth_free"]["gap_flag"]  # noqa: E731
    check("C2: 6 s = 0 failures, matched ok 4 (2 gap / 2 not), matched fail 2 (1 / 1)",
          len(c2) == 6 and all(k[4] == 0.0 and rows[k]["arms"]["truth_free"]["est"]["err_id_rel"] > 1e-5 for _, k in c2)
          and sorted((mf(k), gp(k)) for _, k in c2) == [(False, False), (False, False), (False, True), (False, True),
                                                        (True, False), (True, True)]
          and all((g == "C2_matched_fail") == mf(k) for g, k in c2))
    check("D1: 3 capped tail starts, 1 at kappa 0; D2: 7 starts above 1e-8",
          len(info["d1"]) == 3 and sum(x[0].startswith("k0.0/") for x in info["d1"]) == 1 and len(info["d2"]) == 7)
    pil = [tuple(k) for k in info["pilot"]]
    grp = {k: g for g, k in cases}
    check("pilot: 2 T (12-4, 12-6), 2 C1 (12-4, 12-6), 1 C2, all in the cases",
          [grp[k][:2] for k in pil] == ["T", "T", "C1", "C1", "C2"]
          and [k[0][-4:] for k in pil[:4]] == ["12-4", "12-6", "12-4", "12-6"])
    n_exp = 36 * (4 + 2 + 3 + 1 + 1) + 18 + 3 + 7
    check("tasks: 424, unique", info["n_tasks"] == n_exp and len({tuple(t) for t in info["tasks"]}) == n_exp)
    check("plan id stable on recompute, equal to the content hash",
          S.plan(rows)["plan_id"] == info["plan_id"] == S.plan_hash(info))
    pt = [tuple(x) for x in info["pilot_tasks"]]
    check("pilot tasks: the pilot rows' tasks plus one D1 (kappa 0) and one D2",
          sum(x[5] == "D1" for x in pt) == 1 and sum(x[5] == "D2" for x in pt) == 1
          and all(x[5] in ("D1", "D2") or x[:5] in set(pil) for x in pt) and set(pt) <= {tuple(x) for x in info["tasks"]})
    return info


def window_of(key):
    cell, seed, fam, t, s = key
    inst, cfg, sched, ep, xs, noise = G.episode(seed, fam, cell)
    w = G.setup_window(inst, cfg, sched, ep, xs, t)
    return inst, cfg, sched, ep, xs, noise, w


def draw_checks(key, rows):
    cell, seed, fam, t, s = key
    inst, cfg, sched, ep, xs, noise, w = window_of(key)
    R = int(inst.n_regions)
    p = w["persistence"]
    A = S.a_starts(seed, fam, t, w["cols"], R, p)
    B = S.b_starts(seed, fam, t, w["cols"], R, p)
    check("A: 16 starts, reproducible, law p + 0.3|p|Z clipped",
          len(A) == 16 and all(np.array_equal(x, y) for x, y in zip(A, S.a_starts(seed, fam, t, w["cols"], R, p)))
          and np.all(np.concatenate(A) >= 0))
    _, st8 = G.arm_priors(seed, fam, t, G.HP, w["cols"], R, w["theta_true"], p)["truth_free"]
    check("A differs from the original 8 starts (stream 8, not 5)", all(not np.allclose(a, b) for a in A[:7] for b in st8[1:]))
    ok = True
    for x in B:
        for r in range(R):
            idx = [i for i, c in enumerate(w["cols"]) if c % R == r and p[i] > 0 and x[i] > 0]
            ratios = x[idx] / p[idx]
            ok &= bool(np.allclose(ratios, ratios[0], rtol=1e-12))
    check("B: one multiplier per region over all rows (coherent)", ok and len(B) == 8)
    ref = np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)
    th = np.asarray(rows[key]["arms"]["truth_free"]["starts"][rows[key]["arms"]["truth_free"]["best"]]["theta"])
    Gs = S.g_starts(seed, fam, t, w["cols"], R, ref, th)
    okc, oke, oks = True, True, True
    refc = np.array([ref[c % R] for c in w["cols"]])
    for d, kind, rep, x in Gs:
        mov = (x - th) / (d * refc)
        un = x > 0
        if kind == "coherent":
            for r in range(R):
                m = [i for i, c in enumerate(w["cols"]) if c % R == r and un[i]]
                okc &= bool(np.allclose(mov[m], mov[m][0], rtol=1e-9, atol=1e-12))
        else:
            oke &= len(np.unique(np.round(mov[un], 12))) > R
        oks &= np.all(x >= 0)
    check("G: 12 restarts, sizes 1/5/20%, coherent shifts constant per region, entrywise not, clipped",
          len(Gs) == 12 and [g[0] for g in Gs] == [0.01] * 4 + [0.05] * 4 + [0.2] * 4 and okc and oke and oks)
    zero = np.where(th == 0)[0]
    check("G: zero entries of the best point can move", len(zero) == 0 or any(np.any(g[3][zero] > 0) for g in Gs),
          f"{len(zero)} zero entries")
    return w, inst, cfg, ep, noise


def stage0_identity(key, rows):
    cell, seed, fam, t, s = key
    inst, cfg, sched, ep, xs, noise, w = window_of(key)
    R = int(inst.n_regions)
    pri = G.arm_priors(seed, fam, t, G.HP, w["cols"], R, w["theta_true"], w["persistence"])
    p, q = pri["truth_free"][0], pri["truth_centred"][0]
    sigma = s * float(np.median(inst.capacity))
    a_obs = [ep.actions[t + j] + sigma * noise[t + j] for j in range(G.HP)]
    tf = rows[key]["arms"]["truth_free"]
    th = np.asarray(tf["starts"][tf["best"]]["theta"])
    Lp = Window(w["steps"], w["Es"], a_obs, p, G.MU).evaluate(th).L
    Lq = Window(w["steps"], w["Es"], a_obs, q, G.MU).evaluate(th).L
    pred = Lp + G.MU * float(np.sum((th - q) ** 2) - np.sum((th - p) ** 2))
    check("stage 0: L_q = L_p + mu(||th-q||^2 - ||th-p||^2) on the executor", abs(Lq - pred) <= 1e-12 * (1 + Lq),
          f"{Lq:.15g} vs {pred:.15g}")
    check("stage 0: the record's L_hat is reproduced on this machine (bit for bit)", Lp == tf["L_hat"],
          f"{Lp!r} vs {tf['L_hat']!r}")
    rec = S.stage0_task((cell, seed, fam, t, {s: rows[key]}))
    x = rec["by_s"][f"{s:g}"]
    check("stage 0 task: pool incumbent <= estimate, check_tf_L == 0", x["pool_L"] <= x["L_tf_hat"] and x["check_tf_L"] == 0.0)


def carry_checks():
    R = 2
    prev = {(0, 0): 1.0, (0, 1): 2.0, (1, 0): 3.0, (1, 1): 4.0}
    cols = [0, 1, 2, 3, 4, 5]  # rows 0, 1, 2 x 2 regions
    out = S.carry(prev, cols, R, np.full(6, -1.0))
    check("carry: fitted entries kept, a new row takes the latest fitted row of its region",
          list(out) == [1.0, 2.0, 3.0, 4.0, 3.0, 4.0])
    out2 = S.carry({(0, 0): 1.0}, [0, 1], 2, np.array([9.0, 7.0]))
    check("carry: a region never fitted takes the prior", list(out2) == [1.0, 7.0])


def last_stage_checks(key):
    cell, seed, fam, t, s = key
    inst, cfg, sched, ep, xs, noise, w = window_of(key)
    R = int(inst.n_regions)
    Es, cols, _ = selections(cfg, t, G.HP, R)
    phi_s = np.asarray(inst.Phi, float) @ w["steps"][0].s
    prior = np.tile(phi_s, G.HP + (cfg.n_blocks - 1) * cfg.block_len)[cols]
    check("C: stage H' = 10 has the final window's columns, maps and prior",
          list(cols) == list(w["cols"]) and np.array_equal(prior, w["persistence"])
          and all(np.array_equal(E.astype(float), F) for E, F in zip(Es, w["Es"])))
    nested = True
    for hp in range(1, G.HP):
        _, c1, _ = selections(cfg, t, hp, R)
        _, c2, _ = selections(cfg, t, hp + 1, R)
        nested &= set(c1) <= set(c2)
    check("C: stage coordinates are nested (each stage's entries reappear in the next)", nested)


def d2_rule_checks():
    def ev(L, th=0.0):
        return SimpleNamespace(L=L, theta=np.array([th]))

    saved_escape, saved_exact = est_fit.escape, S.exact_L
    out = {}
    try:
        for name, rel, exact in (("big", 2e-6, None), ("mid_ok", 1e-7, (1.0, 1.0 - 1e-7)),
                                 ("mid_rej", 1e-7, (1.0, 1.0)), ("mid_unres", 1e-7, (None, 0.5)), ("tiny", 5e-9, None)):
            e0, e1 = ev(1.0, 0.0), ev(1.0 - rel, 1.0)
            est_fit.escape = lambda win, e, stats, allflip=True, e1=e1: (e1, "escape_cone")
            vals = iter(exact or (0, 0))
            S.exact_L = lambda chk, th, vals=vals: next(vals)
            S.D2_STATS.clear()
            win = SimpleNamespace(steps=[], Es=[], a_obs=[], prior=np.zeros(1), mu=0.0)
            stats = {}
            r, k = S.pre_stop_d2(win, e0, stats)
            out[name] = (r is not None, stats.get("forgone"), list(S.D2_STATS.get("checks", [])))
    finally:
        est_fit.escape, S.exact_L = saved_escape, saved_exact
    check("D2: above 1e-6 accepted without a check", out["big"][0] and not out["big"][2])
    check("D2: between 1e-8 and 1e-6 accepted only if the exact loss agrees",
          out["mid_ok"][0] and not out["mid_rej"][0] and not out["mid_unres"][0] and len(out["mid_ok"][2]) == 1)
    check("D2: at or below 1e-8 declined and recorded as forgone", not out["tiny"][0] and abs(out["tiny"][1] - 5e-9) < 1e-15)
    check("D2: est_fit.pre_stop untouched by the checks", est_fit.pre_stop.__module__ == "est_fit")


def validation_checks():
    L_o, tol = 1.0, G.GAP_TOL * 2.0
    st = SR.status
    check("status: within the witness tolerance is invalid", st(dict(L=L_o - 0.99 * tol), L_o, None) == "invalid")
    check("status: beyond MARGINAL_REL relative is valid without an exact check",
          st(dict(L=L_o * (1 - 2 * S.MARGINAL_REL)), L_o, None) == "valid")
    band = L_o - 3 * tol
    check("status: inside the band, exact loss confirming -> valid",
          st(dict(L=band, L_exact=band), L_o, L_o) == "valid")
    check("status: inside the band, exact loss contradicting -> invalid (probe 100 -> 99.9995 / 100.0001)",
          st(dict(L=99.9995, L_exact=100.0001), 100.0, 100.0) == "invalid")
    check("status: inside the band, exact loss undefined -> ambiguous",
          st(dict(L=band, L_exact=None), L_o, L_o) == "ambiguous" and st(dict(L=band), L_o, None) == "ambiguous")


def report_probe(info):
    """Synthetic records for every planned task, run through start_div_report: (1) marginal B 'repairs' on every T row
    contradicted by the exact loss -> R = 0; (2) one row whose tasks disagree on L_o -> unresolved; (3) D2 repairs on
    its 7 starts (6 rows, 4 seeds) -> Partial with an 18-row T denominator."""
    import contextlib
    import io
    import tempfile
    d = tempfile.mkdtemp(prefix="sdprobe-")
    json.dump(info, open(os.path.join(d, "plan.json"), "w"))
    T = {tuple(c[1:]) for c in info["cases"] if c[0] == "T"}
    bad = tuple(info["cases"][20][1:])  # a C1 row
    harm_rows = {tuple(c[1:]) for c in info["cases"] if c[0].startswith("C1")} - {bad}
    harm_rows = set(sorted(harm_rows)[:2])
    with open(os.path.join(d, "runs.jsonl"), "w") as fh:
        for tk in info["tasks"]:
            k, strat, part = tuple(tk[:5]), tk[5], tk[6]
            row = info["rows"][json.dumps(list(k))]
            z2o = row["est"].get("z2")
            n = {"A": 4, "B": 4, "G": 4}.get(strat, 1)
            fits = [dict(L=100.0, label="stall", n_iter=1, seconds=10.0, n_exec=1, n_classify=0, err_id_rel=0.05, z2=z2o,
                         idx=part * 4 + i if strat in ("A", "B", "G") else part) for i in range(n)]
            rec = dict(zip(S.KEYFIELDS, tk), plan_id=info["plan_id"], fingerprint=S.FINGERPRINT, host="probe",
                       d_ex=row["d_ex"], L_rec=100.0, L_o=100.0, L_o_drift=0.0, err_o=0.05, z2_o=z2o, setup_s=1.0)
            if strat == "B" and part == 0 and k in T:
                fits[0].update(L=99.9995, L_exact=100.0001, z2=0.0)
                rec["L_o_exact"] = 100.0
            if strat == "B" and part == 0 and k in harm_rows:  # an ambiguous candidate can count as harm
                rec["L_o_exact"] = 100.0
                fits[0].update(L=99.9997, L_exact=99.999)                      # valid (exact confirms), safe
                fits[1].update(L=99.9995, err_id_rel=0.2)                      # ambiguous, materially worse
                fits[2].update(L=99.9994)                                      # ambiguous, safe
            if strat == "B" and part == 0 and k == bad:
                rec["L_o"] = 50.0
                fits[0].update(L=60.0, z2=0.0)
            if strat == "D2":
                fits[0].update(L=90.0, z2=0.0, err_id_rel=0.05)
            if strat in ("D1", "D2"):
                fits[0].update(L_orig_start=100.0, label_orig_start="small_decrease")
            rec["fits"] = fits
            rec["seconds"] = 1.0
            fh.write(json.dumps(rec) + "\n")
    out = io.StringIO()
    argv = sys.argv
    sys.argv = ["start_div_report.py", "--out", d]
    try:
        with contextlib.redirect_stdout(out):
            SR.main()
    finally:
        sys.argv = argv
    lines = out.getvalue().splitlines()
    row_of = lambda st: next(l for l in lines if l.startswith(f"| {st} | ") and "class" not in l)  # noqa: E731
    b, d2 = row_of("B").split(" | "), row_of("D2").split(" | ")
    check("report probe: contradicted marginal B improvements repair nothing", b[2].startswith("0 "), row_of("B"))
    check("report probe: an ambiguous harmful candidate between the readings counts as possible harm (H >= 2: Harmful)",
          b[-1].strip(" |").startswith("Harmful"), row_of("B"))
    check("report probe: D2 classified Partial over 18 T rows (R 6, S 4)", d2[2].startswith("6 ") and d2[5] == "4"
          and "Partial" in d2[-1], row_of("D2"))
    check("report probe: the row with inconsistent L_o is unresolved", any("Rows whose tasks disagree" in l and l.rstrip().endswith("1")
                                                                            for l in lines) and "unresolved" in out.getvalue())


def smoke(info, rows):
    """Real tasks on one C2 row: C (continuation), H (mu path), G part 0; checks record fields and L_o."""
    k = next(tuple(c[1:]) for c in info["cases"] if c[0].startswith("C2"))
    row = info["rows"][json.dumps(list(k))]
    for strat, part in (("C", 0), ("H", 0), ("G", 0)):
        r = S.run_task(k + (strat, part, row, info["plan_id"]))
        f = r["fits"]
        check(f"smoke {strat}: record complete, L_o reproduces the grid record",
              r["L_o"] == row["L_rec"] and len(f) == (4 if strat == "G" else 1)
              and all(np.isfinite(x["L"]) and x["n_exec"] > 0 for x in f),
              f"L_o {r['L_o']!r} vs {row['L_rec']!r}; L {[round(x['L'], 9) for x in f]}; seconds {r['seconds']}")
        if strat == "C":
            check("smoke C: 10 stages, H' 1..10", [x["Hp"] for x in f[0]["stages"]] == list(range(1, 11)))
        if strat == "H":
            check("smoke H: mu path ends at 1e-6", [x["mu"] for x in f[0]["stages"]] == list(S.MU_PATH))
        print(json.dumps({kk: v for kk, v in r.items() if kk != "fits"}))
        print(json.dumps([{kk: v for kk, v in x.items() if kk not in ("theta", "stages")} for x in f]))
    exact_check(info)


def exact_check(info):
    """The exact loss at every case row's original point: agreement with the executor, and how often it is None."""
    n_none, worst = 0, 0.0
    for c in info["cases"]:
        k = tuple(c[1:])
        row = info["rows"][json.dumps(list(k))]
        inst, cfg, sched, ep, xs, noise, w = window_of(k)
        sigma = k[4] * float(np.median(inst.capacity))
        a_obs = [ep.actions[k[3] + j] + sigma * noise[k[3] + j] for j in range(G.HP)]
        win = Window(w["steps"], w["Es"], a_obs, w["persistence"], G.MU)
        th = np.asarray(row["theta_hat"])
        Lx, L = S.exact_L(win, th), win.evaluate(th).L
        if Lx is None:
            n_none += 1
        else:
            worst = max(worst, abs(Lx - L) / (1 + L))
    check("exact loss at the 36 original points: undefined at <= 8, and where defined within the witness tolerance of "
          "the executor's (reference run: 7 undefined, worst 0.67 tolerance)", n_none <= 8 and worst <= G.GAP_TOL,
          f"{n_none} undefined, worst gap {worst:.2e} x (1 + L)")
    print(f"NOTE exact loss undefined at {n_none} of {len(info['cases'])} original points; where defined, worst gap to "
          f"the executor {worst:.2e} x (1 + L). Per-row detail: results/start-div/exactdiag.txt")


def main():
    rows = S.grid_rows()
    info = plan_checks(rows)
    tkey = tuple(info["pilot"][0])
    draw_checks(tkey, rows)
    stage0_identity(tkey, rows)
    carry_checks()
    last_stage_checks(tkey)
    d2_rule_checks()
    validation_checks()
    report_probe(info)
    if "--smoke" in sys.argv:
        smoke(info, rows)
    elif "--exact" in sys.argv:
        exact_check(info)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
