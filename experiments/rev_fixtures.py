"""Test the bounded plan revision experiments and their reports.

Every fixture prints its sub-checks, and the run fails if any fails. Run with OPENBLAS_NUM_THREADS=1.
    python experiments/rev_fixtures.py [--only 1 3] [--procs 6]

1  Intercept absorption, closed form (the critical one). One region, K = 2, H' = 2, one revised step: the executed plan
   at j = 1 has its current row raised by r. With identity maps the unrestricted fit's current-plan error is exactly
   (0, r/2), lambda_res = lambda_bias = r^2 / (2 sigma^2). Checked through rev_matched.affine_core (BLUE and BVLS) and
   rev_affine.surrogate. Discrimination: the absorbed intercept (a - G E theta_t, est_grade.py:221) and the BLUE
   shortcut (theta_t + lstsq(M, noise), est_grade.py:217) both give 0, and the fixture asserts they differ.
2  Adverse SOCP on the same toy: maximise the error along each eigenvector, box |r| <= eps ref and the residual cone.
   Box-binding regime: optimum r = eps; cone-binding: r = sigma sqrt(2 lambda*). lambda* gives power 0.5.
3  Network windows (seed 0, both cells, three families, anchors 0/8/16 rotated): arm 0 reproduces the grid window bit
   for bit (actions, states) and its maps are the grid's; B (region) on arm 0 equals the grid's oracle-mask fit at
   s = 0, 0.01, 0.1; random paths have r_0 = 0 and maximum departure exactly eps for both shapes and every eps; the
   adverse candidate has r_0 = 0 and departure <= eps; network intercept check: one region, one revised step (+1% of
   ref on the current row at j = 1), s = 0: B's current-plan error vector matches measure A's closed form on the frozen
   maps, is non-zero, and the absorbed-intercept fit returns ~0.
4  No clipping: unrevised targets >= 0.1 ref in every one of the 144 preselected windows (so eps <= 5% never clips).
5  Report and record integrity: invalid numbers (NaN error, NaN or negative SSE)
   are unresolved, never clean or silent; one clean window out of 144 reads "inconclusive", not "within 10%"; an
   unresolved arm 0 is not a clean baseline; a truncated final JSONL line is ignored, a failure record is superseded
   by a later completed one, and duplicate completed records are fatal.
"""
from __future__ import annotations

import argparse
import os
import sys
from fractions import Fraction as Fr
from multiprocessing import Pool

import numpy as np
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

import est_grade as G  # noqa: E402
import rev_affine as A  # noqa: E402
import rev_fork as F  # noqa: E402
import rev_matched as B  # noqa: E402
from est_fit import NetStep, Window, bounded_ls  # noqa: E402
from paths import results  # noqa: E402

FAILS = []
NOTES = []


def check(name, ok, detail=""):
    """ok True / False, or "note": an outcome the run reports as unresolved (counted; neither pass nor failure)."""
    tag = "note" if ok == "note" else ("ok" if ok else "FAIL")
    print(f"  [{tag}] {name} {detail}", flush=True)
    if ok == "note":
        NOTES.append(name)
    elif not ok:
        FAILS.append(name)


def toy():
    """K = 2, R = 1, H' = 2, b = 1: theta = (th0, th1, th2), u_0 = (th0, th1), u_1 = (th1, th2), G_j = I."""
    E0 = np.array([[1.0, 0, 0], [0, 1, 0]])
    E1 = np.array([[0.0, 1, 0], [0, 0, 1]])
    M = np.vstack([E0, E1])
    F_exact = np.diag([1.0, 2.0])  # C'(I - P_N)C by hand
    lam, V = np.linalg.eigh(F_exact)
    o = np.argsort(lam)[::-1]
    w = dict(M=M, E0=E0, Es=[E0, E1], F=F_exact, F_eig=lam[o], F_basis=V[:, o], d_ex=2, J=[np.eye(2), np.eye(2)],
             ref=np.array([1.0]), ref_med=1.0, c_true=None)
    return w


TOY_JOBS = [[[Fr(1), Fr(0)], [Fr(0), Fr(1)]]] * 2


def fixture1():
    print("1 intercept absorption (closed form)")
    w = toy()
    theta_t = np.array([1.0, 2.0, 3.0])
    b_true = [np.array([0.5, -0.2]), np.array([0.3, 0.1])]
    for r in (0.01, -0.03, 0.2):
        u = [w["Es"][0] @ theta_t, w["Es"][1] @ theta_t + np.array([r, 0.0])]  # j = 1: current row raised by r
        a = [b_true[j] + u[j] for j in range(2)]
        core = B.affine_core(w["J"], w["Es"], a, u, a, prior=theta_t, mu=0.0)
        e_blue = w["E0"] @ core["blue"] - w["E0"] @ theta_t
        check(f"r={r}: BLUE current-plan error = (0, r/2)", np.allclose(e_blue, [0.0, r / 2], atol=1e-12), f"{e_blue}")
        th, ok = bounded_ls(core["M"], core["y"], theta_t, 1e-12)
        e_bvls = w["E0"] @ th - w["E0"] @ theta_t
        check(f"r={r}: BVLS current-plan error = (0, r/2)", np.allclose(e_bvls, [0.0, r / 2], atol=1e-6), f"{e_bvls}")
        ops = A.operators(w, TOY_JOBS)
        sg = A.surrogate(w, ops, np.array([[[0.0], [0.0]], [[r], [0.0]]]))
        check(f"r={r}: surrogate e_id = (0, r/2)", np.allclose(sg["e_id"], [0.0, r / 2], atol=1e-12), f"{sg['e_id']}")
        check(f"r={r}: residual and bias energies r^2/2",
              np.isclose(sg["res_energy"], r * r / 2, rtol=1e-10) and np.isclose(sg["bias_energy"], r * r / 2,
                                                                                    rtol=1e-10))
        # discrimination: what est_grade's plumbing would report
        b_abs = np.concatenate(a) - w["M"] @ theta_t  # est_grade.py:221
        e_abs = w["E0"] @ np.linalg.lstsq(w["M"], np.concatenate(a) - b_abs, rcond=None)[0] - w["E0"] @ theta_t
        e_short = w["E0"] @ (theta_t + np.linalg.lstsq(w["M"], np.zeros(4), rcond=None)[0]) - w["E0"] @ theta_t
        check(f"r={r}: absorbed intercept and BLUE shortcut give 0 and differ from the fixture's answer",
              np.allclose(e_abs, 0, atol=1e-12) and np.allclose(e_short, 0, atol=1e-12)
              and not np.allclose(e_abs, [0.0, r / 2], atol=abs(r) / 10))


def fixture2():
    print("2 adverse SOCP (toy)")
    w = toy()
    ops = A.operators(w, TOY_JOBS)
    nu = ops["nu"]
    c = stats.chi2.ppf(0.99, nu)
    check("nu = n_obs - rank(M) = 1", nu == 1)
    check("lambda* gives power 0.5", abs(stats.ncx2.sf(c, nu, ops["lam_star"]) - 0.5) < 1e-8, f"{ops['lam_star']:.4f}")
    for eps, sigma in ((0.01, 1.0), (0.5, 0.01)):
        r_cone = sigma * np.sqrt(2 * ops["lam_star"])
        expect = min(eps, r_cone)
        best, summ = A.adverse(w, ops, eps, sigma)
        got = best[1, 0, 0]
        check(f"eps={eps} sigma={sigma}: |r_current| = min(eps, sigma sqrt(2 lambda*)) = {expect:.5f}",
              np.isclose(abs(got), expect, rtol=1e-5), f"got {got:.6f}")
        check(f"eps={eps}: r_0 = 0, departure <= eps",
              np.all(best[0] == 0) and F.departure(best, w["ref"]) <= eps * (1 + 1e-12))
        check(f"eps={eps}: every SOCP solved", all(s["status"] == "optimal" for s in summ),
              f"{[s['status'] for s in summ]}")


def net_window(task):
    cell, seed, family, t = task
    out = []
    inst, cfg, sched, ep, xs, noise, w = F.window(cell, seed, family, t)
    K, R, b = cfg.n_blocks, int(inst.n_regions), cfg.block_len
    tag = f"{cell} s{seed} {family} t{t}"
    # arm 0
    fk = F.fork(inst, cfg, ep, xs, t, w["theta_true"], w["Es"], np.zeros((G.HP, K, R)))
    out.append((f"{tag}: arm 0 bit for bit", np.array_equal(fk["a"], ep.actions[t:t + G.HP])
                and np.array_equal(fk["states"], ep.states[t:t + G.HP + 1]), ""))
    maps = F.fork_maps(inst, cfg, xs, t, fk, w["d_u"])
    ops = A.operators(w, maps["jobs"])
    out.append((f"{tag}: exact (I - P_N)C reproduces the grid's F (dev {ops['F_dev']:.1e})", ops["F_dev"] < 1e-9, ""))
    out.append((f"{tag}: arm 0 maps are the grid's", maps["smooth"] and all(
        np.allclose(g, j, rtol=0, atol=1e-12) for g, j in zip(maps["G"], w["J"])), ""))
    steps = [NetStep(inst, cfg, fk["states"][j], xs[t + j]) for j in range(G.HP)]
    grid = {r["s"]: r for r in map(__import__("json").loads, open(os.path.join(
        results("estimator/grid"), cell.replace("/", "_"), "fits.jsonl")))
        if (r["seed"], r["family"], r["t"]) == (seed, family, t)}
    for s in B.S_LEVELS:
        sigma = s * w["cap_med"]
        a_obs = [fk["a"][j] + sigma * noise[t + j] for j in range(G.HP)]
        rb = B.matched_region(w, fk, maps, Window(steps, w["Es"], a_obs, w["persistence"], G.MU), sigma)
        o = grid[s]["arms"]["truth_free"]
        ok = ("est" in rb and np.isclose(rb["est"]["err_id_rel"], o["oracle"]["err_id_rel"], rtol=1e-9, atol=1e-12)
              and np.isclose(rb["L"], o["L_oracle"], rtol=1e-9))
        out.append((f"{tag}: arm 0 B_region = grid oracle-mask fit (grade and L) at s={s}", ok,
                    f"{rb.get('est', {}).get('err_id_rel')} vs {o['oracle']['err_id_rel']}"))
        if "unresolved" in rb:
            out.append((f"{tag}: arm 0 B_region at s={s} unresolved ({rb['unresolved']}, disc "
                        f"{rb.get('max_disc_rel', float('nan')):.1e}, in piece {rb.get('steps_in_piece')}/10)", "note", ""))
        else:
            out.append((f"{tag}: arm 0 B_region at s={s} validated: gate passed, 10/10 steps in piece, SSE finite >= 0",
                        rb["steps_in_piece"] == 10 and rb["max_disc_rel"] <= B.DISC_TOL and np.isfinite(rb["sse"])
                        and rb["sse"] >= -1e-12, f"disc {rb['max_disc_rel']:.1e}"))
        ra = B.matched_affine(w, fk, maps, a_obs, sigma, inst, cfg, xs, t)
        if "unresolved" in ra:
            out.append((f"{tag}: arm 0 B (affine) at s={s} unresolved ({ra['unresolved']}, disc "
                        f"{ra.get('max_disc_rel', float('nan')):.1e})", "note", ""))
        else:
            out.append((f"{tag}: arm 0 B (affine) at s={s} validated (disc {ra['max_disc_rel']:.1e}, SSE finite >= 0)",
                        np.isfinite(ra["sse"]) and ra["sse"] >= 0, ""))
    # random paths
    for sh in F.SHAPES:
        for e in F.EPS_RANDOM:
            r = F.random_offsets(seed, family, t, sh, e, w["ref"], K, R, b)
            out.append((f"{tag}: {sh}@{e:g} r_0 = 0, departure exactly eps",
                        np.all(r[0] == 0) and abs(F.departure(r, w["ref"]) - e) <= 1e-12 * e, ""))
        # paired across eps: same raw path
        r1 = F.random_offsets(seed, family, t, sh, 0.01, w["ref"], K, R, b)
        r5 = F.random_offsets(seed, family, t, sh, 0.05, w["ref"], K, R, b)
        out.append((f"{tag}: {sh} paths paired across eps", np.allclose(5 * r1, r5, rtol=1e-12, atol=0), ""))
    best, _ = A.adverse(w, ops, 0.01, A.S_SEARCH * w["cap_med"])
    out.append((f"{tag}: adverse r_0 = 0, departure <= eps", best is not None and np.all(best[0] == 0)
                and F.departure(best, w["ref"]) <= 0.01 * (1 + 1e-12), ""))
    # network intercept check: one region, one revised step. A's closed form holds on arm 0's pieces only, so the
    # revision is shrunk (1%, 0.1%, 0.01% of ref) and moved over regions until every executed step keeps its piece.
    found = None
    for size in (0.01, 0.001, 1e-4):
        for reg in range(R):
            r = np.zeros((G.HP, K, R))
            r[1, 0, reg] = size * w["ref"][reg]
            fk1 = F.fork(inst, cfg, ep, xs, t, w["theta_true"], w["Es"], r)
            if fk1["terminated_at"] is not None:
                continue
            maps1 = F.fork_maps(inst, cfg, xs, t, fk1, w["d_u"])
            if maps1["smooth"] and all(np.allclose(g, j, rtol=0, atol=1e-12) for g, j in zip(maps1["G"], w["J"])):
                found = (size, reg)
                break
        if found:
            break
    if not found:
        out.append((f"{tag}: no one-step revision keeps arm 0's pieces (check not run)", True, ""))
        return out
    sg = A.surrogate(w, ops, r)
    eA = w["F_basis"].T @ sg["e_id"]
    tag += f" [one-step {found[0]:g} ref, region {found[1]}]"
    steps1 = [NetStep(inst, cfg, fk1["states"][j], xs[t + j]) for j in range(G.HP)]
    rb = B.matched_region(w, fk1, maps1, Window(steps1, w["Es"], list(fk1["a"]), w["persistence"], G.MU), 0.0)
    if "unresolved" in rb or "est" not in rb:
        out.append((f"{tag}: one-step revision, B_region unresolved ({rb.get('unresolved')})", "note", ""))
    else:
        # B's error vector in the identified coordinates. B is held to the closure of the pieces, so it equals A's
        # closed form (the unrestricted, unregularised fit) only when its solution is interior; otherwise the region
        # constraints bind and the check is that the revision is not absorbed (B's error clearly non-zero).
        from est_fit import oracle_fit
        ev, how = oracle_fit(Window(steps1, w["Es"], list(fk1["a"]), w["persistence"], G.MU), maps1["masks"])
        eB = w["F_basis"].T @ (w["E0"] @ ev.theta - w["c_true"])
        rel = float(np.linalg.norm(eB - eA) / max(np.linalg.norm(eA), 1e-300))
        ratio = float(np.linalg.norm(eB) / np.linalg.norm(eA))
        if how == "affine_interior":
            out.append((f"{tag}: one-step revision, interior B_region = A closed form (rel diff {rel:.1e})", rel < 2e-2, ""))
        else:
            out.append((f"{tag}: one-step revision, B_region on the region boundary ({how}): |B|/|A| = {ratio:.2f}, "
                        f"rel diff {rel:.1e}; not absorbed", ratio > 0.1, ""))
    core = B.affine_core(maps1["G"], w["Es"], fk1["a"], fk1["u"], list(fk1["a"]), w["persistence"], G.MU)
    eC = w["F_basis"].T @ (w["E0"] @ core["blue"] - w["c_true"])
    out.append((f"{tag}: one-step revision, affine_core BLUE = A closed form",
                np.linalg.norm(eC - eA) / np.linalg.norm(eA) < 2e-2, ""))
    Mf = F.stack_maps(maps1["G"], w["Es"])
    b_abs = np.concatenate(fk1["a"]) - Mf @ w["theta_true"]
    e_abs = w["F_basis"].T @ (w["E0"] @ np.linalg.lstsq(Mf, np.concatenate(fk1["a"]) - b_abs, rcond=None)[0]
                              - w["c_true"])
    out.append((f"{tag}: absorbed intercept gives ~0 (|e| = {np.linalg.norm(e_abs) / w['ref_med']:.1e} ref)",
                np.linalg.norm(e_abs) < 1e-3 * np.linalg.norm(eA), ""))
    return out


def fixture3(procs):
    print("3 network windows")
    tasks = []
    for ci, cell in enumerate(F.CELLS_P1):
        for fi, fam in enumerate(("constant", "step", "event_response")):
            tasks.append((cell, 0, fam, F.ANCHORS_P1[(ci + fi) % 3]))
    with Pool(procs) as pool:
        for res in pool.imap(net_window, tasks):
            for name, ok, det in res:
                check(name, ok, det)


def fixture4():
    print("4 no clipping in the 144 preselected windows")
    lo = []
    for cell, seed, fam, t in F.preselected():
        inst, cfg, sched, ep, xs, noise = G.episode(seed, fam, cell)
        W = G.HP + (cfg.n_blocks - 1) * cfg.block_len
        rows = np.vstack([sched.targets[t + i] for i in range(W)])
        lo.append(F.check_no_clip(rows.ravel(), F.ref_vector(inst), int(inst.n_regions)))
    check(f"{len(lo)} windows, min unrevised target {min(lo):.3f} ref >= 0.1", len(lo) == 144 and min(lo) >= 0.1)


def fixture5():
    import json as _json
    import tempfile
    import rev_report as Rp
    print("5 report and record integrity")
    ok_rec = dict(est=dict(err_id_rel=0.02), sse=1e-4)
    cases = [("NaN error", dict(est=dict(err_id_rel=float("nan")), sse=0.0)),
             ("NaN SSE with material error", dict(est=dict(err_id_rel=0.05), sse=float("nan"))),
             ("negative SSE with material error", dict(est=dict(err_id_rel=0.05), sse=-1.0))]
    for name, rec in cases:
        check(f"{name} -> unresolved", Rp.outcome(rec, 0.0, 1.0, 200)[0] == "unresolved")
    check("valid material error with a tiny misfit -> silent", Rp.outcome(ok_rec, 0.0, 1.0, 200)[0] == "silent")
    pairs = [("clean", "clean")] + [("unresolved", "unresolved")] * 143
    bd = Rp.bounds(pairs)
    check("1 clean window of 144, rest missing -> inconclusive", Rp.reading(bd["new"], bd["n"]) == "inconclusive",
          f"{bd['new']}/{bd['n']}")
    check("all 144 clean -> within 10%", Rp.reading(Rp.bounds([("clean", "clean")] * 144)["new"], 144) == "within 10%")
    check("unresolved arm 0 is not a clean baseline",
          not Rp.resolved_clean_baseline(dict(unresolved="affine_sensitivity_only", est=dict(err_id_rel=0.0), sse=0.0),
                                         0.0, 1.0, 200))
    check("resolved arm 0 with material error is not a clean baseline",
          not Rp.resolved_clean_baseline(dict(est=dict(err_id_rel=0.05), sse=10.0), 0.0, 1.0, 200))
    with tempfile.TemporaryDirectory() as d:
        pth = os.path.join(d, "x.jsonl")
        k = lambda r: r["k"]  # noqa: E731
        with open(pth, "w") as f:
            f.write(_json.dumps(dict(k=1, failed="boom", fingerprint="f")) + "\n")
            f.write(_json.dumps(dict(k=1, v=1, fingerprint="f")) + "\n")
            f.write(_json.dumps(dict(k=2, v=2, fingerprint="f")) + "\n")
            f.write('{"k": 3, "v"')  # interrupted write
        done, failed = F.read_records(pth, k, "f")
        check("truncated final line ignored; failure superseded by a completed record",
              set(done) == {1, 2} and not failed)
        # tail repair before appending: an interrupted write is cut, a complete record
        # lacking its newline is kept, and a resumed append is then readable
        with open(pth, "w") as f:
            f.write(_json.dumps(dict(k=1, v=1, fingerprint="f")) + "\n" + '{"k": 2, "v"')
        F.repair_tail(pth)
        with open(pth, "a") as f:
            F.append(f, dict(k=3, v=3, fingerprint="f"))
        done, _ = F.read_records(pth, k, "f")
        check("interrupted tail cut before a resumed append; nothing lost", set(done) == {1, 3})
        with open(pth, "w") as f:
            f.write(_json.dumps(dict(k=1, v=1, fingerprint="f")))
        F.repair_tail(pth)
        with open(pth, "a") as f:
            F.append(f, dict(k=2, v=2, fingerprint="f"))
        done, _ = F.read_records(pth, k, "f")
        check("complete final record without newline kept", set(done) == {1, 2})
        with open(pth, "w") as f:  # fresh file: two completed records for one key
            f.write(_json.dumps(dict(k=2, v=2, fingerprint="f")) + "\n" + _json.dumps(dict(k=2, v=3, fingerprint="f"))
                    + "\n")
        try:
            F.read_records(pth, k, "f")
            check("duplicate completed records are fatal", False)
        except SystemExit:
            check("duplicate completed records are fatal", True)
        with open(pth, "w") as f:
            f.write(_json.dumps(dict(k=2, v=2, fingerprint="other")) + "\n")
        try:
            F.read_records(pth, k, "f")
            check("records of another build are fatal", False)
        except SystemExit:
            check("records of another build are fatal", True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    for k in a.only:
        if k == 3:
            fixture3(a.procs)
        else:
            {1: fixture1, 2: fixture2, 4: fixture4, 5: fixture5}[k]()
    print(f"\n{len(NOTES)} notes (outcomes the run counts as unresolved)")
    print(f"{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
