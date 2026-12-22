"""Test the connected-region report on synthetic grids with hand-computed results.

    python experiments/connected_report_fixtures.py

Every expected number is computed by hand in the fixture (counts of windows), never by the report's own functions.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import connected_report as CR  # noqa: E402

FAMS = ("constant", "step", "event_response")
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""), flush=True)


def near(a, b, tol=1e-9):
    return a is not None and abs(a - b) <= tol


def write_cell(G, arm, kappa, R, seeds, spec, anchors=20, excluded=(), tweak=None):
    """spec(seed, fam, t) -> dict(exact=bool, full=bool, relax=None | (both_exact, relaxed_full)).
    Adds decoys: Hp = 1 windows and a bands-mode episode with the opposite outcome, which the report must ignore."""
    d = os.path.join(G, arm, f"k{kappa}", f"12-{R}")
    os.makedirs(d, exist_ok=True)
    du = 3 * R
    eps, rels = [], []
    for s in seeds:
        for f in FAMS:
            info = {} if arm == "random" else dict(arm=arm, n_candidates=5)
            base = dict(seed=s, family=f, mode="tracking", config="H3b1", nodes=12, regions=R, nested=False,
                        regime=dict(rho=0.01, kappa=kappa), partition=dict(info=info), excluded=False)
            wins, rw = [], []
            for t in range(anchors):
                p = spec(s, f, t)
                wins.append(dict(t=t, Hp=10, exact_kind="exact" if p["exact"] else "lower_bound", d_exact=du if p["full"] else du - 1))
                wins.append(dict(t=t, Hp=1, exact_kind="exact", d_exact=du if not p["full"] else du - 1))  # decoy
                if p.get("relax") is not None:
                    both, rfull = p["relax"]
                    rw.append(dict(t=t, Hp=10, d_relaxed=du if rfull else du - 1, kind_relaxed="exact" if both else "lower_bound",
                                   d_orig=du if p["full"] else du - 1, kind_orig="exact" if p["exact"] else "lower_bound"))
            eps.append(dict(episode=dict(base), steps=[dict(node_bound_exec=True)], windows=wins))
            eps.append(dict(episode=dict(base, mode="bands"), steps=[], windows=[dict(t=0, Hp=10, exact_kind="exact", d_exact=du - 1)]))
            if rw:
                rels.append(dict(episode=dict(seed=s, family=f, mode="tracking", config="H3b1", nodes=12, regions=R, nested=False,
                                              regime=dict(kappa=kappa, partition=arm), partition=arm), windows=rw))  # real relax format: partition is a string
    if tweak:
        tweak(eps, rels)
    for name, rows in (("episodes", eps), ("relax", rels)):
        with open(os.path.join(d, name + ".jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    if excluded:
        with open(os.path.join(d, "excluded.jsonl"), "w") as fh:
            for s in excluded:
                fh.write(json.dumps(dict(episode=dict(seed=s, family="step", mode="tracking", regions=R, excluded=True,
                                                      partition=dict(info=dict(arm=arm, n_candidates=0))))) + "\n")


def frac(k):
    """spec helper: the first k of the 60 windows of a seed (family-major, anchor-minor) are True."""
    return lambda s, f, t: FAMS.index(f) * 20 + t < k


def grid(tmp, name):
    G = os.path.join(tmp, name)
    os.makedirs(G)
    return G


def run(G, anchors=20):
    cells, problems = CR.analyse_grid(G, anchors)
    return cells, problems


def pick(cells, arm="connected", R=6, kappa=0.0):
    return next(c for c in cells if c["arm"] == arm and c["R"] == R and c["kappa"] == kappa)


S16 = list(range(100, 116))


def simple(tmp, name, r_full, c_full, x_full, seeds=S16, R=6, c_seeds=None, arm="connected", kappa=0.0):
    """R / C full on the first r_full / c_full windows of every seed; C's relaxed run full on the first x_full."""
    G = grid(tmp, name)
    rf, cf, xf = frac(r_full), frac(c_full), frac(x_full)
    write_cell(G, "random", kappa, R, seeds, lambda s, f, t: dict(exact=True, full=rf(s, f, t)))
    write_cell(G, arm, kappa, R, c_seeds or seeds,
               lambda s, f, t: dict(exact=True, full=cf(s, f, t), relax=(True, xf(s, f, t))))
    return G


def main():
    tmp = tempfile.mkdtemp(prefix="connrep-")

    # 1 survives: D = 0, F = 40/60 - 20/60
    G = simple(tmp, "survive", 40, 40, 20)
    cells, pr = run(G)
    c = pick(cells)
    m = c["cmp"]
    check("1 equal shares, relaxed lower: D 0, F 1/3, survives, no problems",
          near(m["D"], 0) and near(m["F"], 40 / 60 - 20 / 60) and near(m["R"], 40 / 60) and near(m["X"], 20 / 60)
          and c["reading"] == "survives" and not pr and m["n_pairs"] == 16 and near(m["coverage"], 1.0),
          f"{c['reading']} D {m['D']} F {m['F']} problems {pr}")

    # 2 kill by F
    G = simple(tmp, "killF", 40, 40, 40)
    c = pick(run(G)[0])
    check("2 relaxed = original (F 0) -> kill", c["reading"] == "kill" and near(c["cmp"]["F"], 0), f"{c['reading']} {c['why']}")

    # 3 kill by C < R/2 (F fine)
    G = simple(tmp, "killHalf", 48, 20, 0)
    c = pick(run(G)[0])
    check("3 C 20/60 < R/2 = 24/60 with F 1/3 -> kill", c["reading"] == "kill" and near(c["cmp"]["F"], 20 / 60), f"{c['reading']} {c['why']}")

    # 4 weakens: D = -10/60 = -0.167, C >= R/2, F ok
    G = simple(tmp, "weak", 42, 32, 10)
    c = pick(run(G)[0])
    check("4 D -10/60 with C >= R/2, F 22/60 -> weakens", c["reading"] == "weakens" and near(c["cmp"]["D"], -10 / 60), f"{c['reading']} {c['why']}")

    # 5 boundary: D exactly -0.10 survives
    G = simple(tmp, "edge", 40, 34, 10)
    c = pick(run(G)[0])
    check("5 D exactly -0.10 (34/60 vs 40/60) survives", c["reading"] == "survives" and near(c["cmp"]["D"], -0.10), f"{c['reading']} D {c['cmp']['D']!r}")

    # 6 leave-one-out: 15 seeds at -7/60, one at +30/60; D = -75/960 fine, dropping the positive seed gives -7/60
    G = grid(tmp, "loo")
    pos = S16[0]
    rr = lambda s, f, t: (FAMS.index(f) * 20 + t) < (20 if s == pos else 40)  # noqa: E731
    cc = lambda s, f, t: (FAMS.index(f) * 20 + t) < (50 if s == pos else 33)  # noqa: E731
    write_cell(G, "random", 0.0, 6, S16, lambda s, f, t: dict(exact=True, full=rr(s, f, t)))
    write_cell(G, "connected", 0.0, 6, S16, lambda s, f, t: dict(exact=True, full=cc(s, f, t), relax=(True, False)))
    c = pick(run(G)[0])
    m = c["cmp"]
    check("6 mean D >= -0.10 but one seed carries it: leave-one-out -7/60 -> weakens",
          near(m["D"], (15 * (-7 / 60) + 30 / 60) / 16) and near(m["loo_min"], -7 / 60) and c["reading"] == "weakens",
          f"{c['reading']} D {m['D']:.4f} loo {m['loo_min']:.4f} {c['why']}")

    # 7 matching: windows exact in only one arm are dropped; coverage counts them
    G = grid(tmp, "match")
    # R exact everywhere, full on first 40; C exact on first 30 windows only (all full there), relaxed full on first 10
    write_cell(G, "random", 0.0, 6, S16, lambda s, f, t: dict(exact=True, full=frac(40)(s, f, t)))
    write_cell(G, "connected", 0.0, 6, S16,
               lambda s, f, t: dict(exact=frac(30)(s, f, t), full=True, relax=(True, frac(10)(s, f, t))))
    m = pick(run(G)[0])["cmp"]
    # matched = first 30 windows per seed; R full on all 30, C full on all 30
    check("7 matching on windows exact in both arms: 30 of 60 per seed, D 0, coverage 0.5",
          m["n_matched"] == 16 * 30 and near(m["R"], 1.0) and near(m["A"], 1.0) and near(m["D"], 0) and near(m["coverage"], 0.5)
          and near(m["F"], 1 - 10 / 30), f"matched {m['n_matched']} coverage {m['coverage']} F {m['F']}")
    r = pick(run(G)[0])
    check("7b coverage 0.5 < 0.70 -> inconclusive", r["reading"] == "inconclusive" and "coverage" in r["why"], r["why"])

    # 8 per-seed equal weighting: seed A has 3 matched windows (C full, R not), seed B has 60 (neither full)
    G = grid(tmp, "weight")
    A, B = 100, 101
    write_cell(G, "random", 0.0, 6, [A, B], lambda s, f, t: dict(exact=True, full=False))
    write_cell(G, "connected", 0.0, 6, [A, B],
               lambda s, f, t: dict(exact=(s == B) or (f == "step" and t < 3), full=(s == A), relax=(True, False)))
    m = pick(run(G)[0])["cmp"]
    check("8 equal weight per seed (3 windows count as much as 60): D = (1 + 0) / 2",
          near(m["D"], 0.5) and near(m["diffs"][A], 1.0) and near(m["diffs"][B], 0.0) and m["n_matched"] == 63, f"D {m['D']} {m['diffs']}")

    # 9 relaxed-exact requirement affects F only
    G = grid(tmp, "relaxmatch")
    write_cell(G, "random", 0.0, 6, S16, lambda s, f, t: dict(exact=True, full=frac(40)(s, f, t)))
    # C full on first 40; relaxed-exact only on first 30 windows with relaxed full on first 15
    write_cell(G, "connected", 0.0, 6, S16,
               lambda s, f, t: dict(exact=True, full=frac(40)(s, f, t), relax=(frac(30)(s, f, t), frac(15)(s, f, t))))
    m = pick(run(G)[0])["cmp"]
    check("9 windows without an exact relaxed run leave F, not D: D over 60 windows, F over 30 (30/30 - 15/30)",
          near(m["D"], 0) and m["n_matched"] == 16 * 60 and m["n_matched_relax"] == 16 * 30 and near(m["F"], 1 - 15 / 30),
          f"F {m['F']} n_relax {m['n_matched_relax']}")

    # 10 exclusions: 18 seeds, C excludes two; pairs and admissible
    G = grid(tmp, "excl")
    seeds18 = list(range(100, 118))
    write_cell(G, "random", 0.0, 6, seeds18, lambda s, f, t: dict(exact=True, full=frac(40)(s, f, t)))
    write_cell(G, "connected", 0.0, 6, seeds18[2:], lambda s, f, t: dict(exact=True, full=frac(40)(s, f, t), relax=(True, frac(20)(s, f, t))),
               excluded=[100, 101])
    c = pick(run(G)[0])
    m = c["cmp"]
    check("10 two excluded networks leave the pairs; R on all 18 kept in the summary; coverage over retained seeds",
          m["excluded"] == [100, 101] and m["n_pairs"] == 16 and len(m["admissible"]) == 16 and m["R_all_n"] == 18
          and near(m["coverage"], 1.0) and c["reading"] == "survives", f"{m['n_pairs']} {m['excluded']} {c['reading']}")

    # 11 fewer than 12 pairs / R base too low -> inconclusive
    G = simple(tmp, "few", 40, 40, 20, seeds=S16[:11])
    r = pick(run(G)[0])
    check("11 eleven pairs -> inconclusive", r["reading"] == "inconclusive" and "pairs" in r["why"], r["why"])
    G = simple(tmp, "lowbase", 15, 15, 0)
    r = pick(run(G)[0])
    check("11b R share 0.25 < 0.30 -> inconclusive (before the kill rule)", r["reading"] == "inconclusive" and "R share" in r["why"], r["why"])

    # 12 kappa != 0 is described only
    G = simple(tmp, "kappa", 40, 10, 0, kappa=0.003)
    r = pick(run(G)[0], kappa=0.003)
    check("12 kappa 3e-3 gets no reading", r["reading"] == "described only", r["reading"])

    # 13 C+O compared against R on its own subset; C absent from the grid
    G = simple(tmp, "co", 40, 40, 20, R=4, arm="connected_outlet", c_seeds=S16[:12])
    r = pick(run(G)[0], arm="connected_outlet", R=4)
    check("13 C+O on its 12 matched networks, read by the same rules",
          r["cmp"]["n_pairs"] == 12 and r["reading"] == "survives" and len(r["cmp"]["admissible"]) == 12, f"{r['cmp']['n_pairs']} {r['reading']}")

    # 14 integrity problems are reported, exit status 1
    def bad(tweak, sub):
        G = grid(tmp, "bad_" + sub)
        write_cell(G, "random", 0.0, 6, S16, lambda s, f, t: dict(exact=True, full=frac(40)(s, f, t)))
        write_cell(G, "connected", 0.0, 6, S16, lambda s, f, t: dict(exact=True, full=frac(40)(s, f, t), relax=(True, frac(20)(s, f, t))),
                   tweak=tweak)
        return run(G)[1]

    def t_arm(eps, rels):
        eps[0]["episode"]["partition"]["info"]["arm"] = "random"

    def t_dup(eps, rels):
        eps[0]["windows"].append(dict(eps[0]["windows"][0]))

    def t_kappa(eps, rels):
        eps[0]["episode"]["regime"]["kappa"] = 0.003

    def t_rel(eps, rels):
        rels[0]["windows"][0]["d_orig"] = 17

    def t_exc(eps, rels):
        eps[0]["episode"]["excluded"] = True

    def t_regions(eps, rels):
        eps[0]["episode"]["regions"] = 4

    for fn, key in ((t_arm, "arm"), (t_dup, "duplicate window"), (t_kappa, "kappa"), (t_rel, "disagrees"), (t_exc, "excluded record"),
                    (t_regions, "regions")):
        p = bad(fn, key.split()[0])
        check(f"14 integrity: {key} is flagged", any(key in x for x in p), f"{p[:2]}")
    # the same arm mismatch in a random directory (random episode carrying a connected arm)
    G = grid(tmp, "bad_randarm")
    write_cell(G, "random", 0.0, 6, S16[:2], lambda s, f, t: dict(exact=True, full=True),
               tweak=lambda e, r: e[0]["episode"]["partition"]["info"].update(arm="connected"))
    write_cell(G, "connected", 0.0, 6, S16[:2], lambda s, f, t: dict(exact=True, full=True, relax=(True, False)))
    p = run(G)[1]
    check("14b integrity: a random directory holding a connected-arm episode is flagged", any("arm" in x for x in p), f"{p[:2]}")

    p = bad(lambda e, r: r[0]["episode"].__setitem__("partition", "random"), "relaxarm")
    check("14c a relax record whose partition string names another arm is flagged", any("relax record seed" in x and "arm" in x for x in p), f"{p[:2]}")

    # 16 CLI: report written, exit 0 clean / 1 with problems
    G = simple(tmp, "cli", 40, 40, 20)
    r = subprocess.run([sys.executable, os.path.join(_HERE, "connected_report.py"), "--grid", G, "--anchors", "20"], capture_output=True, text=True)
    txt = open(os.path.join(G, "connected_report.md")).read() if os.path.exists(os.path.join(G, "connected_report.md")) else ""
    ok_json = os.path.exists(os.path.join(G, "connected_report.json"))
    check("16 CLI writes report.md and json, exit 0 on a clean grid", r.returncode == 0 and "survives" in txt and ok_json, r.stderr[-200:])
    G = os.path.join(tmp, "bad_arm")
    r = subprocess.run([sys.executable, os.path.join(_HERE, "connected_report.py"), "--grid", G, "--anchors", "20"], capture_output=True, text=True)
    check("16b CLI exits 1 when the grid has integrity problems", r.returncode == 1 and "directory says" in open(os.path.join(G, "connected_report.md")).read())
    G = grid(tmp, "empty")
    r = subprocess.run([sys.executable, os.path.join(_HERE, "connected_report.py"), "--grid", G], capture_output=True, text=True)
    check("16c an empty grid exits 1 with 'no cells found'", r.returncode == 1 and "no cells found" in open(os.path.join(G, "connected_report.md")).read())


    # 17 planned families are fixed at three: a family missing from both arms lowers coverage to 2/3
    G = grid(tmp, "fam")
    two = lambda s, f, t: dict(exact=True, full=True, relax=(True, False))  # noqa: E731
    G2 = G
    for arm in ("random", "connected"):
        write_cell(G2, arm, 0.0, 6, S16, two, tweak=lambda e, r: [e.__setitem__(slice(None), [x for x in e if x["episode"]["family"] != "event_response"]),
                                                                   r.__setitem__(slice(None), [x for x in r if x["episode"]["family"] != "event_response"])])
    r = pick(run(G2)[0])
    check("17 a family missing from both arms: coverage 2/3, inconclusive", near(r["cmp"]["coverage"], 2 / 3) and r["reading"] == "inconclusive", f"{r['cmp']['coverage']} {r['reading']}")

    # 18 half-baseline kill does not need F
    G = grid(tmp, "killnoF")
    write_cell(G, "random", 0.0, 6, S16, lambda s, f, t: dict(exact=True, full=True))
    write_cell(G, "connected", 0.0, 6, S16, lambda s, f, t: dict(exact=True, full=False))
    r = pick(run(G)[0])
    check("18 R 1.0, C 0, no relaxed windows: kill on the half-baseline rule, F undefined", r["reading"] == "kill" and r["cmp"]["F"] is None, f"{r['reading']} {r['why']}")
    G = grid(tmp, "noF")
    write_cell(G, "random", 0.0, 6, S16, lambda s, f, t: dict(exact=True, full=True))
    write_cell(G, "connected", 0.0, 6, S16, lambda s, f, t: dict(exact=True, full=True))
    r = pick(run(G)[0])
    check("18b C = R but no relaxed windows: inconclusive (F undefined, no half-baseline kill)", r["reading"] == "inconclusive", f"{r['reading']} {r['why']}")

    # 19 baseline gate comes before the kill rule (R 0.20, C 0 would kill by R/2)
    G = simple(tmp, "baseprec", 12, 0, 0)
    r = pick(run(G)[0])
    check("19 R 0.20 and C 0 (kill candidate) is inconclusive: the baseline gate comes first", r["reading"] == "inconclusive" and "R share" in r["why"], r["why"])

    # 20 exact boundaries: R = 30/60, C = 15/60 = R/2, X = 9/60, so F = 0.10 on M2.
    G = simple(tmp, "edges", 30, 15, 9)
    r = pick(run(G)[0])
    check("20 C exactly R/2 and F exactly 0.10 do not kill; D -0.25 -> weakens",
          r["reading"] == "weakens" and near(r["cmp"]["F"], 0.10) and near(r["cmp"]["A"], 0.25), f"{r['reading']} F {r['cmp']['F']!r} {r['why']}")
    G = simple(tmp, "edges2", 18, 18, 0)  # R exactly 0.30
    r = pick(run(G)[0])
    check("20b R exactly 0.30 passes the baseline gate", r["reading"] != "inconclusive", f"{r['reading']} {r['why']}")

    # 21 F is shown against the arm share on the F windows (fixture 9 numbers)
    G = grid(tmp, "fshown")
    write_cell(G, "random", 0.0, 6, S16, lambda s, f, t: dict(exact=True, full=frac(40)(s, f, t)))
    write_cell(G, "connected", 0.0, 6, S16, lambda s, f, t: dict(exact=True, full=frac(40)(s, f, t), relax=(frac(30)(s, f, t), frac(15)(s, f, t))))
    m = pick(run(G)[0])["cmp"]
    check("21 arm share on the F windows (30/30) is carried beside X (15/30) and F (0.5)",
          near(m["A_on_M2"], 1.0) and near(m["X"], 0.5) and near(m["F"], m["A_on_M2"] - m["X"]) and near(m["A"], 40 / 60))

    # 22 integrity: d values, lower-bound-first duplicates, relax metadata, anchors out of range
    # last window of the third relax record (event_response, anchor 19): both d values are non-full (17 against 16)
    p = bad(lambda e, r: r[2]["windows"][-1].__setitem__("d_orig", 16), "dval")
    check("22 a non-full d_orig that differs from the episode's d_exact is flagged", any("disagrees" in x for x in p), f"{p[:2]}")

    def t_lb_dup(eps, rels):
        w = dict(eps[0]["windows"][0])
        w["exact_kind"] = "lower_bound"
        eps[0]["windows"].insert(0, w)
        eps[0]["windows"].insert(1, dict(w))
    p = bad(t_lb_dup, "lbdup")
    check("22b a duplicated inexact window is flagged", any("duplicate window" in x for x in p), f"{p[:2]}")

    def t_relaxmeta(eps, rels):
        rels[0]["episode"]["regions"] = 4
        rels[1]["episode"]["regime"]["kappa"] = 0.003
    p = bad(t_relaxmeta, "relaxmeta")
    check("22c a relax record with wrong regions or kappa is flagged", sum("relax record seed" in x for x in p) >= 2, f"{p[:3]}")

    G = simple(tmp, "anch", 40, 40, 20)
    cells, p = CR.analyse_grid(G, 19)
    check("22d windows beyond the planned anchors are flagged", any("anchor outside" in x for x in p), f"{p[:1]}")
    r = subprocess.run([sys.executable, os.path.join(_HERE, "connected_report.py"), "--grid", G, "--anchors", "0"], capture_output=True, text=True)
    check("22e --anchors 0 is refused cleanly (argparse error, no traceback)", r.returncode == 2 and "Traceback" not in r.stderr, r.stderr[-120:])

    # 23 render: half-integer median d kept; CLI integrity output names the problem; seed list adds a planned seed
    G = simple(tmp, "median", 30, 30, 10)
    subprocess.run([sys.executable, os.path.join(_HERE, "connected_report.py"), "--grid", G, "--anchors", "20"], capture_output=True, text=True)
    txt = open(os.path.join(G, "connected_report.md")).read()
    check("23 the report prints the median d with one decimal (17.5, not 18)", "17.5 / 17.5" in txt, [l for l in txt.splitlines() if "17." in l or "18" in l][:1])
    G = simple(tmp, "roster", 40, 40, 20, seeds=S16[:15])
    cells, _p = CR.analyse_grid(G, 20, extra_seeds=[115])
    m = pick(cells)["cmp"]
    check("23b a planned seed with no records counts in the denominator (15 of 16)", m["n_planned"] == 16 * 3 * 20 and near(m["coverage"], 15 / 16), f"{m['n_planned']} {m['coverage']}")
    G = os.path.join(tmp, "bad_arm")
    txt = open(os.path.join(G, "connected_report.md")).read()
    check("23c the integrity section of a failing report names the problem", "directory says" in txt.split("## Integrity")[1])

    n = sum(ok for _, ok in RESULTS)
    print(f"\n{n}/{len(RESULTS)} checks pass")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
