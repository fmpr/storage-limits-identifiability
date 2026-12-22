"""Recompute the numbers in Tables 2-4, Figure 2 and Section 4 of the paper from the experiment records.

Usage:  python reproduce/paper_numbers.py [RESULTS]        (default: $RHPLAN_RESULTS, else results/)

Reads only stored records (no experiment code), prints each value next to the value printed in the paper, and ends
with the number of mismatches. Table 3 is read from the reports that experiments/connected_report.py and
experiments/outlets_report.py write into results/connected and results/outlets (run them first; see the README).

Conventions, as stated in the paper: a window is complete when every call in it is strictly complementary or
certified inert (method "smooth", exact_kind "exact"); a window identifies the full plan when its exact rank d_exact
equals d_u = 3R; noise-aware means every one of the d_u directions has strength at least cap_median / ref_median
(noise of 1% of the median capacity, standard error at most 1% of the median regional reference total). Shares in
Section 4 are pooled over windows; estimator shares are means of per-network shares; medians pool windows.
Percentages are rounded half up.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import statistics as st
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from scipy.stats import chi2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.abspath(next((a for a in sys.argv[1:] if not a.startswith("-")),
                           os.environ.get("RHPLAN_RESULTS", os.path.join(ROOT, "results"))))
HP = 10
N_WINDOWS = 504  # 8 networks x 3 plan types x 21 start days
MISMATCH = []


def rnd(x, nd=2):
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def pct(x):
    return rnd(100 * x, 0)


def prange(xs, f=pct):
    lo, hi = f(min(xs)), f(max(xs))
    return lo if lo == hi else f"{lo}--{hi}"


def show(label, got, paper):
    ok = got == paper
    if not ok:
        MISMATCH.append(label)
    print(f"  {'ok ' if ok else 'XX '} {label}: {got}   (paper: {paper})")


def episodes(cell, mode="tracking"):
    for line in open(os.path.join(RES, "sweep", cell, "episodes.jsonl")):
        e = json.loads(line)
        if e["episode"]["mode"] == mode:
            yield e


def exact_store(cell):
    f = os.path.join(RES, "sweep", cell, "strength_exact.jsonl")
    out = {}
    if os.path.exists(f):
        for line in open(f):
            r = json.loads(line)
            E = r["episode"]
            out[(E["seed"], E["family"], E["mode"], r["t"], r["Hp"])] = r["strength_exact"]
    return out


def complete(w):
    return w.get("method") == "smooth" and w["exact_kind"] == "exact"


def window_rows(cell, hp=HP):
    """One row per complete window at H' = hp: seed, d_exact, d_u, N(r=1), worst-direction precision ratio."""
    ex = exact_store(cell)
    rows, reduced = [], []
    for e in episodes(cell):
        E = e["episode"]
        du, c = 3 * E["regions"], E["cap_median"] / E["ref_median"]
        for w in e["windows"]:
            if w["Hp"] != hp:
                continue
            if not complete(w):
                reduced.append((E["seed"], w["d_exact"], du))
                continue
            g = w.get("strength")
            if g is None:
                g = ex.get((E["seed"], E["family"], E["mode"], w["t"], w["Hp"]))
            g = None if g is None else np.asarray(g, float)
            n1 = None if g is None else int(np.sum(g >= c))
            snr = None if g is None else (float(g.min() / c) if g.size else 0.0)
            rows.append(dict(seed=E["seed"], d=w["d_exact"], du=du, n1=n1, snr=snr))
    return rows, reduced


def shares(cell):
    rows, reduced = window_rows(cell)
    exact = np.mean([r["d"] == r["du"] for r in rows])
    na_rows = [r for r in rows if r["n1"] is not None]
    na = np.mean([r["n1"] == r["du"] for r in na_rows])
    per = [np.mean([r["n1"] == r["du"] for r in na_rows if r["seed"] == s]) for s in sorted({r["seed"] for r in na_rows})]
    return rows, reduced, exact, na, per


def paired(cell, hp=HP):
    """Limits removed: exact full-plan share before and after, on windows complete in both solves."""
    before, after = [], []
    for line in open(os.path.join(RES, "sweep", cell, "relax.jsonl")):
        r = json.loads(line)
        if r["episode"]["mode"] != "tracking":
            continue
        du = 3 * r["episode"]["regions"]
        for w in r["windows"]:
            if w["Hp"] == hp and w["kind_orig"] == "exact" and w["kind_relaxed"] == "exact":
                before.append(w["d_orig"] == du)
                after.append(w["d_relaxed"] == du)
    return np.mean(before), np.mean(after), len(before)


def binding_rate(cell):
    calls = [bool(s["node_bound_exec"]) for e in episodes(cell) for s in e["steps"]]
    return np.mean(calls)


# ------------------------------------------------------------------ Table 2 and its caption
def table2():
    print("Table 2: full-plan share of complete ten-day windows (rho 0.01, kappa 0, H 3)")
    paper = {"12/6": ("504 of 504", "0.55", "0.53 (0.30--0.70)", "0.55 -> 0.00"),
             "12/4": ("504 of 504", "0.64", "0.62 (0.46--0.75)", "0.65 -> 0.00"),
             "24/12": ("483 of 504", "0.52", "0.46 (0.27--0.75)", "0.53 -> 0.00"),
             "24/8": ("456 of 504", "0.70", "0.67 (0.44--0.82)", "0.73 -> 0.00")}
    cells = {"12/6": "k0.0/12-6", "12/4": "k0.0/12-4", "24/12": "n24/24-12", "24/8": "n24/24-8"}
    for lab, cell in cells.items():
        rows, reduced, exact, na, per = shares(cell)
        b, a, _ = paired(cell)
        got = (f"{len(rows)} of {len(rows) + len(reduced)}", rnd(exact), f"{rnd(na)} ({rnd(min(per))}--{rnd(max(per))})",
               f"{rnd(b)} -> {rnd(a)}")
        for name, g, p in zip(("complete", "exact", "noise-aware", "limits removed"), got, paper[lab]):
            show(f"{lab} {name}", g, p)
    print("Table 2 caption: incomplete 24-node windows, lower bound on d_exact")
    paper = {"24/8": ("32", "16", "70.0", "73.2"), "24/12": (None, "21", "49.4", "53.6")}
    for lab, cell in (("24/8", "n24/24-8"), ("24/12", "n24/24-12")):
        rows, reduced, *_ = shares(cell)
        full_c = sum(r["d"] == r["du"] for r in rows)
        proved = sum(d == du for _, d, du in reduced)
        open_ = len(reduced) - proved
        lo, hi = (full_c + proved) / N_WINDOWS, (full_c + proved + open_) / N_WINDOWS
        if paper[lab][0]:
            show(f"{lab} incomplete windows proved full", str(proved), paper[lab][0])
        show(f"{lab} incomplete windows left open", str(open_), paper[lab][1])
        show(f"{lab} share over all 504, lower bound (%)", rnd(100 * lo, 1), paper[lab][2])
        show(f"{lab} share over all 504, upper bound (%)", rnd(100 * hi, 1), paper[lab][3])


# ------------------------------------------------------------------ Section 4.2-4.3 text
def section4():
    print("Section 4.2: shares across the four Table 2 configurations")
    ex, na, per_all = [], [], []
    for cell in ("k0.0/12-6", "k0.0/12-4", "n24/24-12", "n24/24-8"):
        _, _, e, n, per = shares(cell)
        ex.append(e), na.append(n), per_all.extend(per)
    show("exact share range (%)", prange(ex), "52--70")
    show("noise-aware share range (%)", prange(na), "46--67")
    show("noise-aware network range (%)", prange(per_all), "27--82")
    zero = [np.mean([r["d"] == r["du"] for r in shares(c)[0]]) for c in ("k0.0/12-12", "n24/24-24")]
    show("full-plan share with one node per region (12 and 24 nodes)", f"{rnd(zero[0])}, {rnd(zero[1])}", "0.00, 0.00")
    show("24/24 median identified directions", str(int(st.median(r["d"] for r in shares("n24/24-24")[0]))), "23")

    print("Section 4.2: precision ratio of every identified direction (12 nodes, 4 and 6 regions)")
    r1 = []
    for k in ("k0.0", "k0.0003", "k0.001", "k0.003", "k1.0"):
        for p in ("12-4", "12-6"):
            pos = [r for r in window_rows(f"{k}/{p}")[0] if r["d"] > 0 and r["snr"] is not None]
            r1.append(np.mean([r["snr"] >= 1 for r in pos]))
    show("ratio >= 1, all tested kappa (%)", prange(r1), "91--95")
    for p, paper in (("12-4", "58"), ("12-6", "11")):
        pos = [r for r in window_rows(f"k0.0/{p}")[0] if r["d"] > 0 and r["snr"] is not None]
        show(f"ratio >= 3 at kappa 0, {p.replace('-', '/')} (%)", pct(np.mean([r["snr"] >= 3 for r in pos])), paper)

    print("Section 4.3 and the regimes table (12 nodes, 4 regions)")
    paper = {"k0.0/12-4": ("87", "0.64 / 0.62"), "k0.0003/12-4": ("58", "0.71 / 0.67"),
             "k1.0/12-4": ("1", "0.81 / 0.75"), "rho1.0/12-4": ("85", "0.41 / 0.31"), "rho1.0/12-6": (None, "0.09 / 0.02")}
    for cell, (pb, pf) in paper.items():
        _, _, e, n, _ = shares(cell)
        if pb:
            show(f"{cell} calls with a storage limit active (%)", pct(binding_rate(cell)), pb)
        show(f"{cell} full plan exact / noise-aware", f"{rnd(e)} / {rnd(n)}", pf)
    show("rho 1, calls with a limit active, 4 and 6 regions (%)",
         prange([binding_rate("rho1.0/12-4"), binding_rate("rho1.0/12-6")]), "81--85")
    b, a, _ = paired("k0.0003/12-6")
    show("12/6, kappa 3e-4, limits removed", f"{rnd(b)} -> {rnd(a)}", "0.69 -> 0.72")
    zero_after = [paired(c)[1] for c in ("k0.0/12-6", "k0.0/12-4", "n24/24-12", "n24/24-8")]
    show("paired full-plan share after removing limits, Table 2 cells", rnd(max(zero_after)), "0.00")

    def track(cell):
        return np.mean([e["episode"]["track_rmse_rel"] for e in episodes(cell)])
    ratios = [track(f"k1.0/{p}") / track(f"k0.0/{p}") for p in ("12-4", "12-6")]
    show("kappa 1 tracking error / kappa 0", f"x{rnd(min(ratios), 1)}--{rnd(max(ratios), 1)}", "x1.9--2.9")
    near = [track(f"{k}/{p}") / track(f"k0.0/{p}") for k in ("k0.0003", "k0.001", "k0.003") for p in ("12-4", "12-6")]
    print(f"       (kappa up to 3e-3: tracking error x{rnd(min(near))}--{rnd(max(near))} of baseline; paper: near baseline)")

    rows1 = window_rows("k0.0003/12-4", hp=1)[0]
    rows1b = window_rows("k0.0/12-4", hp=1)[0]
    show("one call, kappa 3e-4: median exact / noise-aware directions",
         f"{st.median(r['d'] for r in rows1):g} / {st.median(r['n1'] for r in rows1):g}", "11 / 4")
    show("one call, kappa 0: median exact / noise-aware directions",
         f"{st.median(r['d'] for r in rows1b):g} / {st.median(r['n1'] for r in rows1b):g}", "5 / 5")
    s1 = st.median(r["snr"] for r in rows1 if r["d"] > 0)
    s10 = st.median(r["snr"] for r in window_rows("k0.0003/12-4")[0] if r["d"] > 0)
    show("kappa 3e-4: weakest-direction precision median, 1 and 10 calls", f"{float(f'{s1:.2g}'):g} and {s10:.2g}",
         "0.0013 and 3.1")


# ------------------------------------------------------------------ Figure 2
def figure2(stored=None):
    print("Figure 2: identified directions against window length (median and quartiles; dashed: limits removed)")
    cells = {"12/12": "k0.0/12-12", "12/6": "k0.0/12-6", "12/4": "k0.0/12-4",
             "24/24": "n24/24-24", "24/12": "n24/24-12", "24/8": "n24/24-8"}
    out = {}
    for lab, c in cells.items():
        d, du = collections.defaultdict(list), None
        for e in episodes(c):
            for w in e["windows"]:
                if w["exact_kind"] == "exact":
                    d[w["Hp"]].append(w["d_exact"])
                    du = 3 * e["episode"]["regions"]
        rel = collections.defaultdict(list)
        fullpair = [0, 0, 0]
        f = os.path.join(RES, "sweep", c, "relax.jsonl")
        if os.path.exists(f):
            for line in open(f):
                r = json.loads(line)
                if r["episode"]["mode"] != "tracking":
                    continue
                for w in r["windows"]:
                    if w["kind_orig"] == "exact" and w["kind_relaxed"] == "exact":
                        rel[w["Hp"]].append(w["d_relaxed"])
                        if w["Hp"] == 10:
                            fullpair[0] += 1
                            fullpair[1] += w["d_orig"] == du
                            fullpair[2] += w["d_relaxed"] == du
        q = lambda v, i: st.quantiles(v, n=4, method="inclusive")[i]  # noqa: E731
        H, RH = sorted(d), sorted(rel)
        out[lab] = dict(du=du, H=H, med=[st.median(d[h]) for h in H], q25=[q(d[h], 0) for h in H],
                        q75=[q(d[h], 2) for h in H], n=[len(d[h]) for h in H], relH=RH,
                        relmed=[st.median(rel[h]) for h in RH], relq25=[q(rel[h], 0) for h in RH] if rel else [],
                        relq75=[q(rel[h], 2) for h in RH] if rel else [], paired=fullpair)
    if stored:
        ref = json.load(open(stored))
        show("figure data identical to the stored figure data", str(out == ref), "True")
    n10 = [out[k]["n"][out[k]["H"].index(10)] for k in ("12/6", "12/4", "24/12", "24/8")]
    show("complete windows per solid series at day 10", prange(n10, str), "456--504")
    rel_ok = all(out[k]["relmed"][i] == out[k]["relq25"][i] == out[k]["relq75"][i] == out[k]["du"] / 3
                 for k in ("12/6", "12/4", "24/12", "24/8") for i in range(len(out[k]["relH"])))
    show("dashed series: quartiles and median equal R at every length", str(rel_ok), "True")
    return out


# ------------------------------------------------------------------ Table 3
def table3():
    print("Table 3: connected regions and outlet reserve (from the regenerated reports)")
    f1, f2 = os.path.join(RES, "connected", "connected_report.json"), os.path.join(RES, "outlets", "outlets_report.json")
    if not (os.path.exists(f1) and os.path.exists(f2)):
        print("  (reports missing: run experiments/connected_report.py and experiments/outlets_report.py first)")
        MISMATCH.append("Table 3 reports missing")
        return
    conn = {(c["arm"], c["R"]): c["cmp"] for c in json.load(open(f1))["cells"] if c["kappa"] == 0.0}
    paper = {("connected", 6): ("-0.073", "-0.092 to -0.034", "0.46"), ("connected", 4): ("-0.047", "-0.057 to -0.012", "0.60"),
             ("connected_outlet", 4): ("-0.002", "-0.017 to +0.009", "0.64")}

    def sg(x, nd=3):
        s = rnd(x, nd)
        return s if s.startswith("-") else "+" + s
    for key, (pd, pl, pf) in paper.items():
        m = conn[key]
        show(f"{key[0]} {key[1]} regions: difference", rnd(m["D"], 3), pd)
        show(f"{key[0]} {key[1]} regions: leave one out", f"{rnd(m['loo_min'], 3)} to {sg(m['loo_max']) if m['loo_max'] > 0 else rnd(m['loo_max'], 3)}", pl)
        show(f"{key[0]} {key[1]} regions: lost, no limits", rnd(m["F"]), pf)
    outl = {(c["arm"], c["R"]): c for c in json.load(open(f2))["cells"]}
    paper = {("connected", 6): ("0.470 / 0.365", "0.78 (0.76)", "holds"), ("connected", 4): ("0.589 / 0.322", "0.55 (0.51)", "inconclusive"),
             ("connected_outlet", 4): ("0.636 / 0.000", "0.00 (0.00)", "outlet floors")}
    names = {"survives": "holds", "inconclusive": "inconclusive", "depends on reachable outlet floors": "outlet floors"}
    for key, (pw, pr, pread) in paper.items():
        c = outl[key]
        m = c["cmp"]
        show(f"reserve {key[0]} {key[1]}: without / with", f"{rnd(m['base'], 3)} / {rnd(m['reserve'], 3)}", pw)
        show(f"reserve {key[0]} {key[1]}: ratio (worst)", f"{rnd(m['Q'])} ({rnd(m['loo_Q_min'])})", pr)
        show(f"reserve {key[0]} {key[1]}: reading", names.get(c["reading"], c["reading"]), pread)
    paper = {("connected", 6): "0.75--0.84", ("connected", 4): "0.47--0.64", ("connected_outlet", 4): "0.00--0.07"}
    for key, pb in paper.items():
        b = outl[key]["cmp"]["bounds"]
        got = "None" if b["Q_lo"] is None or b["Q_hi"] is None else f"{rnd(b['Q_lo'])}--{rnd(b['Q_hi'])}"
        show(f"reserve {key[0]} {key[1]}: all-window bounds of the ratio", got, pb)


# ------------------------------------------------------------------ Table 4
def table4():
    print("Table 4: estimator, matched fit, piece-constrained fit, BLUE (estimator grid)")
    R = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(RES, "estimator", "grid", "*", "fits.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            R[(r["cell"], r["s"])].append(r)
    keys = sorted(R)
    n_windows = len({(r["cell"], r["seed"], r["family"], r["t"]) for v in R.values() for r in v})
    show("graded windows", str(n_windows), "287")
    missing = sum(1 for v in R.values() for r in v if not r["arms"]["truth_free"].get("matched"))
    show("unavailable matched fits (all at noise 10%)",
         f"{missing} ({sorted({r['s'] for v in R.values() for r in v if not r['arms']['truth_free'].get('matched')})})", "5 ([0.1])")

    def arm(r, who):
        return r.get("blue") if who == "blue" else r["arms"]["truth_free"].get(who)

    def netmean(rows, pred):
        by = collections.defaultdict(list)
        for r in rows:
            v = pred(r)
            if v is not None:
                by[r["seed"]].append(v)
        return np.mean([np.mean(v) for v in by.values()])

    def rng(vals):
        return prange(vals)
    cols = ("est", "matched", "oracle", "blue")
    paper = dict(
        median=("1.03--1.34", "0.90--1.03", "0.32--0.85", "0.90--1.04"),
        tail=("8--31", "0--1", "0", "0--1"),
        rec=("69--79", "86--97", "86--96", None),
        recfull=("84--98", "84--98", "84--98", None),
        worse01=("0--6", "0--6", "0--4", None),
        worse10=("44--54", "45--53", "33--47", None))
    for i, who in enumerate(cols):
        pos = [k for k in keys if k[1] > 0]
        meds = [np.median([arm(r, who)["z2"] / r["d_ex"] for r in R[k] if arm(r, who)]) for k in pos]
        show(f"{who}: median z2/d_ex, noise 1% and 10%", prange(meds, lambda x: rnd(x)), paper["median"][i])
        tails = [netmean(R[k], lambda r: None if not arm(r, who) else arm(r, who)["z2"] > chi2.ppf(.99, r["d_ex"])) for k in pos]
        show(f"{who}: z2 above the chi-square 0.99 quantile (%)", rng(tails), paper["tail"][i])
        if who == "blue":
            continue
        zero = [k for k in keys if k[1] == 0]
        rec = [netmean(R[k], lambda r: None if not arm(r, who) else arm(r, who)["err_id_inf_rel"] <= 1e-5) for k in zero]
        show(f"{who}: recovered, no noise (%)", rng(rec), paper["rec"][i])
        recf = [netmean([r for r in R[k] if r["d_ex"] == r["d_u"]],
                        lambda r: None if not arm(r, who) else arm(r, who)["err_id_inf_rel"] <= 1e-5) for k in zero]
        show(f"{who}: recovered, full-plan windows (%)", rng(recf), paper["recfull"][i])

        def worse(r):
            a = arm(r, who)
            return None if not a else a["err_id_rel"] > r["arms"]["truth_free"]["prior_err_rel"]
        show(f"{who}: worse than persistence, noise 0 and 1% (%)",
             rng([netmean(R[k], worse) for k in keys if k[1] < 0.05]), paper["worse01"][i])
        show(f"{who}: worse than persistence, noise 10% (%)",
             rng([netmean(R[k], worse) for k in keys if k[1] > 0.05]), paper["worse10"][i])
    gap = lambda r: r["arms"]["truth_free"]["gap_flag"]  # noqa: E731
    show("estimator stops above a known better point, noise 0 (%)", rng([netmean(R[k], gap) for k in keys if k[1] == 0]), "31--57")
    show("estimator stops above a known better point, noise 1% and 10% (%)",
         rng([netmean(R[k], gap) for k in keys if k[1] > 0]), "21--54")


if __name__ == "__main__":
    print(f"records: {RES}\n")
    table2()
    section4()
    stored = os.path.join(ROOT, "reproduce", "figure2_data.json")
    figure2(stored if os.path.exists(stored) else None)
    table3()
    table4()
    print(f"\n{len(MISMATCH)} mismatch(es)" + (": " + "; ".join(MISMATCH) if MISMATCH else ""))
    sys.exit(1 if MISMATCH else 0)
