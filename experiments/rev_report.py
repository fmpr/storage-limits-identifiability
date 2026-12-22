"""Report how bounded plan revisions affect recovery and action fit.

Good action fit (a fixed criterion, not calibrated): T = SSE / (sigma^2 nu_f), nu_f = n_obs - dim(theta); good iff
T <= chi2_{nu_f, 0.99} / nu_f. At s = 0, sigma is that of s = 0.01. Material error: err_id_rel > 1%.
Silent corruption = material error and good fit. A record with a non-finite error or SSE, a materially negative SSE,
or invalid normalisers is invalid and counts as unresolved.

Denominators never come from the results: B uses the 144 preselected windows, C the frozen plan's 48-window sample and
its adverse list. A missing record counts as unresolved.
Rates per procedure, s and arm:
  baseline  arm 0 silently corrupted
  total     revised arm silently corrupted
  new       revised arm silently corrupted and arm 0 of the same window (same noise draw) not: the headline.
Lower bound: unresolved counts as not corrupted; upper: as corrupted (for "new", any outcome that could add an event).
The declared reading (new against 10%: above / within / inconclusive) applies only to the bounded-random arms at
eps = 1%, separately per s and procedure. Other eps are curves, no reading. Adverse candidates are searched
counterexamples, never a frequency. Every rate is also split by identification status (full: d_ex = d_u; partial).
Uniform claim: an executed adverse candidate (eps <= 1%) where C at s = 0 has material error and a good fit while arm 0
(grid, s = 0) is resolved with no material error. The same with B refutes the matched comparator's recovery only;
B_region is an extra oracle comparator and its rates are not B's.

Usage: python experiments/rev_report.py --out results/revisions > report.md
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys

import numpy as np
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

import rev_fork as F  # noqa: E402
from paths import results  # noqa: E402

MATERIAL = 0.01
TOLERABLE = 0.10
S_FIT = 0.01
S_LEVELS = (0.0, 0.01, 0.1)
NEG_SSE_TOL = 1e-9
GRID = results("estimator/grid")


def _finite(*v):
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)


def good_fit(sse, s, cap_med, nu_f):
    sigma = (s if s > 0 else S_FIT) * cap_med
    T = sse / (sigma ** 2 * nu_f)
    return bool(T <= stats.chi2.ppf(0.99, nu_f) / nu_f), float(T)


def outcome(rec, s, cap_med, nu_f):
    """('silent' | 'clean' | 'unresolved', detail). 'clean' = resolved and not silently corrupted."""
    if rec is None or "unresolved" in rec or "failed" in rec or "est" not in rec:
        return "unresolved", None
    err, sse = rec["est"].get("err_id_rel"), rec.get("sse")
    if not (_finite(err, sse, cap_med) and err >= 0 and cap_med > 0 and isinstance(nu_f, int) and nu_f > 0):
        return "unresolved", dict(invalid=True)
    if sse < -NEG_SSE_TOL * (1.0 + abs(sse)):
        return "unresolved", dict(invalid=True)
    g, T = good_fit(max(sse, 0.0), s, cap_med, nu_f)
    mat = err > MATERIAL
    return ("silent" if (g and mat) else "clean"), dict(good=g, T=T, material=mat, err=err)


def resolved_clean_baseline(rec, s, cap_med, nu_f):
    """Arm 0 resolved, valid, and without material error (for counterexamples)."""
    o, d = outcome(rec, s, cap_med, nu_f)
    return o != "unresolved" and d is not None and not d.get("invalid") and not d["material"]


def bounds(pairs):
    n = len(pairs)
    return dict(n=n,
                base=(sum(a == "silent" for _, a in pairs), sum(a in ("silent", "unresolved") for _, a in pairs)),
                total=(sum(r == "silent" for r, _ in pairs), sum(r in ("silent", "unresolved") for r, _ in pairs)),
                new=(sum(r == "silent" and a == "clean" for r, a in pairs),
                     sum(r in ("silent", "unresolved") and a in ("clean", "unresolved") for r, a in pairs)))


def reading(lohi, n):
    lo, hi = lohi
    if n == 0:
        return "no windows"
    if lo / n > TOLERABLE:
        return "above 10%"
    if hi / n <= TOLERABLE:
        return "within 10%"
    return "inconclusive"


def fmt(lohi, n):
    lo, hi = lohi
    if n == 0:
        return "-"
    return f"{lo}/{n} ({100 * lo / n:.0f}%)" if lo == hi else f"{lo}-{hi}/{n} ({100 * lo / n:.0f}-{100 * hi / n:.0f}%)"


def id_status():
    """(cell, seed, family, t) -> 'full' | 'partial', from the grid records (independent of these results)."""
    out = {}
    for cell in F.CELLS_P1:
        for line in open(os.path.join(GRID, cell.replace("/", "_"), "fits.jsonl")):
            r = json.loads(line)
            if "d_ex" in r:
                out[(cell, r["seed"], r["family"], r["t"])] = "full" if r["d_ex"] == r["d_u"] else "partial"
    return out


def rate_rows(pairs_by_window, idst, seeds_of):
    """pairs_by_window: {window: (revised outcome, arm-0 outcome)}. Rows: all, full, partial, with per-seed ranges."""
    out = []
    for lab, sel in (("all", lambda k: True), ("full id.", lambda k: idst.get(k) == "full"),
                     ("partial id.", lambda k: idst.get(k) == "partial")):
        pr = [v for k, v in pairs_by_window.items() if sel(k)]
        bd = bounds(pr)
        per = collections.defaultdict(list)
        for k, v in pairs_by_window.items():
            if sel(k):
                per[seeds_of(k)].append(v)
        lo = [bounds(v)["new"][0] / len(v) for v in per.values()]
        hi = [bounds(v)["new"][1] / len(v) for v in per.values()]
        seed_rng = f"{100 * min(lo):.0f}-{100 * max(hi):.0f}%" if lo else "-"
        out.append((lab, bd, seed_rng))
    return out


def rate_table(lines, title, arms, get_pairs, idst, with_reading):
    lines.append(title + "\n")
    lines.append("| arm | subset | windows | baseline (arm 0) | total | **new** | " +
                 ("reading | " if with_reading else "") + "per-seed new (lower-upper) |")
    lines.append("|---|---|---|---|---|---|" + ("---|" if with_reading else "") + "---|")
    for arm in arms:
        for lab, bd, sr in rate_rows(get_pairs(arm), idst, lambda k: k[1]):
            rd = f" {reading(bd['new'], bd['n'])} |" if with_reading else ""
            lines.append(f"| {arm} | {lab} | {bd['n']} | {fmt(bd['base'], bd['n'])} | {fmt(bd['total'], bd['n'])} | "
                         f"**{fmt(bd['new'], bd['n'])}** |{rd} {sr} |")
    lines.append("")


# ------------------------------------------------------------------ B and B_region

def sub(row, arm, proc, s):
    if row is None:
        return None
    a = row["arms"].get(arm)
    if a is None:
        return None
    if proc not in a:
        return dict(unresolved=a.get("unresolved", "missing"))
    return a[proc].get(f"{s:g}")


def section_matched(rows, proc, title, idst, lines):
    wins = F.preselected()
    lines.append(f"## {title}\n")
    lines.append(f"Windows: {len(wins)} preselected, {sum(k in rows for k in wins)} with a record.\n")

    def pairs_for(arm, s):
        out = {}
        for k in wins:
            r = rows.get(k)
            cap, nu = (r["cap_med"], r["nu_f"]) if r else (1.0, 1)
            o_rev, _ = outcome(sub(r, arm, proc, s), s, cap, nu)
            o_0, _ = outcome(sub(r, "arm0", proc, s), s, cap, nu)
            out[k] = (o_rev, o_0)
        return out

    for s in S_LEVELS:
        rate_table(lines, f"### s = {s:g}: comparator frequency table, bounded random at eps = 1% (the headline "
                   f"reading is C's)", ["level@0.01", "white@0.01"], lambda arm: pairs_for(arm, s), idst, True)
        rate_table(lines, f"### s = {s:g}: curves (eps 0.1% and 5%, no reading)",
                   [f"{sh}@{e:g}" for sh in F.SHAPES for e in (0.001, 0.05)], lambda arm: pairs_for(arm, s), idst,
                   False)
    # adverse candidates
    lines.append("### Adverse candidates (searched counterexamples, not a frequency)\n")
    lines.append("| eps | s | candidates found | resolved | material + good fit | **with a resolved clean arm 0** "
                 "| of which full / partial id. | pending (arm 0 unresolved) | distinct windows | seeds |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for e in F.EPS_ADVERSE:
        for s in S_LEVELS:
            found = res = mg = pend = 0
            ce = []
            for k in wins:
                r = rows.get(k)
                if r is None or not r["adverse_search"].get(f"{e:g}", {}).get("found"):
                    continue
                found += 1
                o, d = outcome(sub(r, f"adverse@{e:g}", proc, s), s, r["cap_med"], r["nu_f"])
                if o == "unresolved":
                    continue
                res += 1
                if d["material"] and d["good"]:
                    mg += 1
                    b0 = sub(r, "arm0", proc, s)
                    if resolved_clean_baseline(b0, s, r["cap_med"], r["nu_f"]):
                        ce.append(k)
                    elif outcome(b0, s, r["cap_med"], r["nu_f"])[0] == "unresolved":
                        pend += 1
            nf = sum(idst.get(k) == "full" for k in ce)
            lines.append(f"| {e:g} | {s:g} | {found} | {res} | {mg} | **{len(ce)}** | {nf} / {len(ce) - nf} | {pend} | "
                         f"{len(set(ce))} | {len({k[1] for k in ce})} |")
    lines.append("")
    # unresolved causes
    lines.append("### Unresolved window-arms by cause\n")
    cause = collections.Counter()
    for k in wins:
        r = rows.get(k)
        if r is None:
            cause[("(all)", "missing record", "all")] += 1
            continue
        for name, a in r["arms"].items():
            if proc not in a:
                cause[(name, a.get("unresolved", "?"), "all")] += 1
                continue
            for s, b in a[proc].items():
                if "unresolved" in b:
                    cause[(name, b["unresolved"], s)] += 1
                elif outcome(b, float(s), r["cap_med"], r["nu_f"])[0] == "unresolved":
                    cause[(name, "invalid numbers", s)] += 1
    lines.append("| arm | cause | s | count |\n|---|---|---|---|")
    for (n, c, s), cnt in sorted(cause.items()):
        lines.append(f"| {n} | {c} | {s} | {cnt} |")
    lines.append("")
    # false flags
    lines.append(f"### Action-fit criterion on arm 0 ({proc}): false flags (arm 0 judged a poor fit)\n")
    lines.append("| cell | s | flagged (lower-upper) / windows | unresolved | per-seed flagged, lower-upper |")
    lines.append("|---|---|---|---|---|")
    for cell in F.CELLS_P1:
        for s in S_LEVELS:
            fl, un, per = 0, 0, collections.defaultdict(lambda: [0, 0, 0])
            ws = [k for k in wins if k[0] == cell]
            for k in ws:
                r = rows.get(k)
                o, d = outcome(sub(r, "arm0", proc, s), s, r["cap_med"], r["nu_f"]) if r else ("unresolved", None)
                p = per[k[1]]
                p[2] += 1
                if o == "unresolved":
                    un += 1
                    p[1] += 1
                elif not d["good"]:
                    fl += 1
                    p[0] += 1
                    p[1] += 1
            pr = [(a / n, b / n) for a, b, n in per.values()]
            lines.append(f"| {cell} | {s:g} | {fmt((fl, fl + un), len(ws))} | {un} | "
                         f"{100 * min(x for x, _ in pr):.0f}-{100 * max(y for _, y in pr):.0f}% |")
    lines.append("")
    if proc == "B":
        lines.append("### Measure A (screen) against the executed comparators at s = 0, median err_id_rel over resolved\n")
        lines.append("| arm | A surrogate | B | B_region | executed steps on arm 0's maps (median of 10) |")
        lines.append("|---|---|---|---|---|")
        for name in ["arm0"] + [f"{sh}@{e:g}" for sh in F.SHAPES for e in F.EPS_RANDOM] + \
                    [f"adverse@{e:g}" for e in F.EPS_ADVERSE]:
            col = lambda p: [x["est"]["err_id_rel"] for x in (sub(rows.get(k), name, p, 0.0) for k in wins)  # noqa
                             if x and "est" in x and "unresolved" not in x]
            aa = [rows[k]["arms"][name]["A"]["err_id_rel"] for k in wins if k in rows and "A" in rows[k]["arms"].get(
                name, {})]
            mm = [rows[k]["arms"][name].get("maps_as_arm0") for k in wins if k in rows and name in rows[k]["arms"]]
            mm = [v for v in mm if v is not None]
            med = lambda v: f"{np.median(v):.4f} (n={len(v)})" if v else "-"  # noqa: E731
            lines.append(f"| {name} | {med(aa)} | {med(col('B'))} | {med(col('B_region'))} | "
                         f"{np.median(mm) if mm else '-'} |")
        lines.append("")


# ------------------------------------------------------------------ C

def section_C(rows_c, rows_b, plan, idst, lines):
    lines.append("## C (truth-free estimator, no masks)\n")
    get = lambda kind, w, shape, eps, s: rows_c.get((kind,) + tuple(w) + (shape, eps, s))  # noqa: E731

    def oc(r, s):
        return outcome(r, s, r["cap_med"], r["nu_f"]) if r else ("unresolved", None)

    sample = [tuple(w) for w in plan["sample"]]
    lines.append(f"Random sample: {len(sample)} windows (frozen plan {plan['plan_id']}, selection seed "
                 f"{plan['selection_seed']}); {sum(1 for w in sample for sh in F.SHAPES if get('random', w, sh, 0.01, 0.01))}"
                 f" of {2 * len(sample)} random-arm records present.\n")

    def pairs_for(arm):
        sh = arm.split("@")[0]
        return {w: (oc(get("random", w, sh, 0.01, 0.01), 0.01)[0], oc(get("arm0", w, None, 0.0, 0.01), 0.01)[0])
                for w in sample}

    rate_table(lines, "### s = 0.01: headline, bounded random at eps = 1%", ["level@0.01", "white@0.01"], pairs_for,
               idst, True)
    # false flags, by cohort
    lines.append("### Action-fit criterion on arm 0 (grid records), C, by cohort\n")
    lines.append("| cohort | cell | s | flagged (lower-upper) / windows | per-seed flagged, lower-upper |\n|---|---|---|---|---|")
    adv_w = sorted({(u["cell"], u["seed"], u["family"], u["t"]) for u in plan["adverse"]})
    for cohort, ws, ss in (("random sample", sample, (0.01,)), ("adverse-selected", adv_w, (0.0, 0.01))):
        for cell in F.CELLS_P1:
            for s in ss:
                sel = [w for w in ws if w[0] == cell]
                fl = un = 0
                per = collections.defaultdict(lambda: [0, 0, 0])
                for w in sel:
                    o, d = oc(get("arm0", w, None, 0.0, s), s)
                    u_, f_ = o == "unresolved", o != "unresolved" and not d["good"]
                    un += u_
                    fl += f_
                    per[w[1]][0] += f_
                    per[w[1]][1] += f_ or u_
                    per[w[1]][2] += 1
                if sel:
                    pr = [(a / n, b / n) for a, b, n in per.values()]
                    lines.append(f"| {cohort} | {cell} | {s:g} | {fmt((fl, fl + un), len(sel))} | "
                                 f"{100 * min(x for x, _ in pr):.0f}-{100 * max(y for _, y in pr):.0f}% |")
    lines.append("")
    # uniform claim
    lines.append("### Uniform claim: executed adverse candidates (frozen pool)\n")
    lines.append(f"Pool: {len(plan['adverse'])} candidates (of {plan['adverse_units']} window-eps units), "
                 f"{len(adv_w)} distinct windows, {len({w[1] for w in adv_w})} seeds.\n")
    lines.append("| window | id. | eps | s | C err_id_rel | C fit T | good | arm 0 (grid) err | arm 0 resolved and clean | "
                 "counterexample |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    ce, unres, pend = [], 0, 0
    for u in plan["adverse"]:
        w = (u["cell"], u["seed"], u["family"], u["t"])
        for s in (0.0, 0.01):
            r = get("adverse", w, "adverse", u["eps"], s)
            r0 = get("arm0", w, None, 0.0, s)
            if r is not None and r.get("offsets_sha") != u["offsets_sha"]:
                r = None  # not the frozen candidate
            o, d = oc(r, s)
            name = f"{w[0]} s{w[1]} {w[2]} t{w[3]}"
            if o == "unresolved":
                unres += s == 0.0
                lines.append(f"| {name} | {idst.get(w, '?')} | {u['eps']:g} | {s:g} | unresolved | | | | | |")
                continue
            clean0 = r0 is not None and resolved_clean_baseline(r0, s, r0["cap_med"], r0["nu_f"])
            is_ce = s == 0.0 and u["eps"] <= 0.01 and d["material"] and d["good"] and clean0
            if is_ce:
                ce.append((w, u["eps"]))
            elif s == 0.0 and u["eps"] <= 0.01 and d["material"] and d["good"] and (
                    r0 is None or outcome(r0, s, r0["cap_med"], r0["nu_f"])[0] == "unresolved"):
                pend += 1
            a0 = r0["est"]["err_id_rel"] if r0 and "est" in r0 else float("nan")
            lines.append(f"| {name} | {idst.get(w, '?')} | {u['eps']:g} | {s:g} | {d['err']:.4f} | {d['T']:.2f} | {d['good']} | {a0:.2e} | "
                         f"{clean0} | {'**yes**' if is_ce else ''} |")
    nf = sum(idst.get(w) == "full" for w, _ in ce)
    lines.append(f"\n**Confirmed noiseless C counterexamples at eps <= 1%: {len(ce)} candidates ({nf} full, "
                 f"{len(ce) - nf} partial id.), {len({w for w, _ in ce})} distinct windows, {len({w[1] for w, _ in ce})} "
                 f"seeds** ({unres} candidates unresolved at s = 0; {pend} pending: revised result qualifies but arm 0 "
                 f"is unresolved or missing). "
                 + ("One suffices: the paper states known schedule overlap as a hard assumption." if ce else
                    "None among the executed candidates; this is no worst-case claim."))
    lines.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(F.OUT, "part1"))
    a = ap.parse_args()
    fp = F.rev_fingerprint()
    rows_b, fail_b = F.read_records(os.path.join(a.out, "b.jsonl"), lambda r: (r["cell"], r["seed"], r["family"],
                                                                                 r["t"]), fp)
    idst = id_status()
    lines = ["# Bounded plan revisions report\n",
             f"Build {fp}. Material error: err_id_rel > 1%; good fit: T <= chi2_(nu_f, 0.99) / nu_f (sigma of s = 0.01 "
             f"at s = 0); tolerable rate for new silent corruption: 10% (bounded random, eps = 1%). Failure records "
             f"(stage 1): {len(fail_b)}, counted as unresolved.\n"]
    section_matched(rows_b, "B", "B, matched comparator (gated affine extension of the executed pieces)",
                    idst, lines)
    section_matched(rows_b, "B_region", "B_region, extra oracle comparator (closure of the executed pieces; not B)",
                    idst, lines)
    p_path = os.path.join(a.out, "plan.json")
    if os.path.exists(p_path):
        plan = json.load(open(p_path))
        import rev_est
        _, fresh = rev_est.plan(os.path.join(a.out, "b.jsonl"))  # re-validates the matched-comparison records, recomputes the plan
        body = {k: v for k, v in plan.items() if k != "plan_id"}
        import hashlib
        own = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
        if not (plan["plan_id"] == fresh["plan_id"] == own and plan["fingerprint"] == fp):
            sys.exit(f"plan.json does not match stage 1 and this build (frozen {plan['plan_id']}, recomputed "
                     f"{fresh['plan_id']}, own hash {own})")
        rows_c, fail_c = F.read_records(os.path.join(a.out, "c.jsonl"), lambda r: (
            r["kind"], r["cell"], r["seed"], r["family"], r["t"], r["shape"], r["eps"], r["s"]), fp)
        bad = [k for k, r in rows_c.items() if r.get("plan_id") != plan["plan_id"]]
        if bad:
            sys.exit(f"c.jsonl holds {len(bad)} rows of another plan")
        lines.append(f"Stage 2 failure records: {len(fail_c)}, counted as unresolved.\n")
        section_C(rows_c, rows_b, plan, idst, lines)
    else:
        lines.append("## C\n\nNo frozen plan yet.\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
