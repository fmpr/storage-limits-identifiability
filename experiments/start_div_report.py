"""Report how alternative starts and stopping rules affect loss, recovery and fit cost.

Reads <out>/plan.json (authenticated: content hash, and a fresh plan from the grid records must equal it), runs.jsonl,
stage0.jsonl (start_div.py). Denominators come from the frozen plan, never from the results; every record must belong
to a planned task.

Rows. A row is unresolved for every strategy if its tasks disagree on L_o (the original best point re-evaluated on the
run's machine) or on L_o_exact. A strategy on a row is unresolved if any of its planned tasks is missing or failed.
Strategies with no task on a row (D1, D2, D off their starts) keep the original there (fallback, resolved).
Candidates. tol = GAP_TOL (1 + L_o). A candidate is
  invalid    if L_o - L <= tol (float executor), or, inside the ambiguous band, if the exact loss shows no decrease
             beyond its own tolerance;
  valid      if L_o - L >= MARGINAL_REL L_o (beyond the executor's measured accuracy), or inside the band with the exact
             loss defined at both points and decreasing beyond tolerance;
  ambiguous  inside the band with the exact loss undefined at either point.
Selection is by objective only, with the original as fallback. Because ambiguous candidates may be valid or not, a row
has a SET of possible selections: the best valid candidate (or the original if none), plus every ambiguous candidate
with a lower L (any of them is selected if it is valid and every ambiguous candidate below it is not). Outcomes are
bounded over that set: a row is certainly repaired (improved, recovered) if every possible selection is; possibly
harmed (worsened) if any is. Classification uses R and S from certainly repaired T rows and H from possibly harmed C1
rows (unresolved T rows are not repaired, unresolved C1 rows are harmed); the optimistic class (R from possibly
repaired, H from certainly harmed) is shown when it differs. Tables show the default selection (best valid or original)
and mark rows with more than one possible selection.
Outcomes: improvement; repair (z2 < chi2_{d_ex,0.99}; z2/d_ex <= 10 also given); material worsening (err_id_rel up by
>= 0.005 and above 0.01); harm (C1 becomes a statistical exceedance, or is materially worsened). C2 (s = 0): recovery
(err_id_rel <= 1e-5) and worsening, outside R and H.
Classification order: Harmful H >= 2; Milestone R >= 12, S >= 4, H = 0; Partial R >= 6 otherwise; else none.
Misalignment: >= 3 T rows or >= 2 C1 rows with some valid lower-L candidate materially worse than the original.
Portfolio = A (+16), B, C, D1, D2, G, H. Costs: incremental = fit seconds plus every exact recheck (candidates and the
original point, charged to the task that ran them); setup (window build, cold, once per task) separately; failed
attempts counted separately; the shared-cache portfolio figure is an estimate (one cold setup per row).
Equal-time comparison with A: per row, the portfolio in the fixed order PORTFOLIO_ORDER, default selection within A's
incremental cost at +8 and +16; setup excluded on both sides (one per row in deployment). A row is compared once A's
needed starts and the portfolio's tasks within that budget are done. No conclusion on the completed portfolio.
Usage: python experiments/start_div_report.py --out results/start-div-full > report.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

import start_div as S  # noqa: E402
from est_grade import GAP_TOL  # noqa: E402
from rev_fork import read_records  # noqa: E402

WORSEN_PP, MATERIAL = 0.005, 0.01
STRATS = ("A+8", "A+16", "B", "C", "D1", "D2", "D", "G", "H", "portfolio", "E")
PORTFOLIO_ORDER = ("B", "G", "C", "H", "D1", "D2", "A")
REPORT_FP = hashlib.sha256((S.FINGERPRINT + open(os.path.abspath(__file__)).read()).encode()).hexdigest()[:16]


def members(strat):
    return {"A+8": ("A",), "A+16": ("A",), "D": ("D1", "D2"),
            "portfolio": ("A", "B", "C", "D1", "D2", "G", "H")}.get(strat, (strat,))


def status(c, L_o, L_o_exact):
    """valid / ambiguous / invalid (module docstring)."""
    if not c["L"] < L_o - GAP_TOL * (1.0 + L_o):
        return "invalid"
    if L_o - c["L"] >= S.MARGINAL_REL * L_o:
        return "valid"
    x = c.get("L_exact")
    if x is None or L_o_exact is None:
        return "ambiguous"
    return "valid" if x < L_o_exact - GAP_TOL * (1.0 + L_o_exact) else "invalid"


def cost(c):
    """Incremental cost of a candidate: its fit, its exact recheck, and (first candidate of a task) the task's exact
    check of the original point."""
    return c["seconds"] + c.get("recheck_s", 0.0) + c.get("extra_s", 0.0)


def task_cands(rec):
    out = []
    for i, c in enumerate(sorted(rec["fits"], key=lambda c: c["idx"])):
        c = dict(c, strategy=rec["strategy"])
        if i == 0:
            c["extra_s"] = rec.get("recheck_o_s", 0.0)
            c["extra_calls"] = rec.get("recheck_o_calls") or {}
        out.append(c)
    return out


def calls(c, kind):
    n = c.get(f"n_{kind}", 0)
    ex = 0
    for rc in (c.get("recheck_calls") or {}, c.get("extra_calls") or {}):
        ex += {"exec": rc.get("executor", 0), "classify": rc.get("classify", 0) + rc.get("exact_point", 0)}[kind]
    d2 = sum((z.get("calls") or {}).get("executor" if kind == "exec" else "classify", 0)
             + ((z.get("calls") or {}).get("exact_point", 0) if kind == "classify" else 0) for z in c.get("d2_checks", []))
    return n + ex + d2


def outcome_of(sel, info, k):
    err = sel["err_id_rel"] if sel else info["err_o"]
    z2 = sel["z2"] if sel else info["z2_o"]
    worse = bool(err - info["err_o"] >= WORSEN_PP and err > MATERIAL)
    o = dict(improved=sel is not None, err=err, z2=z2, worsened=worse, sel=sel)
    if k[4] > 0:
        q = S.q99(info["d_ex"])
        o.update(repaired=bool(z2 < q), below10=bool(z2 / info["d_ex"] <= 10), exceed_new=bool(info["z2_o"] <= q < z2))
    else:
        o.update(recovered=bool(err <= S.REC_TOL))
    o["harm"] = bool(o.get("exceed_new") or worse)
    return o


def possible(cands, info, k):
    """Every selection the ambiguity allows (module docstring); the first is the default."""
    for c in cands:
        c["status"] = status(c, info["L_o"], info["L_o_exact"])
    v = [c for c in cands if c["status"] == "valid"]
    vstar = min(v, key=lambda c: c["L"]) if v else None
    Ls = vstar["L"] if vstar else info["L_o"]
    amb = sorted([c for c in cands if c["status"] == "ambiguous" and c["L"] < Ls], key=lambda c: c["L"])
    return [outcome_of(vstar, info, k)] + [outcome_of(c, info, k) for c in amb]


def bounds(poss):
    f = lambda key, agg: agg(o.get(key, False) for o in poss)  # noqa: E731
    return dict(default=poss[0], n_poss=len(poss), improved=f("improved", all), repaired=f("repaired", all),
                repaired_any=f("repaired", any), below10=f("below10", all), recovered=f("recovered", all),
                worsened=f("worsened", any), harm=f("harm", any), harm_all=f("harm", all))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=S.OUT)
    a = ap.parse_args()
    plan = S.load_plan(a.out)
    pid = plan["plan_id"]
    planned_set = {tuple(tk) for tk in plan["tasks"]}
    runs = os.path.join(a.out, "runs.jsonl")
    done, failed = read_records(runs, S.task_key, plan["fingerprint"])
    stray = [k for k, r in list(done.items()) + list(failed.items()) if k not in planned_set or r.get("plan_id") != pid]
    if stray:
        sys.exit(f"runs.jsonl holds {len(stray)} records outside the frozen plan (e.g. {stray[0]})")
    attempts = defaultdict(lambda: [0, 0.0])  # every failure record ever written, superseded or not
    if os.path.exists(runs):
        for line in open(runs):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "failed" in r:
                attempts[r["strategy"]][0] += 1
                attempts[r["strategy"]][1] += r.get("seconds", 0.0)
    p = print
    cases = [(c[0], tuple(c[1:])) for c in plan["cases"]]
    planned = defaultdict(list)
    for tk in plan["tasks"]:
        planned[(tuple(tk[:5]), tk[5])].append(tuple(tk))
    for v in planned.values():
        v.sort(key=lambda tk: tk[6])
    hosts = sorted({r["host"] for r in done.values()})
    p("# Start diversity report\n")
    p(f"Execution build {plan['fingerprint']} (grid build {plan['grid_build']}), report build {REPORT_FP}, plan {pid} "
      f"(authenticated), selection seed {plan['selection_seed']}, hosts {', '.join(hosts) or 'none'}.")
    p(f"Tasks: {plan['n_tasks']} planned, {len(done)} done, {len(failed)} failed, "
      f"{plan['n_tasks'] - len(done) - len(failed)} missing. Cases: {len(cases)} rows, "
      f"{len({k[:4] for _, k in cases})} distinct windows, {len({k[1] for _, k in cases})} seeds.\n")

    # ---------------------------------------------------------------- re-scoring saved fits
    s0p = os.path.join(a.out, "stage0.jsonl")
    s0, s0f = read_records(s0p, lambda r: (r["cell"], r["seed"], r["family"], r["t"]), plan["fingerprint"]) \
        if os.path.exists(s0p) else ({}, {})
    N0 = 287
    p("## Stage 0 (grid records, no new fits)\n")
    p(f"{len(s0)} of {N0} windows done, {len(s0f)} failed, {N0 - len(s0) - len(s0f)} missing; counts are of {N0}.\n")
    p("| s | identification | windows done | truth-free beats truth-centred under the truth-centred objective "
      "(strict / beyond tolerance) | saved-pool incumbent below the truth-free estimate | of which from the "
      "truth-centred arm | pool err_id_rel median (estimate's) |")
    p("|---|---|---|---|---|---|---|")
    for s in ("0", "0.01", "0.1"):
        for lab, sel in (("all", lambda r: True), ("full", lambda r: r["d_ex"] == r["d_u"]),
                         ("partial", lambda r: r["d_ex"] < r["d_u"])):
            v = [r["by_s"][s] for r in s0.values() if s in r["by_s"] and sel(r)]
            below = [x for x in v if x["pool_below_tf"]]
            med = (f"{np.median([x['pool_err_id_rel'] for x in v]):.3g} ({np.median([x['tf_err_id_rel'] for x in v]):.3g})"
                   if v else "-")
            den = f" of {N0}" if lab == "all" else ""
            p(f"| {s} | {lab} | {len(v)}{den} | {sum(x['tf_beats_tc_strict'] for x in v)} / "
              f"{sum(x['tf_beats_tc_tol'] for x in v)} | {len(below)} | "
              f"{sum(x['pool_arm'] == 'truth_centred' for x in below)} | {med} |")
    tl = [(k, s0.get(k[:4], {}).get("by_s", {}).get(f"{k[4]:g}")) for g, k in cases if g == "T"]
    have = [(k, x) for k, x in tl if x]
    p(f"\nT rows (18): pool incumbent below the estimate in {sum(x['pool_below_tf'] for _, x in have)}, its z2 below "
      f"chi2_0.99 in {sum(x['pool_z2'] is not None and x['pool_z2'] < S.q99(s0[k[:4]]['d_ex']) for k, x in have)}; "
      f"{18 - len(have)} missing.\n")

    # ---------------------------------------------------------------- rows
    rows, drift, bad_rows = {}, [], []
    for g, k in cases:
        recs = [done[tk] for (kk, _), tks in planned.items() if kk == k for tk in tks if tk in done]
        slim = plan["rows"][json.dumps(list(k))]
        info = dict(group=g, d_ex=slim["d_ex"], full=slim["d_ex"] == slim["d_u"])
        if recs:
            L_os = {r["L_o"] for r in recs}
            Lx = {r["L_o_exact"] for r in recs if "L_o_exact" in r}
            drift += [abs(r["L_o_drift"]) / max(abs(r["L_rec"]), 1e-300) for r in recs]
            if len(L_os) > 1 or len(Lx) > 1:
                info["inconsistent"] = True
                bad_rows.append((k, sorted(L_os), sorted(Lx, key=str)))
            r0 = recs[0]
            info.update(L_o=r0["L_o"], err_o=r0["err_o"], z2_o=r0["z2_o"], L_o_exact=next(iter(Lx)) if len(Lx) == 1 else None)
        rows[k] = info
    row_ok = lambda k: "L_o" in rows[k] and not rows[k].get("inconsistent")  # noqa: E731
    p("## Integrity\n")
    p(f"Original best point re-evaluated on the run's machine: max relative drift from the grid record "
      f"{max(drift, default=float('nan')):.2e}. Rows whose tasks disagree on L_o or L_o_exact (unresolved): "
      f"{len(bad_rows)}" + ("".join(f"\n- {k}: L_o {a_}, L_o_exact {b_}" for k, a_, b_ in bad_rows)) + "\n")

    def outcome(k, strat):
        info = rows[k]
        if strat == "E" and info["group"] != "T":
            return None
        tks = [tk for m in members(strat) for tk in planned.get((k, m), [])]
        if strat == "A+8":
            tks = [tk for tk in tks if tk[6] < 8 // S.CHUNK]
        if not row_ok(k) or any(tk not in done for tk in tks):
            return dict(unresolved=True)
        cands = [c for tk in tks for c in task_cands(done[tk])]
        poss = possible(cands, info, k)
        worse = lambda e: e - info["err_o"] >= WORSEN_PP and e > MATERIAL  # noqa: E731
        out = dict(unresolved=False, cands=cands, **bounds(poss),
                   misaligned=any(c["status"] == "valid" and worse(c["err_id_rel"]) for c in cands),
                   n_ambiguous=sum(c["status"] == "ambiguous" for c in cands))
        return out

    res = {(k, st): outcome(k, st) for _, k in cases for st in STRATS}
    ok = lambda v: v is not None and not v["unresolved"]  # noqa: E731

    def classify(R, Sd, H):
        if H >= 2:
            return "Harmful"
        if R >= 12 and Sd >= 4 and H == 0:
            return "Milestone"
        if R >= 6:
            return "Partial"
        return "No tested deployable method works within budget"

    p("## Classification per strategy (T: 18 tail rows; C1: 12 controls; C2: 6 s = 0 recovery failures)\n")
    p("Conservative bounds over the possible selections: R = certainly repaired T rows, H = possibly harmed C1 rows. "
      "'[opt]' = optimistic (R possibly repaired, H certainly harmed).\n")
    p("| strategy | T certainly improved | R (full / partial id.) | R [opt] | z2/d_ex <= 10 | S seeds | T possibly worsened | "
      "H (full / partial id.) | C1 certainly improved | C2 recovered (possibly worsened) | misaligned T / C1 | rows with "
      "several possible selections | unresolved T / C1 / C2 | class |")
    p("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    per_seed = {}
    for st in STRATS:
        app = lambda g, k: res[(k, st)] is not None  # noqa: E731  (E applies to T rows only)
        T = [(k, res[(k, st)]) for g, k in cases if g == "T" and app(g, k)]
        C1 = [(k, res[(k, st)]) for g, k in cases if g.startswith("C1") and app(g, k)]
        C2 = [(k, res[(k, st)]) for g, k in cases if g.startswith("C2") and app(g, k)]
        R = [k for k, v in T if ok(v) and v["repaired"]]
        Rh = [k for k, v in T if ok(v) and v["repaired_any"]]
        H = [k for k, v in C1 if not ok(v) or v["harm"]]
        Hc = [k for k, v in C1 if not ok(v) or v["harm_all"]]
        Sd, Sh = len({k[1] for k in R}), len({k[1] for k in Rh})
        mis_t = sum(ok(v) and v["misaligned"] for _, v in T)
        mis_c = sum(ok(v) and v["misaligned"] for _, v in C1)
        per_seed[st] = R
        if st == "E":
            cls = "oracle diagnostic"
        else:
            cls = classify(len(R), Sd, len(H))
            opt = classify(len(Rh), Sh, len(Hc))
            if opt != cls:
                cls += f" [opt: {opt}]"
            if mis_t >= 3 or mis_c >= 2:
                cls += "; objective/recovery misalignment"
        fr, fh = sum(rows[k]["full"] for k in R), sum(rows[k]["full"] for k in H)
        multi = sum(ok(v) and v["n_poss"] > 1 for _, v in T + C1 + C2)
        p(f"| {st} | {sum(ok(v) and v['improved'] for _, v in T)} | {len(R)} ({fr} / {len(R) - fr}) | {len(Rh)} | "
          f"{sum(ok(v) and v['below10'] for _, v in T)} | {Sd} | {sum(ok(v) and v['worsened'] for _, v in T)} | "
          f"{len(H)} ({fh} / {len(H) - fh}) | {sum(ok(v) and v['improved'] for _, v in C1)} | "
          f"{sum(ok(v) and v['recovered'] for _, v in C2)} ({sum(ok(v) and v['worsened'] for _, v in C2)}) | "
          f"{mis_t} / {mis_c} | {multi} | "
          f"{sum(not ok(v) for _, v in T)} / {sum(not ok(v) for _, v in C1)} / {sum(not ok(v) for _, v in C2)} | {cls} |")
    nT_full = sum(rows[k]["full"] for g, k in cases if g == "T")
    nC_full = sum(rows[k]["full"] for g, k in cases if g.startswith("C1"))
    p(f"\nT rows: {nT_full} fully / {18 - nT_full} partially identified; C1: {nC_full} / {12 - nC_full}. Original "
      "estimates: no T row repaired by construction; C1 below-quantile rows start below chi2_0.99.\n")

    seeds = sorted({k[1] for g, k in cases if g in ("T",) or g.startswith("C")})
    p("### Per seed (descriptive)\n")
    p("T rows certainly repaired / T rows of the seed; C1 rows possibly harmed / C1 rows of the seed. Last column: range "
      "over seeds of the repaired share (seeds with T rows only).\n")
    p("| strategy | " + " | ".join(f"seed {s}" for s in seeds) + " | repaired share, min-max |")
    p("|---|" + "---|" * (len(seeds) + 1))
    for st in STRATS:
        cells, shares = [], []
        for s in seeds:
            nt = sum(1 for g, k in cases if g == "T" and k[1] == s)
            nc = sum(1 for g, k in cases if g.startswith("C1") and k[1] == s)
            rt = sum(1 for k in per_seed[st] if k[1] == s)
            hc = sum(1 for g, k in cases if g.startswith("C1") and k[1] == s and res[(k, st)] is not None
                     and (not ok(res[(k, st)]) or res[(k, st)]["harm"]))
            cells.append(f"{rt}/{nt}; {hc}/{nc}")
            if nt:
                shares.append(rt / nt)
        p(f"| {st} | " + " | ".join(cells) + f" | {min(shares):.2f}-{max(shares):.2f} |")

    p("\n## Per row (default selection; '-' = original kept; '*' = several possible selections)\n")
    show = ("A+16", "B", "C", "G", "H", "D", "portfolio", "E")
    p("| group | row | d_ex | z2/d_ex orig | " + " | ".join(f"{st} z2/d (err)" for st in show) + " |")
    p("|---|---|---|---|" + "---|" * len(show))
    for g, k in cases:
        info = rows[k]
        zo = (f"{info['z2_o'] / info['d_ex']:.3g}" if info.get("z2_o") is not None
              else f"err {info.get('err_o', float('nan')):.2e}")
        cells = []
        for st in show:
            v = res[(k, st)]
            if v is None:
                cells.append("")
                continue
            if v["unresolved"]:
                cells.append("unresolved")
                continue
            o, mark = v["default"], "*" if v["n_poss"] > 1 else ""
            if not o["improved"]:
                cells.append("-" + mark)
            elif k[4] > 0:
                cells.append(f"{o['z2'] / info['d_ex']:.3g} ({o['err']:.2e}){mark}")
            else:
                cells.append(f"err {o['err']:.2e}{mark}")
        p(f"| {g} | {k[0]} {k[1]} {k[2]} t{k[3]} s{k[4]:g} | {info['d_ex']} | {zo} | " + " | ".join(cells) + " |")

    p("\n## E (truth start, T rows; own fit, no fallback)\n")
    notrep = [k for g, k in cases if g == "T" and ok(res[(k, "E")])
              and not (res[(k, "E")]["cands"][0]["z2"] < S.q99(rows[k]["d_ex"]))]
    unres_e = sum(1 for g, k in cases if g == "T" and not ok(res[(k, "E")]))
    p(f"Truth-start run did not repair: {len(notrep)} of 18 T rows ({unres_e} unresolved)"
      + (": " + "; ".join(f"{k[0]} {k[1]} {k[2]} t{k[3]} s{k[4]:g}" for k in notrep) if notrep else "") + ".\n")

    p("## D (stopping): per start\n")
    p("| kind | row | start | original L (label) | rerun L (label, iterations) | rerun z2/d_ex | status vs L_o | "
      "D2 exact checks (accepted) |")
    p("|---|---|---|---|---|---|---|---|")
    for kind in ("D1", "D2"):
        for x in plan[kind.lower()]:
            k, i = tuple(x[:5]), x[5]
            r = done.get(k + (kind, i))
            if r is None:
                p(f"| {kind} | {k} | {i} | | unresolved | | | |")
                continue
            c = r["fits"][0]
            chk = c.get("d2_checks", [])
            st_ = status(c, rows[k]["L_o"], rows[k].get("L_o_exact")) if row_ok(k) else "row unresolved"
            p(f"| {kind} | {k[0]} {k[1]} {k[2]} t{k[3]} s{k[4]:g} | {i} | {c['L_orig_start']:.6g} ({c['label_orig_start']}) | "
              f"{c['L']:.6g} ({c['label']}, {c['n_iter']}) | {c['z2'] / r['d_ex']:.3g} | {st_} | "
              f"{len(chk)} ({sum(z['accepted'] for z in chk)}) |")

    p("\n## Accounting (incremental; the original 8 starts are sunk)\n")
    p("Over every completed task of the strategy, including rows where another task is missing. Calls include those made "
      "by exact checks. Failed attempts (superseded or not) are listed separately.\n")
    p("| strategy | tasks done | rows complete | incremental seconds (fit + exact checks) | of which exact checks | "
      "setup seconds, cold | executor calls | classification calls | failed attempts (seconds) |")
    p("|---|---|---|---|---|---|---|---|---|")
    for st in ("A", "B", "C", "D1", "D2", "G", "H", "E"):
        recs = [r for tk, r in done.items() if tk[5] == st]
        cs = [c for r in recs for c in task_cands(r)]
        rk = "A+16" if st == "A" else st
        nrow = sum(1 for _, k in cases if planned.get((k, st)) and ok(res[(k, rk)]))
        p(f"| {st} | {len(recs)} | {nrow} | {sum(cost(c) for c in cs):.0f} | "
          f"{sum(c.get('recheck_s', 0.0) + c.get('extra_s', 0.0) for c in cs):.0f} | {sum(r['setup_s'] for r in recs):.0f} | "
          f"{sum(calls(c, 'exec') for c in cs)} | "
          f"{sum(calls(c, 'classify') for c in cs)} | {attempts[st][0]} ({attempts[st][1]:.0f}) |")
    port = [r for tk, r in done.items() if tk[5] in members("portfolio")]
    pc = [c for r in port for c in task_cands(r)]
    rows_p = {tk[:5] for tk in done if tk[5] in members("portfolio")}
    shared = sum(cost(c) for c in pc) + sum(min(r["setup_s"] for tk, r in done.items()
                                                if tk[:5] == k and tk[5] in members("portfolio")) for k in rows_p)
    p(f"\nPortfolio, completed tasks: incremental {sum(cost(c) for c in pc):.0f} s plus cold setup "
      f"{sum(r['setup_s'] for r in port):.0f} s (sum of standalone costs). Shared-cache figure (an ESTIMATE, not measured: "
      f"one cold setup per row): {shared:.0f} s. Failed attempts: "
      f"{sum(attempts[m][0] for m in members('portfolio'))} ({sum(attempts[m][1] for m in members('portfolio')):.0f} s).\n")

    p("## Portfolio against A at equal incremental cost\n")
    p(f"Portfolio order {', '.join(PORTFOLIO_ORDER)}; per row, the default selection the portfolio reaches within A's "
      "incremental cost at +8 and +16 starts; setup excluded on both sides. Lower / equal / higher than A's beyond the "
      "witness tolerance; T rows certainly repaired at that budget.\n")
    p("| budget | rows compared | unresolved | portfolio lower | equal | higher | rows with several possible selections | "
      "T repaired: portfolio / A |")
    p("|---|---|---|---|---|---|---|---|")
    for nA in (8, 16):
        lo = eq = hi = rp = ra = n = un = multi = 0
        for g, k in cases:
            info = rows[k]
            a_tks = [tk for tk in planned.get((k, "A"), []) if tk[6] < nA // S.CHUNK]
            if not row_ok(k) or any(tk not in done for tk in a_tks):
                un += 1
                continue
            A = [c for tk in a_tks for c in task_cands(done[tk])]
            budget = sum(cost(c) for c in A)
            seq, tsum, stop, missing = [], 0.0, False, False
            for m in PORTFOLIO_ORDER:
                for tk in planned.get((k, m), []):
                    if tk not in done:
                        missing = True
                        break
                    for c in task_cands(done[tk]):
                        tsum += cost(c)
                        if tsum > budget:
                            stop = True
                            break
                        seq.append(c)
                    if stop:
                        break
                if stop or missing:
                    break
            if missing and not stop:
                un += 1
                continue
            ba, bp = bounds(possible(A, info, k)), bounds(possible(seq, info, k))
            La = ba["default"]["sel"]["L"] if ba["default"]["sel"] else info["L_o"]
            Lp = bp["default"]["sel"]["L"] if bp["default"]["sel"] else info["L_o"]
            tol = GAP_TOL * (1.0 + min(La, Lp))
            n += 1
            lo += Lp < La - tol
            hi += Lp > La + tol
            eq += abs(Lp - La) <= tol
            multi += ba["n_poss"] > 1 or bp["n_poss"] > 1
            if g == "T":
                rp += bp["repaired"]
                ra += ba["repaired"]
        p(f"| A +{nA} | {n} | {un} | {lo} | {eq} | {hi} | {multi} | {rp} / {ra} |")

    p("\n## A's checkpoints (conservative bounds, as in the classification)\n")
    p("| starts added | rows resolved | mean incremental cost per row (s) | T certainly repaired | T certainly improved | "
      "C1 possibly harmed (unresolved count as harmed) |")
    p("|---|---|---|---|---|---|")
    for nA in (4, 8, 12, 16):
        tt, rep, imp, harm, n = 0.0, 0, 0, 0, 0
        for g, k in cases:
            info = rows[k]
            tks = [tk for tk in planned.get((k, "A"), []) if tk[6] < nA // S.CHUNK]
            if not row_ok(k) or any(tk not in done for tk in tks):
                harm += g.startswith("C1")
                continue
            A = [c for tk in tks for c in task_cands(done[tk])]
            n += 1
            tt += sum(cost(c) for c in A)
            b = bounds(possible(A, info, k))
            if g == "T":
                rep += b["repaired"]
                imp += b["improved"]
            elif g.startswith("C1"):
                harm += b["harm"]
        p(f"| +{nA} | {n} of {len(cases)} | {tt / max(n, 1):.0f} | {rep} | {imp} | {harm} |")


if __name__ == "__main__":
    main()
