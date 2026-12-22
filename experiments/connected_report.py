"""Compare exact full-plan identification under connected and random regional partitions.

Usage: python experiments/connected_report.py --grid results/connected [--anchors 21]
Writes <grid>/connected_report.md and <grid>/connected_report.json.
Layout: <grid>/<arm>/k<kappa>/12-<R>/{episodes,relax,excluded}.jsonl, arm in random | connected | connected_outlet.

Metric (tracking, H' = 10, windows with exact_kind == "exact" and d_exact == 3R = "full plan"):
  * matched windows: the same (seed, family, anchor) exact in both arms; per-seed share = mean over that seed's matched
    windows, arm share = mean of per-seed shares; D = C - R = mean of per-seed differences, with the pair count, every
    per-seed difference and the leave-one-seed-out range;
  * floor contribution F = C - X, X = C's relaxed full-plan share on the same windows, restricted to windows that are exact
    in both arms AND exact in both the original and the relaxed run of C (the control's own matching rule);
  * coverage = matched windows / planned windows (retained seeds x families x anchors).
Classification (kappa 0, per partition, in this order): inconclusive | kill | survives | weakens. Cells with
kappa != 0 and secondary measures are reported descriptively.

Definitions used in the report:
  * "retained pairs" = seeds that contribute at least one matched window (admissible networks are reported separately);
  * the planned anchors are 0 .. --anchors-1 (default 21), planned families = those seen in the cell;
  * a reading needs F: with no matched relaxed-exact window the cell is inconclusive.
Integrity problems (arm or kappa mismatch, wrong R, duplicate windows or episodes, relax/episode disagreement, a seed both
retained and excluded) are listed in the report and make the exit status 1.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

HP = 10
TOL = 1e-9  # float tolerance on the 10-point margins
MARGIN = 0.10
MIN_PAIRS = 12
MIN_COVERAGE = 0.70
MIN_BASE = 0.30
FAMILIES = ("constant", "step", "event_response")  # planned families, never inferred from the records
ARMS = ("random", "connected", "connected_outlet")
NAME = {"random": "R", "connected": "C", "connected_outlet": "C+O"}


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def arm_of(rec):
    """Read the arm from partition.info.arm in episode records or from the partition string in relax records."""
    part = rec["episode"].get("partition")
    if isinstance(part, str):
        return part
    return ((part or {}).get("info") or {}).get("arm")


def cell_tables(arm, R, kappa, eps, rel, exc, problems, tag, anchors=21):
    """One arm's cell -> windows {(seed, family, t): full}, relaxed {(seed, family, t): (full_orig, full_relaxed)},
    admissible seeds, excluded seeds, families, plus integrity problems appended to `problems`."""
    du = 3 * R
    win, rwin, seeds, fams, node_b, d10 = {}, {}, set(), set(), [], []
    all_keys, dval, rel_keys = set(), {}, set()
    for e in eps:
        ep = e["episode"]
        if ep.get("mode") != "tracking":
            continue
        if ep.get("excluded"):
            problems.append(f"{tag}: excluded record inside episodes.jsonl (seed {ep.get('seed')})")
            continue
        a = arm_of(e)
        if a not in (None, arm) or (a is None and arm != "random"):
            problems.append(f"{tag}: episode seed {ep['seed']} has partition arm {a!r}, directory says {arm!r}")
        if ep.get("regions") != R:
            problems.append(f"{tag}: episode seed {ep['seed']} has {ep.get('regions')} regions, directory says {R}")
        if abs(float((ep.get("regime") or {}).get("kappa", 0.0)) - kappa) > 1e-12:
            problems.append(f"{tag}: episode seed {ep['seed']} has kappa {(ep.get('regime') or {}).get('kappa')}, directory says {kappa}")
        s, f = ep["seed"], ep["family"]
        seeds.add(s)
        fams.add(f)
        node_b += [bool(st.get("node_bound_exec", False)) for st in e.get("steps", [])]
        for w in e["windows"]:
            if w["Hp"] != HP:
                continue
            key = (s, f, w["t"])
            if not 0 <= w["t"] < anchors:
                problems.append(f"{tag}: window {key} has anchor outside 0..{anchors - 1}")
            if key in all_keys:
                problems.append(f"{tag}: duplicate window {key}")
                continue
            all_keys.add(key)
            if w["exact_kind"] == "exact":
                win[key] = (w["d_exact"] == du)
                dval[key] = w["d_exact"]
                d10.append(w["d_exact"])
    seen = collections.Counter((e["episode"]["seed"], e["episode"]["family"]) for e in eps if e["episode"].get("mode") == "tracking"
                               and not e["episode"].get("excluded"))
    for k, n in seen.items():
        if n > 1:
            problems.append(f"{tag}: duplicate episode {k}")
    for r in rel:
        ep = r["episode"]
        if ep.get("mode") != "tracking":
            continue
        if ep.get("regions") != R or abs(float((ep.get("regime") or {}).get("kappa", 0.0)) - kappa) > 1e-12:
            problems.append(f"{tag}: relax record seed {ep.get('seed')} has regions {ep.get('regions')}, kappa {(ep.get('regime') or {}).get('kappa')}")
        ra = arm_of(r)
        if ra is not None and ra != arm:
            problems.append(f"{tag}: relax record seed {ep.get('seed')} has partition arm {ra!r}")
        for w in r["windows"]:
            if w["Hp"] != HP:
                continue
            key = (ep["seed"], ep["family"], w["t"])
            if key in rel_keys:
                problems.append(f"{tag}: duplicate relax window {key}")
                continue
            rel_keys.add(key)
            if w["kind_orig"] == "exact" and (key not in dval or dval[key] != w["d_orig"]):
                problems.append(f"{tag}: relax record disagrees with the episode on window {key} (d_orig {w['d_orig']}, "
                                f"episode {dval.get(key)})")
            if w["kind_orig"] != "exact" and key in dval:
                problems.append(f"{tag}: relax record calls window {key} inexact, the episode calls it exact")
            if w["kind_orig"] == w["kind_relaxed"] == "exact" and key in dval:
                rwin[key] = (w["d_orig"] == du, w["d_relaxed"] == du)
    excluded = {e["episode"]["seed"] for e in exc if e["episode"].get("mode", "tracking") == "tracking"}
    if excluded & seeds:
        problems.append(f"{tag}: seeds both retained and excluded: {sorted(excluded & seeds)}")
    return dict(win=win, rwin=rwin, seeds=seeds, excluded=excluded, fams=fams,
                node_bound=float(np.mean(node_b)) if node_b else None,
                med_d=float(np.median(d10)) if d10 else None, n_exact=len(win))


def per_seed(vals):
    """vals: {(seed, family, t): number} -> {seed: mean}."""
    by = collections.defaultdict(list)
    for (s, _f, _t), v in vals.items():
        by[s].append(float(v))
    return {s: float(np.mean(v)) for s, v in by.items()}


def compare(R_tab, A_tab, anchors, extra_seeds=()):
    """Paired comparison of arm A (C or C+O) against R on matched windows."""
    M1 = [k for k in A_tab["win"] if k in R_tab["win"]]
    rs = per_seed({k: R_tab["win"][k] for k in M1})
    cs = per_seed({k: A_tab["win"][k] for k in M1})
    seeds = sorted(set(rs) & set(cs))
    diffs = {s: cs[s] - rs[s] for s in seeds}
    # F: matched windows that are also exact in both runs of the control for A
    M2 = [k for k in M1 if k in A_tab["rwin"]]
    c2 = per_seed({k: A_tab["rwin"][k][0] for k in M2})
    x2 = per_seed({k: A_tab["rwin"][k][1] for k in M2})
    s2 = sorted(set(c2) & set(x2))
    fseed = {s: c2[s] - x2[s] for s in s2}
    admissible = sorted(A_tab["seeds"] & R_tab["seeds"])
    # planned roster: every seed either arm ran or the roster names, less the networks A excluded (no admissible partition)
    roster = sorted((R_tab["seeds"] | A_tab["seeds"] | set(extra_seeds)) - A_tab["excluded"])
    planned = len(roster) * len(FAMILIES) * anchors
    out = dict(
        roster=roster, admissible=admissible, excluded=sorted(A_tab["excluded"]), pairs=seeds, n_pairs=len(seeds),
        R=float(np.mean([rs[s] for s in seeds])) if seeds else None,
        A=float(np.mean([cs[s] for s in seeds])) if seeds else None,
        D=float(np.mean(list(diffs.values()))) if seeds else None, diffs=diffs,
        n_matched=len(M1), n_planned=planned, coverage=(len(M1) / planned if planned else None),
        F=float(np.mean(list(fseed.values()))) if s2 else None, F_seeds=fseed, n_matched_relax=len(M2),
        X=float(np.mean([x2[s] for s in s2])) if s2 else None,
        A_on_M2=float(np.mean([c2[s] for s in s2])) if s2 else None,
        R_all=float(np.mean(list(per_seed(R_tab["win"]).values()))) if R_tab["win"] else None,
        R_all_n=len({k[0] for k in R_tab["win"]}),
    )
    if len(seeds) >= 2:
        loo = {s: float(np.mean([diffs[t] for t in seeds if t != s])) for s in seeds}
        out["loo"] = loo
        out["loo_min"], out["loo_max"] = min(loo.values()), max(loo.values())
    else:
        out["loo"], out["loo_min"], out["loo_max"] = {}, None, None
    return out


def reading(c):
    """Apply the classification rules in order and return (label, reason)."""
    if c["n_pairs"] < MIN_PAIRS:
        return "inconclusive", f"{c['n_pairs']} retained pairs < {MIN_PAIRS}"
    if c["coverage"] is None or c["coverage"] < MIN_COVERAGE:
        return "inconclusive", f"matched coverage {f2(c['coverage'], '{:.3f}')} < {MIN_COVERAGE:.2f}"
    if c["R"] < MIN_BASE:
        return "inconclusive", f"R share {c['R']:.3f} < {MIN_BASE:.2f}"
    half = c["A"] < c["R"] / 2  # no tolerance: only the 10-point margins carry TOL
    if c["F"] is None:
        if half:
            return "kill", f"arm {c['A']:.3f} < R/2 = {c['R'] / 2:.3f} (F undefined: no window exact in both runs of the control)"
        return "inconclusive", "no matched window exact in both runs of the relaxed control, F undefined"
    if c["F"] < MARGIN - TOL or half:
        why = []
        if c["F"] < MARGIN - TOL:
            why.append(f"F {c['F']:.3f} < {MARGIN:.2f}")
        if half:
            why.append(f"arm {c['A']:.3f} < R/2 = {c['R'] / 2:.3f}")
        return "kill", "; ".join(why)
    if c["D"] >= -MARGIN - TOL and c["loo_min"] is not None and c["loo_min"] >= -MARGIN - TOL:
        return "survives", f"D {c['D']:+.3f}, worst leave-one-out {c['loo_min']:+.3f}, F {c['F']:.3f}"
    why = []
    if c["D"] < -MARGIN - TOL:
        why.append(f"D {c['D']:+.3f} < -{MARGIN:.2f}")
    if c["loo_min"] is None or c["loo_min"] < -MARGIN - TOL:
        why.append(f"leave-one-out minimum {c['loo_min'] if c['loo_min'] is None else format(c['loo_min'], '+.3f')} < -{MARGIN:.2f}")
    return "weakens", "; ".join(why)


def f2(x, s="{:.2f}"):
    return "-" if x is None else s.format(x)


def analyse_grid(G, anchors=21, extra_seeds=()):
    problems, cells = [], []
    kdirs = sorted({os.path.basename(p) for p in glob.glob(os.path.join(G, "*", "k*"))})
    for kd in kdirs:
        try:
            kappa = float(kd[1:])
        except ValueError:
            problems.append(f"unreadable kappa directory {kd}")
            continue
        Rs = sorted({int(os.path.basename(p)[3:]) for p in glob.glob(os.path.join(G, "*", kd, "12-*")) if os.path.basename(p)[3:].isdigit()},
                    reverse=True)
        for R in Rs:
            tabs = {}
            for arm in ARMS:
                d = os.path.join(G, arm, kd, f"12-{R}")
                if not os.path.isdir(d):
                    continue
                tag = f"{arm}/{kd}/12-{R}"
                tabs[arm] = cell_tables(arm, R, kappa, load(os.path.join(d, "episodes.jsonl")), load(os.path.join(d, "relax.jsonl")),
                                        load(os.path.join(d, "excluded.jsonl")), problems, tag, anchors)
            if "random" not in tabs:
                if tabs:
                    problems.append(f"{kd}/12-{R}: no random arm to pair against")
                continue
            for arm in ("connected", "connected_outlet"):
                if arm in tabs:
                    c = compare(tabs["random"], tabs[arm], anchors, extra_seeds)
                    lab, why = reading(c) if kappa == 0.0 else ("described only", "kappa != 0")
                    cells.append(dict(kappa=kappa, R=R, arm=arm, cmp=c, reading=lab, why=why,
                                      sec=dict(node_bound_R=tabs["random"]["node_bound"], node_bound_A=tabs[arm]["node_bound"],
                                               med_d_R=tabs["random"]["med_d"], med_d_A=tabs[arm]["med_d"])))
    return cells, problems


def render(cells, problems, G, anchors):
    L = ["# Connected regions report tables", "",
         f"Source: `{G}` (generated by `experiments/connected_report.py`). Tracking, H' = 10, "
         f"full plan = d = 3R, matched windows, {anchors} planned anchors.", "",
         "Reading rules are applied at kappa 0 only; other cells are described. The 10-point margin is descriptive, not a test. "
         "Noise-aware strength share, outlet/regional composition, bands results and floor attribution are separate passes and not in this file. "
         "Choices fixed here: a retained pair is a seed with at least one matched window; planned windows = roster seeds (every seed either arm "
         "ran, less the networks the arm excluded) x 3 families x planned anchors, so a missing family or seed lowers coverage; arm share and "
         "D use windows exact in both arms (R and arm shares are on those windows); F uses the subset of those windows that is also exact in "
         "both runs of the arm's relaxed control (arm share on F windows is shown separately); half-baseline, coverage and baseline "
         "thresholds are exact, the 10-point margins carry a 1e-9 float tolerance; a cell with no F can still be a kill on the half-baseline "
         "rule.", ""]
    L += ["## Readings", "", "| kappa | partition | arm | admissible networks | excluded | retained pairs | R share | arm share | D = arm - R | "
          "leave-one-out D | arm share on F windows | X (relaxed, same windows) | F = arm on F windows - X | coverage | reading | why |",
          "|" + "---|" * 16]
    for c in cells:
        m = c["cmp"]
        L.append(f"| {c['kappa']:g} | 12/{c['R']} | {NAME[c['arm']]} | {len(m['admissible'])} | {len(m['excluded'])} | {m['n_pairs']} | "
                 f"{f2(m['R'], '{:.3f}')} | {f2(m['A'], '{:.3f}')} | {f2(m['D'], '{:+.3f}')} | "
                 f"{f2(m['loo_min'], '{:+.3f}')} to {f2(m['loo_max'], '{:+.3f}')} | {f2(m['A_on_M2'], '{:.3f}')} | "
                 f"{f2(m['X'], '{:.3f}')} | {f2(m['F'], '{:+.3f}')} | "
                 f"{m['n_matched']}/{m['n_planned']} = {f2(m['coverage'], '{:.3f}')} | **{c['reading']}** | {c['why']} |")
    L += ["", "## Per-seed differences (arm - R, matched windows)", ""]
    for c in cells:
        m = c["cmp"]
        L.append(f"- kappa {c['kappa']:g}, 12/{c['R']}, {NAME[c['arm']]}: " +
                 (", ".join(f"{s}: {d:+.3f}" for s, d in sorted(m["diffs"].items())) or "none") +
                 f". Windows in F: {m['n_matched_relax']}. R share on all its admissible networks {f2(m['R_all'])} (n {m['R_all_n']}).")
    L += ["", "## Secondary (described)", "", "| kappa | partition | arm | node-bound share R / arm | median d at H' = 10, R / arm |", "|---|---|---|---|---|"]
    for c in cells:
        s = c["sec"]
        L.append(f"| {c['kappa']:g} | 12/{c['R']} | {NAME[c['arm']]} | {f2(s['node_bound_R'])} / {f2(s['node_bound_A'])} | "
                 f"{f2(s['med_d_R'], '{:.1f}')} / {f2(s['med_d_A'], '{:.1f}')} |")
    L += ["", "## Integrity", ""] + ([f"- {p}" for p in problems] if problems else ["No problems found."])
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--anchors", type=int, default=21)
    ap.add_argument("--seed-list", default=None, help="planned seeds, e.g. 100-115 (a seed with no records in either arm counts as planned)")
    a = ap.parse_args(argv)
    if a.anchors < 1:
        ap.error("--anchors must be at least 1")
    extra = []
    for part in (a.seed_list or "").split(","):
        if part:
            lo, _, hi = part.partition("-")
            extra += range(int(lo), int(hi or lo) + 1)
    G = os.path.expanduser(a.grid)
    cells, problems = analyse_grid(G, a.anchors, extra)
    if not cells:
        problems.append("no cells found")
    txt = render(cells, problems, G, a.anchors)
    open(os.path.join(G, "connected_report.md"), "w").write(txt)
    json.dump(dict(cells=cells, problems=problems), open(os.path.join(G, "connected_report.json"), "w"), indent=1, default=str)
    print(txt)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
