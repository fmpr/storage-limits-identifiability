"""Compare noise-aware full-plan identification with an outlet reserve and with the connected-region baseline.

On matched smooth windows with strengths, report the noise-aware and exact shares. Count switching windows excluded
from that comparison by family and anchor band.

Usage: python experiments/outlets_strength.py --grid results/outlets --base results/connected
            [--reserve 300] [--anchors 21] [--seed-list 100-115]  -> <grid>/outlets_strength.md, outlets_strength.json
        exit status 1 if any integrity problem.
Definitions shared with sweep_strength_report.py:
  * complete window = method "smooth" and exact_kind "exact" (tracking, H' = 10);
  * strengths g = the window's float strengths, or, where the float spectrum was unreliable (strength None), the exact route's
    (strength_exact.jsonl); a complete window with neither is "missing";
  * N(1) = #{g >= cap_median / ref_median}, per episode; noise-aware full plan = N(1) == 3R. The reserve arm's ref_median is the
    UNSHIFTED one (the episode record stores it so), so both arms use the same scale.
Matched windows = (seed, family, anchor) complete with strengths in BOTH arms; per-seed share = mean over the seed's matched
windows, arm share = mean of per-seed shares, all in exact fractions; Q_N = reserve / baseline noise-aware share.
Integrity: strength rows carry fingerprint_ok, the source fingerprint of their episode, and the arm's reserve; episodes must be the
reserve arm's (reserve == M) and the baseline's (no reserve); a window or strength row seen twice is a problem.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from fractions import Fraction as Fr

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from connected_report import FAMILIES, HP, load  # noqa: E402

CELLS = (("connected", 6), ("connected", 4), ("connected_outlet", 4), ("random", 6), ("random", 4))
NAME = {"random": "R", "connected": "C", "connected_outlet": "C+O"}
BANDS = (("0-6", 0, 6), ("7-13", 7, 13), ("14-20", 14, 20))


def cell(d, M, tag, anchors, problems):
    """-> dict(win {(seed, family, t): dict(full_ex, full_n, d, n1)}, counts, integrity problems appended)."""
    eps, rows = load(os.path.join(d, "episodes.jsonl")), load(os.path.join(d, "strength_exact.jsonl"))
    from episodes import partition_of
    fp, rsv, seen_e, cfg, dexact, dropped = {}, {}, set(), {}, {}, set()
    for e in eps:
        E = e["episode"]
        if E.get("mode") != "tracking" or E.get("excluded"):
            continue
        k = (E["seed"], E["family"])
        if k in seen_e:
            problems.append(f"{tag}: duplicate episode {k}")
        seen_e.add(k)
        fp[k] = E.get("fingerprint")
        cfg[k] = dict(config=E.get("config"), regions=E.get("regions"), nodes=E.get("nodes"), partition=partition_of(E))
        for w in e["windows"]:
            dexact[(E["seed"], E["family"], w["t"], w["Hp"])] = w["d_exact"]
        rsv[k] = (E.get("regime") or {}).get("outlet_reserve")
        if rsv[k] != M:
            problems.append(f"{tag}: episode {k} has reserve {rsv[k]!r}, expected {M!r}")
    ex = {}
    for r in rows:
        E = r["episode"]
        if E.get("mode") != "tracking":  # the connected-region baseline's strength file also holds bands-mode rows; not read here
            continue
        k = (E["seed"], E["family"])
        key5 = (E["seed"], E["family"], E["mode"], r["t"], r["Hp"])
        if key5 in ex or key5 in dropped:
            problems.append(f"{tag}: duplicate strength row {key5}")
            ex.pop(key5, None)
            dropped.add(key5)
            continue
        why = []
        if k not in fp:
            why.append("no episode")
        else:
            if E.get("source_fingerprint") != fp[k]:
                why.append("computed from another first-pass episode (source fingerprint differs)")
            for f_ in ("config", "regions", "nodes"):
                if E.get(f_) != cfg[k].get(f_):
                    why.append(f"{f_} {E.get(f_)!r} is not the episode's {cfg[k].get(f_)!r}")
            if E.get("partition") != cfg[k]["partition"]:
                why.append(f"partition {E.get('partition')!r} is not the episode's {cfg[k]['partition']!r}")
            dw = dexact.get((E["seed"], E["family"], r["t"], r["Hp"]))
            if dw is None or r.get("d_exact") != dw:
                why.append(f"d_exact {r.get('d_exact')} is not the window's {dw}")
        if E.get("fingerprint_ok") is not True:
            why.append("its own rebuild did not match (fingerprint_ok)")
        if E.get("outlet_reserve", None) != M:
            why.append(f"reserve {E.get('outlet_reserve')!r}, expected {M!r}")
        if len(r.get("strength_exact") or []) != r.get("d_exact"):
            why.append(f"{len(r.get('strength_exact') or [])} strengths for d_exact {r.get('d_exact')}")
        if r.get("rank_F") != r.get("d_exact"):
            why.append(f"rank_F {r.get('rank_F')} != d_exact {r.get('d_exact')}")
        if why:  # flagged rows are never used
            problems.append(f"{tag}: strength row {key5} dropped: " + "; ".join(why))
            dropped.add(key5)
            continue
        ex[key5] = r
    win, n_tot, n_red, n_miss, n_exr, n_exact = {}, 0, 0, 0, 0, 0
    for e in eps:
        E = e["episode"]
        if E.get("mode") != "tracking" or E.get("excluded"):
            continue
        R = E["regions"]
        c = E["cap_median"] / E["ref_median"]
        for w in e["windows"]:
            if w["Hp"] != HP:
                continue
            n_tot += 1
            if w["exact_kind"] == "exact":
                n_exact += 1
            if w.get("method") != "smooth" or w["exact_kind"] != "exact":
                n_red += 1
                continue
            xr = ex.get((E["seed"], E["family"], "tracking", w["t"], HP))
            g = w.get("strength")
            if g is None:
                if xr is None:
                    n_miss += 1
                    continue
                g = xr["strength_exact"]
                n_exr += 1
            g = np.asarray(g, dtype=float)
            if g.size != w["d_exact"]:
                problems.append(f"{tag}: window {(E['seed'], E['family'], w['t'])} has {g.size} strengths for d_exact {w['d_exact']}; not counted")
                continue
            n1 = int(np.sum(g >= c))
            win[(E["seed"], E["family"], w["t"])] = dict(full_ex=(w["d_exact"] == 3 * R), full_n=(n1 == 3 * R), d=w["d_exact"], n1=n1)
    return dict(win=win, n_tot=n_tot, n_exact=n_exact, n_reduced=n_red, n_missing=n_miss, n_exact_route=n_exr, n_strength_rows=len(rows))


def per_seed(vals):
    by = collections.defaultdict(list)
    for (s, _f, _t), v in vals.items():
        by[s].append(Fr(int(bool(v))))
    return {s: sum(v) / len(v) for s, v in by.items()}


def share(M1, tab, field):
    ps = per_seed({k: tab[k][field] for k in M1})
    return ps


def compare(B, R_, field, keys=None):
    M1 = sorted(k for k in R_["win"] if k in B["win"] and (keys is None or k in keys))
    bs, rs = share(M1, B["win"], field), share(M1, R_["win"], field)
    seeds = sorted(set(bs) & set(rs))
    bm = sum(bs[s] for s in seeds) / len(seeds) if seeds else None
    rm = sum(rs[s] for s in seeds) / len(seeds) if seeds else None
    return dict(n_windows=len(M1), n_pairs=len(seeds), base=bm, reserve=rm, Q=(rm / bm if seeds and bm else None),
                diffs={s: rs[s] - bs[s] for s in seeds})


def flt(x):
    return None if x is None else float(x)


def analyse(G, BASE, M, anchors, roster_extra):
    problems, out = [], []
    for arm, R in CELLS:
        sub = os.path.join(arm, "k0.0", f"12-{R}")
        tag = f"{arm}/k0.0/12-{R}"
        dg, db = os.path.join(G, sub), os.path.join(BASE, sub)
        if not (os.path.isdir(dg) and os.path.isdir(db)):
            problems.append(f"{tag}: cell directory missing in the reserve grid or the baseline")
            continue
        Rt, Bt = cell(dg, M, "reserve " + tag, anchors, problems), cell(db, None, "baseline " + tag, anchors, problems)
        roster = set(roster_extra) if roster_extra else {k[0] for k in list(Rt["win"]) + list(Bt["win"])}
        for t_ in (Rt, Bt):  # windows outside the planned grid never count
            t_["win"] = {k: v for k, v in t_["win"].items() if k[0] in roster and k[1] in FAMILIES and 0 <= k[2] < anchors}
        c = dict(arm=arm, R=R, n_roster=len(roster), planned=len(roster) * len(FAMILIES) * anchors,
                 coverage={a: {k: v for k, v in t.items() if k != "win"} for a, t in (("baseline", Bt), ("reserve", Rt))})
        c["noise_aware"], c["exact_same_subset"] = compare(Bt, Rt, "full_n"), compare(Bt, Rt, "full_ex")
        both = set(k for k in Rt["win"] if k in Bt["win"])
        c["matched_with_strengths"] = len(both)
        c["by_family"] = {f: dict(noise_aware=compare(Bt, Rt, "full_n", {k for k in both if k[1] == f}),
                                  exact=compare(Bt, Rt, "full_ex", {k for k in both if k[1] == f})) for f in FAMILIES}
        c["by_anchor"] = {n: dict(noise_aware=compare(Bt, Rt, "full_n", {k for k in both if lo <= k[2] <= hi}),
                                  exact=compare(Bt, Rt, "full_ex", {k for k in both if lo <= k[2] <= hi})) for n, lo, hi in BANDS}
        out.append(c)
    return out, sorted(set(problems))


def render(cells, problems, G, BASE, M):
    f3 = lambda x: "n/a" if x is None else f"{float(x):.3f}"  # noqa: E731
    L = ["# Outlets kept off their floors: noise-aware full-plan share (described)", "",
         f"Reserve arm `{G}` (M = {M:g}) against the connected-regions baseline `{BASE}`, kappa 0, tracking, H' = 10, N(1) = 3R on matched "
         "windows that are smooth, exact and have strengths in both arms. Exact shares are fractions of the same windows. "
         "Generated by `experiments/outlets_strength.py`.", "",
         "## Coverage", "", "| partition | arm | H'=10 windows | exact | reduced / switching (left out) | complete, no strengths | strengths from exact route | matched with strengths |",
         "|---|---|---|---|---|---|---|---|"]
    for c in cells:
        for a in ("baseline", "reserve"):
            v = c["coverage"][a]
            L.append(f"| 12/{c['R']} {NAME[c['arm']]} | {a} | {v['n_tot']} | {v['n_exact']} | {v['n_reduced']} | {v['n_missing']} | "
                     f"{v['n_exact_route']} | {c['matched_with_strengths']} of {c['planned']} planned (roster before exclusions) |")
    L += ["", "## Noise-aware share against the exact share on the same windows", "",
          "| partition | windows | pairs | baseline N(1)=3R | reserve N(1)=3R | Q_N | baseline exact | reserve exact | Q exact |", "|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        n, e = c["noise_aware"], c["exact_same_subset"]
        L.append(f"| 12/{c['R']} {NAME[c['arm']]} | {n['n_windows']} | {n['n_pairs']} | {f3(n['base'])} | {f3(n['reserve'])} | {f3(n['Q'])} | "
                 f"{f3(e['base'])} | {f3(e['reserve'])} | {f3(e['Q'])} |")
    for title, key in (("By family", "by_family"), ("By anchor band (interior nodes take time to fill)", "by_anchor")):
        L += ["", f"## {title}", "", "| partition | group | windows | baseline noise-aware | reserve noise-aware | baseline exact | reserve exact |", "|---|---|---|---|---|---|---|"]
        for c in cells:
            for g, v in c[key].items():
                n, e = v["noise_aware"], v["exact"]
                L.append(f"| 12/{c['R']} {NAME[c['arm']]} | {g} | {n['n_windows']} | {f3(n['base'])} | {f3(n['reserve'])} | {f3(e['base'])} | {f3(e['reserve'])} |")
    L += ["", "## Integrity", ""] + ([f"- {p}" for p in problems] if problems else ["No problems found."])
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--reserve", type=float, default=300.0)
    ap.add_argument("--anchors", type=int, default=21)
    ap.add_argument("--seed-list", default="100-115")
    a = ap.parse_args(argv)
    extra = []
    for part in (a.seed_list or "").split(","):
        if part:
            lo, _, hi = part.partition("-")
            extra += range(int(lo), int(hi or lo) + 1)
    G, BASE = os.path.expanduser(a.grid), os.path.expanduser(a.base)
    cells, problems = analyse(G, BASE, a.reserve, a.anchors, extra)
    if not cells:
        problems.append("no cells found")
    txt = render(cells, problems, G, BASE, a.reserve)
    open(os.path.join(G, "outlets_strength.md"), "w").write(txt)
    json.dump(dict(cells=cells, problems=problems), open(os.path.join(G, "outlets_strength.json"), "w"), indent=1, default=lambda x: float(x))
    print(txt)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
