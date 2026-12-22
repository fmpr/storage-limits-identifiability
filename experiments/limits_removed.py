"""Recompute plan identification at logged inputs after removing selected node storage bounds.

At the logged states, forecasts and plans of a grid episode, re-solve each executor call without the selected
s_lo/s_hi rows and classify the counterfactual action map exactly. Recompute the certified current-plan count at
each H' in HPS_CTRL and compare it with the original episode at the same (t, H').

Usage: python experiments/limits_removed.py --grid results/sweep/k0.0/12-4 [--procs 14] [--release all]

--release names which node rows are released: all (default: every s_lo / s_hi row),
interior (every interior-node row, outlet rows kept), outlet_ceiling (outlet s_hi only), outlet_floor (outlet s_lo only). A
partial release writes relax_<name>.jsonl and relax_<name>.md. The default writes relax.jsonl and relax.md.
Released rows are removed from the exact system. The constraint block retains its shape and a row map records the
original indices of the rows kept.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from core import ANCHORS, selections  # noqa: E402
from exact import (Ambiguous, certified_kernel, exact_point, lift, network_pqp, rank_q,  # noqa: E402
                       sources, window_identification)
from episodes import assert_one_reserve, check_fingerprint, make_episode, partition_of, reserve_of, step_models  # noqa: E402
from rhplan.rollout import forecast  # noqa: E402

HPS_CTRL = (1, 3, 10)
DROP = ("s_lo", "s_hi")
RELEASES = ("all", "interior", "outlet_ceiling", "outlet_floor")


def release_spec(inst, release):
    """(drop, release) arguments of network_pqp for a named release."""
    if release == "all":
        return DROP, None
    outl = sorted({int(v) for v in np.asarray(inst.outlet_nodes, int)})
    interior = [i for i in range(int(inst.n_nodes)) if i not in set(outl)]
    spec = {"interior": {"s_lo": interior, "s_hi": interior}, "outlet_ceiling": {"s_hi": outl},
            "outlet_floor": {"s_lo": outl}}[release]
    return (), spec


def classify_relaxed(inst, cfg, s, x, u, release="all"):
    drop, rel = release_spec(inst, release)
    P = network_pqp(inst, cfg, s, x, u, drop=drop, release=rel)
    return P, exact_point(P)


def window_count(scs, cfg, t, Hp, R, d_u):
    """Certified identified current-plan dimension for steps t..t+Hp-1; ('exact' | 'lower_bound')."""
    Es, cols, cur = selections(cfg, t, Hp, R)
    models = step_models(scs, d_u)
    dropped = any(sc.status == "unresolved" for sc in scs)
    if all(len(m) == 1 for m in models):
        Mq = [row for m, E in zip(models, Es) for row in lift(m[0][0], sources(E))]
        K, _ = certified_kernel(Mq, int(cols.size))
        src0 = [int(np.flatnonzero(Es[0][k])[0]) for k in range(d_u)]
        return d_u - rank_q([[k[c] for c in src0] for k in K], d_u), "lower_bound" if dropped else "exact"
    try:
        return window_identification(models, Es)["d_cur"], "lower_bound" if dropped else "exact"
    except Ambiguous:
        return window_identification([[(J, []) for J, _ in m] for m in models], Es)["d_lb"], "lower_bound"


def run(task):
    rec, release = task if isinstance(task, tuple) else (task, "all")  # a bare record is the all-node release
    E = rec["episode"]
    t0 = time.time()
    inst, cfg, sched, rcfg, ep = make_episode(E["seed"], E["family"], E["config"], E["mode"], E["nodes"],
                                              E["regions"], E.get("nested", False), E.get("regime"))
    fp_ok = check_fingerprint(E, inst, sched, ep)  # refuses a rebuild that differs from the first pass
    R, d_u = inst.n_regions, cfg.n_blocks * inst.n_regions
    T_eff = int(ep.actions.shape[0])
    scs = []
    for t in range(T_eff):
        x = forecast(inst, t, cfg.horizon, rcfg.events)
        scs.append(classify_relaxed(inst, cfg, ep.states[t], x, sched.plan_at(t, cfg), release)[1])
    orig = {(w["t"], w["Hp"]): w for w in rec["windows"]}
    wins = []
    for t in ANCHORS:
        for Hp in HPS_CTRL:
            if t + Hp > T_eff or (t, Hp) not in orig:
                continue
            d, kind = window_count(scs[t:t + Hp], cfg, t, Hp, R, d_u)
            o = orig[(t, Hp)]
            wins.append(dict(t=t, Hp=Hp, d_relaxed=d, kind_relaxed=kind, d_orig=o["d_exact"], kind_orig=o["exact_kind"]))
    st = collections.Counter(sc.status for sc in scs)
    return dict(episode={**{k: E[k] for k in ("seed", "family", "mode", "config", "nodes", "regions")},
                         "nested": E.get("nested", False), "regime": E.get("regime"),
                         "partition": partition_of(E), "fingerprint_ok": fp_ok, "release": release,
                         "outlet_reserve": reserve_of(E), "source_fingerprint": E.get("fingerprint")},
                steps_relaxed=dict(st), windows=wins, wall_s=round(time.time() - t0, 1))


def summarise(res, title):
    L = [f"# {title}", "", "Node storage rows removed at the logged data (counterfactual executor). Medians over "
         "windows; P2 counts over anchors with both H' = 1 and 10 exact.", "",
         "| mode | config | steps relaxed (status counts) | H' | d original | d relaxed |", "|---|---|---|---|---|---|"]
    for mode in sorted({r["episode"]["mode"] for r in res}):
        for cfgn in sorted({r["episode"]["config"] for r in res}):
            rs = [r for r in res if r["episode"]["mode"] == mode and r["episode"]["config"] == cfgn]
            if not rs:
                continue
            st = collections.Counter()
            for r in rs:
                st.update(r["steps_relaxed"])
            for Hp in HPS_CTRL:
                ws = [w for r in rs for w in r["windows"] if w["Hp"] == Hp]
                L.append(f"| {mode} | {cfgn} | {dict(st)} | {Hp} | {np.median([w['d_orig'] for w in ws]):.0f} | "
                         f"{np.median([w['d_relaxed'] for w in ws]):.0f} |")
            g = collections.Counter()
            for r in rs:
                by = {(w["t"], w["Hp"]): w for w in r["windows"]}
                for (t, h), a in by.items():
                    if h != 1 or (t, 10) not in by:
                        continue
                    b = by[(t, 10)]
                    for which in ("orig", "relaxed"):
                        if a[f"kind_{which}"] == b[f"kind_{which}"] == "exact":
                            g[(which, "gain" if b[f"d_{which}"] > a[f"d_{which}"] else "flat")] += 1
                        else:
                            g[(which, "undecided")] += 1
            L.append(f"| {mode} | {cfgn} | P2 H' 1 -> 10: original gain/flat/undecided "
                     f"{g[('orig', 'gain')]}/{g[('orig', 'flat')]}/{g[('orig', 'undecided')]}; relaxed "
                     f"{g[('relaxed', 'gain')]}/{g[('relaxed', 'flat')]}/{g[('relaxed', 'undecided')]} | | | |")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--release", default="all", choices=RELEASES, help="which node rows to release (default: all)")
    ap.add_argument("--out", default=None, help="directory for the output files (default: the grid itself; the baseline's "
                    "outlet-floor control goes elsewhere to preserve the logged baseline grid)")
    ap.add_argument("--tracking-only", action="store_true", help="skip bands-mode records (the baseline's outlet-floor control reads tracking only)")
    ap.add_argument("--force", action="store_true", help="overwrite a finished relax.jsonl (refused by default)")
    a = ap.parse_args()
    stem = "relax" if a.release == "all" else f"relax_{a.release}"
    outdir = a.out or a.grid
    os.makedirs(outdir, exist_ok=True)
    _prev = os.path.join(outdir, f"{stem}.jsonl")
    if not a.force and os.path.exists(_prev) and os.path.getsize(_prev) > 0:
        sys.exit(f"{_prev} exists and is not empty: refusing to overwrite a finished control (use --force)")
    recs = [json.loads(l) for l in open(os.path.join(a.grid, "episodes.jsonl"))]
    arms = {partition_of(r["episode"]) for r in recs}
    assert len(arms) <= 1, f"{a.grid} mixes partition arms {arms}: one arm per cell directory"
    assert_one_reserve(recs, a.grid)
    recs = [r for r in recs if not r["episode"].get("excluded")]  # networks without an admissible partition
    if a.tracking_only:
        recs = [r for r in recs if r["episode"].get("mode") == "tracking"]
    out = open(os.path.join(outdir, f"{stem}.jsonl"), "w")
    res = []
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(run, [(r, a.release) for r in recs])):
            res.append(r)
            out.write(json.dumps(r) + "\n")
            out.flush()
            print(f"[{i + 1}/{len(recs)}] {r['episode']} {time.time() - t0:.0f}s", flush=True)
    s = summarise(res, f"Bound-relaxation control: {a.grid}")
    open(os.path.join(outdir, f"{stem}.md"), "w").write(s + "\n")
    print(s)
