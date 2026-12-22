"""Compare exact full-plan identification with an outlet reserve and with the connected-region baseline.

Usage: python experiments/outlets_report.py --grid results/outlets --base results/connected
            [--base-controls results/outlets-base-controls] [--reserve 300] [--anchors 21] [--seed-list 100-115]
        -> <grid>/outlets_report.md, outlets_report.json   (exit status 1 if any integrity problem)
Layout: <grid>/<arm>/k0.0/12-<R>/{episodes,relax,relax_interior,relax_outlet_ceiling,excluded}.jsonl (reserve arm);
        <base>/<arm>/k0.0/12-<R>/{episodes,relax,excluded}.jsonl (connected-region baseline);
        <base-controls>/<arm>/k0.0/12-<R>/relax_outlet_floor.jsonl (baseline outlet floors alone released).
The noise-aware share is a separate script (outlets_strength.py).

Metric (tracking, H' = 10, full plan = exact_kind "exact" and d_exact == 3R): matched windows = the same (seed, family, anchor)
exact in both arms; per-seed shares, arm share = mean of per-seed shares; Q = reserve share / baseline share with every
leave-one-seed-out Q; paired transition counts; control shares on their own subsets (windows matched AND exact in both runs of
the control): F = reserve - X, F_int = reserve - X_int, F_oc = reserve - X_oc, baseline F_of = baseline - X_of.
All shares, Q and every threshold comparison use exact fractions. The thresholds 0.30, 0.10 and 0.50 are inclusive
where used as cutoffs, and "below half" is strict.
Readings, in order, read cells only (connected 12/6, connected 12/4, connected+outlet 12/4; random cells described):
invalid | inconclusive | depends on reachable outlet floors | anomaly | survives (+ which limits) | partly dependent.
Coverage and bounds: a retained pair is a seed with at least one matched window; planned windows = roster x 3 families x anchors
(roster = seeds either arm ran or --seed-list names (default 100-115), less the networks an arm excluded); the
all-window bounds are POOLED shares over planned windows (unresolved counted as full / as not full); rule 2 vetoes when the
reserve bounds straddle 0.10 or the Q bounds (reserve over baseline bounds) straddle 0.5; the Q veto
is applied after rules 3 and 4, the only place it can change the reading; "invalid" covers every integrity problem of the cell (both
arms, controls, pairing), not only the reserve gate. Which limits: interior carries it if X_int is usable and below half the
reserve share on its subset; outlet ceilings carry it if X_oc is usable and below half and X_int is usable and not; jointly if both
are usable and neither is; else "which limits: inconclusive". Usable = at least 12 retained pairs and half the matched windows.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for rhplan (core)
from connected_report import FAMILIES, HP, cell_tables, load  # noqa: E402
from paths import results  # noqa: E402

RES_MIN = Fr(1, 10)   # reserve-share floor (rules 3, 4, 6)
Q_MIN = Fr(1, 2)      # Q threshold (rule 5)
F_MIN = Fr(1, 10)     # F threshold (rules 4, 5)
MIN_PAIRS = 12
MIN_COVERAGE = Fr(7, 10)
MIN_BASE = Fr(3, 10)
MIN_CTRL_FRAC = Fr(1, 2)
READ_CELLS = (("connected", 6), ("connected", 4), ("connected_outlet", 4))
DESCRIBED_CELLS = (("random", 6), ("random", 4))
CONTROLS = (("X", "relax", "all"), ("X_int", "relax_interior", "interior"), ("X_oc", "relax_outlet_ceiling", "outlet_ceiling"))
NAME = {"random": "R", "connected": "C", "connected_outlet": "C+O"}


def f2(x, fmt="{:.2f}"):
    return "n/a" if x is None else fmt.format(float(x))


def per_seed(vals):
    """{(seed, family, t): bool} -> {seed: exact fraction of True}."""
    by = collections.defaultdict(list)
    for (s, _f, _t), v in vals.items():
        by[s].append(Fr(int(bool(v))))
    return {s: sum(v) / len(v) for s, v in by.items()}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def ctl_table(arm, R, eps, rel, exc, release, M, problems, tag, anchors):
    """The relaxed control's (full_orig, full_relaxed) per window, checked against the episodes it claims to rebuild. A control
    record is refused (its windows dropped, a problem raised) if its source fingerprint is not the episode's, its own rebuild did
    not match, or its reserve / release is not the expected one; a window whose original dimension disagrees with the episode's is
    dropped too and excluded from F."""
    epfp, dval, epcfg = {}, {}, {}
    for e in eps:
        E = e["episode"]
        if E.get("mode") == "tracking" and not E.get("excluded"):
            epfp[(E["seed"], E["family"])] = E.get("fingerprint")
            epcfg[(E["seed"], E["family"])] = {f_: E.get(f_) for f_ in ("regime", "config", "mode", "nodes", "regions", "nested")}
            for w in e["windows"]:
                if w["Hp"] == HP and w["exact_kind"] == "exact":
                    dval[(E["seed"], E["family"], w["t"])] = w["d_exact"]
    scratch = []
    tab = cell_tables(arm, R, 0.0, eps, rel, exc, scratch, tag, anchors)
    problems += [p for p in scratch if "relax" in p]
    bad_rec, bad_win = set(), set()
    for r in rel:
        ep = r["episode"]
        k = (ep.get("seed"), ep.get("family"))
        why = []
        if ep.get("release") != release:
            why.append(f"release {ep.get('release')!r}, expected {release!r}")
        if ep.get("outlet_reserve", "missing") != M:
            why.append(f"reserve {ep.get('outlet_reserve', 'missing')!r}, expected {M!r}")
        if ep.get("partition") != arm:
            why.append(f"partition {ep.get('partition')!r}, the cell is {arm!r}")
        if ep.get("fingerprint_ok") is not True:
            why.append(f"its own rebuild did not match the logged episode (fingerprint_ok {ep.get('fingerprint_ok')!r})")
        if k in epcfg:
            for f_, v in epcfg[k].items():
                if ep.get(f_) != v:
                    why.append(f"{f_} {ep.get(f_)!r} is not the episode's {v!r}")
        if k not in epfp:
            why.append("no such episode in the grid")
        elif ep.get("source_fingerprint") is None or ep.get("source_fingerprint") != epfp[k]:
            why.append("source fingerprint is not the episode's (stale control)")
        if why:
            bad_rec.add(k)
            problems.append(f"{tag}: control record seed {k[0]} {k[1]}: " + "; ".join(why))
        for w in r["windows"]:
            if w["Hp"] == HP and w["kind_orig"] == "exact" and (k[0], k[1], w["t"]) in dval and dval[(k[0], k[1], w["t"])] != w["d_orig"]:
                bad_win.add((k[0], k[1], w["t"]))
    return {key: v for key, v in tab["rwin"].items() if (key[0], key[1]) not in bad_rec and key not in bad_win}


def share_on(keys, pairs):
    """Per-seed means of pairs[key][i] over keys, arm mean, seeds."""
    out = []
    for i in (0, 1):
        ps = per_seed({k: pairs[k][i] for k in keys})
        out.append((ps, mean(ps.values())))
    return out


def control_summary(M1, rwin, n_matched):
    """F-type summary on the windows matched in the main comparison AND exact in both runs of the control."""
    M2 = [k for k in M1 if k in rwin]
    (cs, cm), (xs, xm) = share_on(M2, rwin)
    seeds = sorted(set(cs) & set(xs))
    f = {s: cs[s] - xs[s] for s in seeds}
    return dict(n_windows=len(M2), n_pairs=len(seeds), frac_of_matched=(Fr(len(M2), n_matched) if n_matched else None),
                arm=mean(cs[s] for s in seeds), X=mean(xs[s] for s in seeds), F=mean(f.values()), F_seeds=f)


def usable(c):
    return (c is not None and c["F"] is not None and c["n_pairs"] >= MIN_PAIRS and c["frac_of_matched"] is not None
            and c["frac_of_matched"] >= MIN_CTRL_FRAC)


def pooled_bounds(tab, roster, anchors):
    planned = len(roster) * len(FAMILIES) * anchors
    keys = {(s, f, t) for s in roster for f in FAMILIES for t in range(anchors)}
    full = sum(1 for k in keys if tab["win"].get(k) is True)
    notfull = sum(1 for k in keys if tab["win"].get(k) is False)
    unres = planned - full - notfull
    return dict(planned=planned, full=full, exact_not_full=notfull, unresolved=unres,
                lo=(Fr(full, planned) if planned else None), hi=(Fr(full + unres, planned) if planned else None))


def straddles(lo, hi, thr):
    """True if the all-window bounds put the share on both sides of thr (below thr at the low end, at or above it at the high end)."""
    return lo is not None and hi is not None and lo < thr <= hi


def ledger(tab, roster, anchors):
    """Planned windows split into recorded and missing; missing split into 'no episode record', 'episode terminated before the
    window' and 'other'. Recorded windows are split exact / not exact."""
    planned = {(s, f, t) for s in roster for f in FAMILIES for t in range(anchors)}
    rec, have, term = set(), set(), set()
    for e in tab["eps"]:
        E = e["episode"]
        if E.get("mode") != "tracking" or E.get("excluded"):
            continue
        have.add((E["seed"], E["family"]))
        if E.get("terminated_at") is not None:
            term.add((E["seed"], E["family"]))
        rec |= {(E["seed"], E["family"], w["t"]) for w in e["windows"] if w["Hp"] == HP}
    miss = planned - rec
    no_ep = {k for k in miss if (k[0], k[1]) not in have}
    tm = {k for k in miss - no_ep if (k[0], k[1]) in term}
    return dict(planned=len(planned), recorded=len(planned & rec), exact=len([k for k in planned if k in tab["win"]]),
                missing=len(miss), no_episode=len(no_ep), terminated=len(tm), other_missing=len(miss) - len(no_ep) - len(tm))


def compare(B, Rs, roster, anchors, ctl, base_of):
    """B: baseline cell tables, Rs: reserve cell tables, ctl: {name: rwin of the reserve arm or None if missing}, base_of: rwin of
    the baseline's X_of (None if the file is missing)."""
    planned_keys = {(s_, f_, t_) for s_ in roster for f_ in FAMILIES for t_ in range(anchors)}
    M1 = sorted(k for k in Rs["win"] if k in B["win"] and k in planned_keys)  # never a window outside the planned grid
    bs, rs = per_seed({k: B["win"][k] for k in M1}), per_seed({k: Rs["win"][k] for k in M1})
    seeds = sorted(set(bs) & set(rs))
    bm, rm = mean(bs[s] for s in seeds), mean(rs[s] for s in seeds)
    planned = len(roster) * len(FAMILIES) * anchors
    out = dict(pairs=seeds, n_pairs=len(seeds), n_matched=len(M1), n_planned=planned,
               coverage=(Fr(len(M1), planned) if planned else None), base=bm, reserve=rm,
               Q=(rm / bm if seeds and bm else None), diffs={s: rs[s] - bs[s] for s in seeds},
               per_seed=dict(base={s: bs[s] for s in seeds}, reserve={s: rs[s] for s in seeds}))
    if len(seeds) >= 2 and bm:
        loo = {}
        for s in seeds:
            den = mean(bs[t] for t in seeds if t != s)
            loo[s] = mean(rs[t] for t in seeds if t != s) / den if den else None
        out["loo_Q"] = loo
        vals = [v for v in loo.values() if v is not None]
        out["loo_Q_min"], out["loo_Q_max"] = (min(vals), max(vals)) if len(vals) == len(seeds) else (None, None)
    else:
        out["loo_Q"], out["loo_Q_min"], out["loo_Q_max"] = {}, None, None
    trans = collections.Counter({a + "->" + b: 0 for a in ("full", "partial") for b in ("full", "partial")})
    tseed = collections.defaultdict(collections.Counter)
    for k in M1:
        key = ("full" if B["win"][k] else "partial") + "->" + ("full" if Rs["win"][k] else "partial")
        trans[key] += 1
        tseed[k[0]][key] += 1
    out["transitions"] = dict(trans)
    out["transitions_by_seed"] = {s: dict(c) for s, c in sorted(tseed.items())}
    out["controls"] = {name: (control_summary(M1, rw, len(M1)) if rw is not None else None) for name, rw in ctl.items()}
    out["F_of_baseline"] = control_summary(M1, base_of, len(M1)) if base_of is not None else None
    out["bounds"] = dict(base=pooled_bounds(B, roster, anchors), reserve=pooled_bounds(Rs, roster, anchors))
    bb = out["bounds"]
    out["bounds"]["Q_lo"] = bb["reserve"]["lo"] / bb["base"]["hi"] if bb["base"]["hi"] else None  # rule 2
    out["bounds"]["Q_hi"] = bb["reserve"]["hi"] / bb["base"]["lo"] if bb["base"]["lo"] else None
    out["fail_by_arm"] = dict(base=dict(terminated=B["terminated"], uncertified=B["uncertified"]),
                              reserve=dict(terminated=Rs["terminated"], uncertified=Rs["uncertified"]))
    out["ledger"] = dict(base=ledger(B, roster, anchors), reserve=ledger(Rs, roster, anchors))
    return out


def reading(c, integrity):
    """Apply the classification rules in order using exact comparisons and return (label, reason, which)."""
    if integrity:
        return "invalid", f"{len(integrity)} gate or integrity failures in this cell (a bug, not a reading)", None
    F = c["controls"]["X"]
    why = []
    if c["n_pairs"] < MIN_PAIRS:
        why.append(f"{c['n_pairs']} retained pairs < {MIN_PAIRS}")
    if c["coverage"] is None or c["coverage"] < MIN_COVERAGE:
        why.append(f"matched coverage {f2(c['coverage'], '{:.3f}')} < {float(MIN_COVERAGE):.2f}")
    if c["base"] is None or c["base"] < MIN_BASE:
        why.append(f"baseline share {f2(c['base'], '{:.3f}')} < {float(MIN_BASE):.2f}")
    if F is None or not usable(F):
        why.append("F subset: " + ("control missing" if F is None else f"{F['n_pairs']} retained pairs, {f2(F['frac_of_matched'])} of matched windows") +
                   f" (need {MIN_PAIRS} and {float(MIN_CTRL_FRAC):.2f})")
    b = c["bounds"]
    lo, hi = b["reserve"]["lo"], b["reserve"]["hi"]
    if straddles(lo, hi, RES_MIN):
        why.append(f"all-window bounds on the reserve share [{float(lo):.3f}, {float(hi):.3f}] straddle {float(RES_MIN):.2f}")
    if why:
        return "inconclusive", "; ".join(why), None
    if c["reserve"] < RES_MIN:
        return "depends on reachable outlet floors", f"reserve share {float(c['reserve']):.3f} < {float(RES_MIN):.2f}", None
    if F["F"] < F_MIN:
        return "anomaly", f"reserve share {float(c['reserve']):.3f} >= {float(RES_MIN):.2f} but F {float(F['F']):.3f} < {float(F_MIN):.2f}", None
    # If the all-window bounds put Q on both sides of 0.5, the comparison is inconclusive. Apply the veto after rules
    # 3 and 4 because only the survives / partly-dependent split depends on it. Q bounds divide reserve bounds by
    # baseline bounds, accounting for unresolved windows in both arms.
    if straddles(b["Q_lo"], b["Q_hi"], Q_MIN):
        return "inconclusive", f"all-window bounds on Q [{f2(b['Q_lo'])}, {f2(b['Q_hi'])}] straddle {float(Q_MIN)}", None
    q_ok = c["Q"] >= Q_MIN and c["loo_Q_min"] is not None and c["loo_Q_min"] >= Q_MIN
    if not q_ok:
        return "partly dependent", f"Q {float(c['Q']):.2f}, worst leave-one-out {f2(c['loo_Q_min'])} (below {float(Q_MIN)})", None
    detail = f"Q {float(c['Q']):.2f}, worst leave-one-out {float(c['loo_Q_min']):.2f}, F {float(F['F']):.3f}"
    xi, xo = c["controls"]["X_int"], c["controls"]["X_oc"]
    half = lambda x: x["X"] < x["arm"] / 2  # noqa: E731  (strict; X against the reserve share on the control's own subset)
    if usable(xi) and half(xi):
        which = "interior limits carry it"
    elif usable(xo) and half(xo) and usable(xi):
        which = "outlet ceilings carry it"
    elif usable(xi) and usable(xo):
        which = "jointly (neither row type alone is necessary for most windows)"
    else:
        which = "which limits: inconclusive (a row-type control has too few windows, or is missing, where the reading needs it)"
    return "survives", detail, which


def cell_data(d, arm, R, anchors, problems, tag):
    eps = load(os.path.join(d, "episodes.jsonl"))
    rel = load(os.path.join(d, "relax.jsonl"))
    exc = load(os.path.join(d, "excluded.jsonl"))
    tab = cell_tables(arm, R, 0.0, eps, rel, exc, problems, tag, anchors)
    # terminations and certification failures at H' = 10 (planned windows that are not exact)
    tab["terminated"] = sum(1 for e in eps if e["episode"].get("mode") == "tracking" and e["episode"].get("terminated_at") is not None)
    tab["uncertified"] = sum(1 for e in eps if e["episode"].get("mode") == "tracking" for w in e["windows"]
                             if w["Hp"] == HP and w["exact_kind"] != "exact")
    tab["eps"], tab["rel"], tab["exc"] = eps, rel, exc
    return tab


def gate_check(eps, M, tag):
    """Invalid-run checks on every reserve-arm episode: gate, reserve identity, inflow pairing, fingerprints present."""
    bad = []
    for e in eps:
        ep = e["episode"]
        if ep.get("mode") != "tracking" or ep.get("excluded"):
            continue
        k = (ep["seed"], ep["family"])
        rv = ep.get("reserve")
        if rv is None:
            bad.append(f"{tag}: episode {k} has no reserve record")
            continue
        if (ep.get("regime") or {}).get("outlet_reserve") != M or rv.get("M") != M:
            bad.append(f"{tag}: episode {k} reserve {(ep.get('regime') or {}).get('outlet_reserve')} / {rv.get('M')}, expected {M}")
        g = rv.get("gate") or {}
        if not g.get("ok"):
            bad.append(f"{tag}: episode {k} fails the gate ({g})")
        if not g.get("M_ge_bound"):
            bad.append(f"{tag}: episode {k}: M {M} below the capacity bound {rv.get('bound')}")
        if not rv.get("inflow_match"):
            bad.append(f"{tag}: episode {k}: realised inflows differ from the baseline rollout's over the common prefix (or the prefix is empty)")
        if not ep.get("fingerprint") or not rv.get("baseline_fingerprint"):
            bad.append(f"{tag}: episode {k} lacks its fingerprint or the baseline-rollout fingerprint")
    return bad


SAME_KEYS = ("config", "nodes", "regions", "nested", "mode")
SAME_RECORD = ("partition", "ref", "ref_median", "cap_median", "capacity")


STUDY = dict(config="H3b1", nodes=12, nested=False)
STUDY_REGIME = dict(rho=0.01, band_rel=0.02, spread=1.0, recovery=False, kappa=0.0, edge_prob=None)


def study_check(eps, arm, R, M, roster, anchors, tag):
    """Every record of the cell is in the study (H3b1, 12 nodes, tracking, the fixed regime, this partition and reserve) and
    inside the planned grid (roster seeds, the three families, anchors). A reserve-cell record in bands mode is a problem."""
    bad = []
    for e in eps:
        E = e["episode"]
        k = (E.get("seed"), E.get("family"))
        if E.get("mode") != "tracking":
            if M is not None:
                bad.append(f"{tag}: reserve-cell episode {k} has mode {E.get('mode')!r}")
            continue
        if E.get("excluded"):
            continue
        for f_, v in STUDY.items():
            if E.get(f_) != v:
                bad.append(f"{tag}: episode {k} has {f_} {E.get(f_)!r}, the study uses {v!r}")
        if E.get("regions") != R:
            bad.append(f"{tag}: episode {k} has {E.get('regions')} regions, the cell {R}")
        rg = E.get("regime") or {}
        for f_, v in STUDY_REGIME.items():
            if rg.get(f_, v if f_ in ("spread", "edge_prob") else "missing") != v:
                bad.append(f"{tag}: episode {k} regime {f_} {rg.get(f_)!r}, the study uses {v!r}")
        if rg.get("partition", "random") != arm or rg.get("outlet_reserve") != M:
            bad.append(f"{tag}: episode {k} regime partition {rg.get('partition', 'random')!r} / reserve {rg.get('outlet_reserve')!r}, "
                       f"the cell is {arm!r} / {M!r}")
        if (M is not None and E.get("seed") not in roster) or E.get("family") not in FAMILIES:
            bad.append(f"{tag}: episode {k} is outside the planned roster or families")
        if any(w["Hp"] == HP and not 0 <= w["t"] < anchors for w in e["windows"]):
            bad.append(f"{tag}: episode {k} has a window anchor outside 0..{anchors - 1}")
    return bad


def pairing_check(B_eps, R_eps, tag):
    """The logged baseline really is the reserve arm's unshifted twin: no reserve key or record in the baseline; the same
    configuration, regime (apart from the reserve), partition record, references and capacities; and the reserve episode's
    own unshifted rebuild (reserve.baseline_fingerprint, from the rollout on the unshifted network, partition, targets, events
    and noise) equals the baseline episode's logged fingerprint."""
    bad = []
    base = {}
    for e in B_eps:
        E = e["episode"]
        if E.get("mode") != "tracking" or E.get("excluded"):
            continue
        k = (E["seed"], E["family"])
        base[k] = E
        if (E.get("regime") or {}).get("outlet_reserve") is not None or E.get("reserve") is not None:
            bad.append(f"{tag}: baseline episode {k} carries an outlet reserve")
        if not E.get("fingerprint"):
            bad.append(f"{tag}: baseline episode {k} has no fingerprint")
    for e in R_eps:
        E = e["episode"]
        if E.get("mode") != "tracking" or E.get("excluded"):
            continue
        k = (E["seed"], E["family"])
        if k not in base:
            continue
        B = base[k]
        for f in SAME_KEYS:
            if E.get(f) != B.get(f):
                bad.append(f"{tag}: episode {k} field {f!r} differs between arms ({B.get(f)!r} baseline, {E.get(f)!r} reserve)")
        rg = lambda X: {a: v for a, v in (X.get("regime") or {}).items() if a != "outlet_reserve"}  # noqa: E731
        if rg(E) != rg(B):
            bad.append(f"{tag}: episode {k} regime differs between arms apart from the reserve")
        for f in SAME_RECORD:
            if E.get(f) != B.get(f):
                bad.append(f"{tag}: episode {k} {f!r} differs between the arms (the reserve arm must record the unshifted network)")
        bf = (E.get("reserve") or {}).get("baseline_fingerprint")
        if bf is not None and B.get("fingerprint") is not None and bf != B.get("fingerprint"):
            bad.append(f"{tag}: episode {k}: the reserve arm's unshifted rebuild does not reproduce the baseline's logged fingerprint")
    return bad


def row_type_contact(eps):
    tot = collections.Counter()
    for e in eps:
        c = e["episode"].get("contact")
        if e["episode"].get("mode") == "tracking" and c:
            tot.update(c)
    return dict(tot)


def baseline_contact(eps, BCTL, sub, problems, tag):
    """The connected-region baseline records hold one aggregate flag, so its row-type contact comes from the replay pass
    (outlets_contact.py -> <base-controls>/<cell>/contact_baseline.json, format 2, with source fingerprints checked here)."""
    c = row_type_contact(eps)
    pf = os.path.join(BCTL, sub, "contact_baseline.json") if BCTL else None
    if not c and pf and os.path.exists(pf):
        d = json.load(open(pf))
        if d.get("format") != 2:
            problems.append(f"{tag}: contact replay file has no source fingerprints (old format); rerun outlets_contact.py")
            return {}
        fp = {f"{e['episode']['seed']}|{e['episode']['family']}": e["episode"].get("fingerprint") for e in eps
              if e["episode"].get("mode") == "tracking" and not e["episode"].get("excluded")}
        if d.get("outlet_reserve") is not None:
            problems.append(f"{tag}: baseline contact replay carries reserve {d.get('outlet_reserve')!r}; not counted")
            return {}
        if set(d["totals"]) != set(fp):
            problems.append(f"{tag}: contact replay covers {len(d['totals'])} episodes, the baseline has {len(fp)}")
        for k, v in d["totals"].items():
            if d["source_fingerprint"].get(k) != fp.get(k) or k not in fp:
                problems.append(f"{tag}: contact replay for {k} was computed from another episode (source fingerprint differs); not counted")
                continue
            c = dict(collections.Counter(c) + collections.Counter(v))
    return c


ATTR_SEEDS = (100, 101, 102, 103)


def attribution_summary(path, M, tag, problems, eps, anchors, roster, excluded=frozenset()):
    """Reserve-arm attribution rows, joined to the first pass: each row's source fingerprint must be its episode's and its own
    rebuild must have matched; the file must hold exactly the planned (seed, family, anchor) set for the attribution seeds in the
    roster; a row on today's level that raises the step rank is an integrity failure (the Remark rules it out)."""
    rows = load(path)
    fp = {(e["episode"]["seed"], e["episode"]["family"]): e["episode"].get("fingerprint") for e in eps
          if e["episode"].get("mode") == "tracking" and not e["episode"].get("excluded")}
    tally, skipped, seen = collections.Counter(), collections.Counter(), set()
    today = collections.Counter()
    n = 0
    for r in rows:
        key = (r.get("seed"), r.get("family"), r.get("t"))
        if key in seen:
            problems.append(f"{tag}: duplicate attribution row {key}")
        seen.add(key)
        if r.get("outlet_reserve", "missing") != M:
            problems.append(f"{tag}: attribution row {key} carries reserve {r.get('outlet_reserve', 'missing')!r}, expected {M!r}; not counted")
            continue
        if r.get("skipped") and str(r["skipped"]).startswith("excluded network"):
            if key[0] in excluded:
                skipped[str(r["skipped"])] += 1
            else:
                problems.append(f"{tag}: attribution row {key} claims an excluded network, but seed {key[0]} is not excluded")
            continue
        if (key[0], key[1]) not in fp:
            problems.append(f"{tag}: attribution row {key} has no first-pass episode")
        elif r.get("source_fingerprint") != fp[(key[0], key[1])] or r.get("fingerprint_ok") is not True:
            problems.append(f"{tag}: attribution row {key} was not rebuilt from its first-pass episode (source fingerprint / fingerprint_ok)")
            continue
        if r.get("skipped"):
            skipped[str(r["skipped"])] += 1
            continue
        n += 1
        for d in r.get("detail", []):
            if d.get("skipped"):
                skipped["row: " + str(d["skipped"])] += 1
                continue
            typ = ("outlet" if d["outlet"] else "interior") + "_" + ("floor" if d["key"] == "s_lo" else "ceil")
            tally[typ] += 1
            if d.get("rank_change") == 1:
                tally[typ + "_raises_rank"] += 1
                if d["horizon_day"] == 0:  # a row on today's level, any type: must never raise the step rank
                    today[typ] += 1
            if d.get("d_ex_without") is not None and d.get("d_ex_without") < r.get("d_ex", 0):
                tally[typ + "_necessary"] += 1
    if today:
        problems.append(f"{tag}: attribution rows on today's level raise the step rank ({dict(today)}): contradicts the Remark")
    from core import ANCHORS
    want = {(s_, f_, t_) for s_ in ATTR_SEEDS if s_ in roster or s_ in excluded for f_ in FAMILIES for t_ in ANCHORS if t_ < anchors}
    if seen != want:
        problems.append(f"{tag}: attribution covers {len(seen & want)} of {len(want)} planned windows"
                        + (f", plus {len(seen - want)} outside the plan" if seen - want else "") + " (truncated or stale file)")
    return dict(n_windows=n, n_skipped=sum(skipped.values()), skipped_reasons=dict(skipped),
                rows_by_type=dict(tally), today_rows_that_raise_step_rank=dict(today))


def analyse(G, BASE, BCTL, M, anchors, extra):
    problems, cells = [], []
    for arm, R in READ_CELLS + DESCRIBED_CELLS:
        sub = os.path.join(arm, "k0.0", f"12-{R}")
        dg, db = os.path.join(G, sub), os.path.join(BASE, sub)
        if not os.path.isdir(dg):
            problems.append(f"{sub}: no reserve cell directory")
            continue
        if not os.path.isdir(db):
            problems.append(f"{sub}: no baseline cell directory")
            continue
        tag = f"{arm}/k0.0/12-{R}"
        cp = []  # every integrity problem of this cell: all of them make the reading invalid
        Rs, B = cell_data(dg, arm, R, anchors, cp, "reserve " + tag), cell_data(db, arm, R, anchors, cp, "baseline " + tag)
        if Rs["excluded"] != B["excluded"]:
            cp.append(f"{tag}: excluded networks differ between arms ({sorted(Rs['excluded'])} / {sorted(B['excluded'])})")
        cp += gate_check(Rs["eps"], M, "reserve " + tag)
        cp += pairing_check(B["eps"], Rs["eps"], tag)
        roster = sorted((set(extra) if extra else (Rs["seeds"] | B["seeds"])) - Rs["excluded"] - B["excluded"])
        cp += study_check(Rs["eps"], arm, R, M, roster, anchors, "reserve " + tag)
        cp += study_check(B["eps"], arm, R, None, roster, anchors, "baseline " + tag)
        ctl = {}
        for name, stem, rel_name in CONTROLS:
            pth = os.path.join(dg, stem + ".jsonl")
            if not os.path.exists(pth):
                ctl[name] = None  # shown as "control file missing" in the table; the reading treats it as too few windows
                continue
            rel = Rs["rel"] if name == "X" else load(pth)
            ctl[name] = ctl_table(arm, R, Rs["eps"], rel, Rs["exc"], rel_name, M, cp, f"reserve {tag} {name}", anchors)
        base_of = None
        pf = os.path.join(BCTL, sub, "relax_outlet_floor.jsonl") if BCTL else None
        if pf and os.path.exists(pf):
            base_of = ctl_table(arm, R, B["eps"], load(pf), B["exc"], "outlet_floor", None, cp, f"baseline {tag} X_of", anchors)
        c = compare(B, Rs, roster, anchors, ctl, base_of)
        att = os.path.join(dg, "attribution.jsonl")
        attribution = attribution_summary(att, M, tag, cp, Rs["eps"], anchors, roster, Rs["excluded"]) if os.path.exists(att) else None
        contact = dict(reserve=row_type_contact(Rs["eps"]), baseline=baseline_contact(B["eps"], BCTL, sub, cp, tag))
        # every check is done before the reading, so a reading never sits beside an integrity failure of its own cell
        if (arm, R) in READ_CELLS:
            lab, why, which = reading(c, cp)
        else:
            lab, why, which = "described only", "random partition (ties the answer to the sweep's table)", None
        cells.append(dict(arm=arm, R=R, cmp=c, reading=lab, why=why, which=which, contact=contact, attribution=attribution,
                          integrity_failures=len(cp)))
        problems += cp
    return cells, sorted(set(problems))


def render(cells, problems, G, BASE, M, anchors):
    L = ["# Outlets kept off their floors: report tables", "",
         f"Reserve arm `{G}` (M = {M:g}) against the connected-regions baseline `{BASE}` (generated by `experiments/outlets_report.py`). "
         f"Tracking, kappa 0, H' = 10, full plan = d = 3R, matched windows, {anchors} planned anchors. "
         "Shares and thresholds are exact fractions. Thresholds are descriptive tolerances fixed before the run, not tests; one of 16 "
         "networks moves an equally weighted mean by about 6 points.", "",
         "## Readings", "", "| partition | retained pairs | baseline share | reserve share | Q | worst leave-one-out Q | F | coverage | reading | why / which limits |",
         "|" + "---|" * 10]
    for c in cells:
        m = c["cmp"]
        F = m["controls"]["X"]
        L.append(f"| 12/{c['R']} {NAME[c['arm']]} | {m['n_pairs']} | {f2(m['base'], '{:.3f}')} | {f2(m['reserve'], '{:.3f}')} | "
                 f"{f2(m['Q'])} | {f2(m['loo_Q_min'])} | {f2(F['F'] if F else None, '{:+.3f}')} | {m['n_matched']}/{m['n_planned']} = "
                 f"{f2(m['coverage'], '{:.3f}')} | **{c['reading']}** | {c['why']}{'; ' + c['which'] if c['which'] else ''} |")
    L += ["", "## Transitions on matched windows (baseline -> reserve; zero counts shown)", ""]
    for c in cells:
        m = c["cmp"]
        t = m["transitions"]
        both = t["full->partial"] > 0 and t["partial->full"] > 0 and min(t["full->partial"], t["partial->full"]) * 4 >= t["full->full"] + t["partial->partial"] + 1
        L.append(f"- 12/{c['R']} {NAME[c['arm']]}: " + ", ".join(f"{k} {v}" for k, v in sorted(t.items())) +
                 (". **Both off-diagonal counts are large: the arms identify different windows.**" if both else ".") +
                 " By seed: " + "; ".join(f"{s}: " + ",".join(f"{k} {v}" for k, v in sorted(tt.items())) for s, tt in m["transitions_by_seed"].items()))
    L += ["", "## Control shares (each on its own subset: matched windows exact in both runs of the control)", "",
          "| partition | control | windows | retained pairs | share of matched | arm share on subset | relaxed share X | F = arm - X |", "|---|---|---|---|---|---|---|---|"]
    for c in cells:
        m = c["cmp"]
        items = list(m["controls"].items()) + [("F_of (baseline, outlet floors released)", m["F_of_baseline"])]
        for name, s in items:
            if s is None:
                L.append(f"| 12/{c['R']} {NAME[c['arm']]} | {name} | control file missing | | | | | |")
                continue
            L.append(f"| 12/{c['R']} {NAME[c['arm']]} | {name} | {s['n_windows']} | {s['n_pairs']} | {f2(s['frac_of_matched'])} | "
                     f"{f2(s['arm'], '{:.3f}')} | {f2(s['X'], '{:.3f}')} | {f2(s['F'], '{:+.3f}')} |")
    L += ["", "## Coverage ledger and all-window bounds", "",
          "| partition | arm | planned | recorded | exact | exact, not full | unresolved (bounds) | missing: no episode / terminated / other | pooled share bounds | episodes terminated | uncertified H'=10 windows |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        m = c["cmp"]
        for arm in ("base", "reserve"):
            b, f, lg = m["bounds"][arm], m["fail_by_arm"][arm], m["ledger"][arm]
            L.append(f"| 12/{c['R']} {NAME[c['arm']]} | {arm} | {lg['planned']} | {lg['recorded']} | {lg['exact']} | {b['exact_not_full']} | {b['unresolved']} | "
                     f"{lg['no_episode']} / {lg['terminated']} / {lg['other_missing']} | [{f2(b['lo'], '{:.3f}')}, {f2(b['hi'], '{:.3f}')}] | {f['terminated']} | {f['uncertified']} |")
        L.append(f"| 12/{c['R']} {NAME[c['arm']]} | Q bounds (rule 2) | | | | | | | [{f2(m['bounds']['Q_lo'])}, {f2(m['bounds']['Q_hi'])}] | | |")
    L += ["", "## Per-seed shares (matched windows), per-seed differences, leave-one-out Q", ""]
    for c in cells:
        m = c["cmp"]
        L.append(f"- 12/{c['R']} {NAME[c['arm']]}: " + ", ".join(
            f"{s}: {float(m['per_seed']['base'][s]):.2f} -> {float(m['per_seed']['reserve'][s]):.2f} ({float(m['diffs'][s]):+.2f}; Q w/o {f2(m['loo_Q'].get(s))})"
            for s in m["pairs"]) + f". Leave-one-out Q range [{f2(m['loo_Q_min'])}, {f2(m.get('loo_Q_max'))}].")
    L += ["", "## Node-row contact by type (share of executor calls with a solver-active row; described)", "",
          "| partition | arm | calls | any | outlet floor | outlet ceiling | interior floor (today / future) | interior ceiling (today / future) |", "|---|---|---|---|---|---|---|---|"]
    for c in cells:
        for arm in ("baseline", "reserve"):
            t = c["contact"][arm]
            n = t.get("calls", 0)
            if not n:
                L.append(f"| 12/{c['R']} {NAME[c['arm']]} | {arm} | not recorded (replay pass) | | | | | |")
                continue
            g = lambda k: f"{t.get(k, 0) / n:.2f}"  # noqa: E731
            L.append(f"| 12/{c['R']} {NAME[c['arm']]} | {arm} | {n} | {g('any')} | {g('out_floor')} | {g('out_ceil')} | "
                     f"{g('int_floor')} ({g('int_floor_today')} / {g('int_floor_future')}) | {g('int_ceil')} ({g('int_ceil_today')} / {g('int_ceil_future')}) |")
    L += ["", "## Attribution (seeds 100-103, reserve arm; described)", ""]
    for c in cells:
        a = c["attribution"]
        L.append(f"- 12/{c['R']} {NAME[c['arm']]}: " + ("not run" if a is None else
                 f"{a['n_windows']} windows replayed, {a['n_skipped']} skipped ({a['skipped_reasons']}); rows by type {a['rows_by_type']}; "
                 f"rows on today's level that raise the step rank: {a['today_rows_that_raise_step_rank'] or 0} (must be none)"))
    L += ["", "## Integrity", ""] + ([f"- {p}" for p in problems] if problems else ["No problems found."])
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-controls", default=results("outlets-base-controls"), help="the launcher's BCTL (default its default)")
    ap.add_argument("--reserve", type=float, default=300.0)
    ap.add_argument("--anchors", type=int, default=21)
    ap.add_argument("--seed-list", default="100-115", help="the planned seed roster (default 100-115). A seed missing from both arms still counts in the coverage denominator.")
    a = ap.parse_args(argv)
    if a.anchors < 1:
        ap.error("--anchors must be at least 1")
    extra = []
    for part in (a.seed_list or "").split(","):
        if part:
            lo, _, hi = part.partition("-")
            extra += range(int(lo), int(hi or lo) + 1)
    G, BASE = os.path.expanduser(a.grid), os.path.expanduser(a.base)
    BCTL = os.path.expanduser(a.base_controls) if a.base_controls else None
    cells, problems = analyse(G, BASE, BCTL, a.reserve, a.anchors, extra)
    if not cells:
        problems.append("no cells found")
    txt = render(cells, problems, G, BASE, a.reserve, a.anchors)
    open(os.path.join(G, "outlets_report.md"), "w").write(txt)
    json.dump(dict(cells=cells, problems=problems), open(os.path.join(G, "outlets_report.json"), "w"), indent=1,
              default=lambda x: float(x) if isinstance(x, Fr) else str(x))
    print(txt)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
