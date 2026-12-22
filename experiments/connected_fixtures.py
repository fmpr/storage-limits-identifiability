"""Test connected-region partitions and the analyses that rebuild their episodes.

Run with python-flint:
    python experiments/connected_fixtures.py [--quick]

  1  balance and connectivity of every C and C+O region (seeds 100-115 at 12/6 and 12/4), checked against an
     independent enumeration; the candidate counts of the independent enumeration (seeds 0-7) are reproduced
  2  R and C / C+O instances are identical except region and Phi
  3  partition="random" (explicit or omitted) reproduces logged sweep episodes
  4  a C episode rebuilt by the control and the strength pass has the first pass's instance, schedule and rollout
     fingerprints (first pass in a worker process, rebuilds here); a dropped partition argument is refused
  5  a network with no admissible partition is recorded as excluded and the rest of the grid continues
  6  a C replay through prop_constraint.py (first-pass fingerprint checked, identity holds on every node row)
--quick skips 4-6 (about a minute faster per fixture; they take a few minutes together).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

import episodes as P  # noqa: E402
from rhplan.instance import NoAdmissiblePartition, generate_instance  # noqa: E402
from paths import results  # noqa: E402

RESULTS = []
SEEDS_NEW = list(range(100, 116))
SEEDS_DESIGN = list(range(8))
DESIGN_COUNTS = {  # Independent enumeration, seeds 0-7
    ("connected", 6): [0, 56, 27, 40, 18, 2, 50, 56],
    ("connected", 4): [41, 299, 94, 228, 29, 7, 210, 420],
    ("connected_outlet", 4): [19, 24, 5, 14, 0, 0, 71, 98],
    ("connected_outlet", 6): [0] * 8,
}
SWEEP = results("sweep")


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""), flush=True)


# ---- independent reference (shares no code with rhplan.instance) ----

def _parts(nodes, size):
    if not nodes:
        yield ()
        return
    f = nodes[0]
    for rest in itertools.combinations(nodes[1:], size - 1):
        rem = tuple(x for x in nodes[1:] if x not in rest)
        for tail in _parts(rem, size):
            yield ((f,) + rest,) + tail


_ALL = {}


def all_partitions(n, R):
    if (n, R) not in _ALL:
        _ALL[(n, R)] = list(_parts(tuple(range(n)), n // R))
    return _ALL[(n, R)]


def bfs_connected(g, S):
    S = set(S)
    seen, st = {next(iter(S))}, [next(iter(S))]
    while st:
        u = st.pop()
        for v in g[u]:
            if v in S and v not in seen:
                seen.add(v)
                st.append(v)
    return seen == S


def reference_candidates(inst, require_outlet):
    n = int(inst.n_nodes)
    g = {i: set() for i in range(n)}
    for i, j in np.asarray(inst.edges):
        g[int(i)].add(int(j))
        g[int(j)].add(int(i))
    outl = set(int(o) for o in inst.outlet_nodes)
    cache = {}

    def ok(S):
        if S not in cache:
            cache[S] = bfs_connected(g, S) and (not require_outlet or bool(outl & set(S)))
        return cache[S]

    return [p for p in all_partitions(n, int(inst.n_regions)) if all(ok(S) for S in p)]


def net(n, R, seed, arm):
    """The sweep's instance (seed mapping and regime plumbing as the driver), or None if the arm has no partition."""
    try:
        return P.make_instance(n, R, seed, dict(partition=arm))
    except NoAdmissiblePartition:
        return None


def labels_of(partition, n):
    lab = np.empty(n, dtype=np.int64)
    for k, S in enumerate(partition):
        lab[list(S)] = k
    return lab


# ---- 1 ----

def balance_and_connectivity():
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    # Counts from independent enumeration (seeds 0-7)
    for (arm, R), want in DESIGN_COUNTS.items():
        got = []
        for s in SEEDS_DESIGN:
            inst = net(12, R, s, arm)
            got.append(0 if inst is None else inst.partition_info["n_candidates"])
        check(f"1 candidate counts at 12/{R} {arm} match the independently enumerated counts (seeds 0-7)", got == want, f"{got}")
    # every retained instance, new seeds
    nbad, nret, nexc, mism = 0, 0, 0, []
    for R in (6, 4):
        for arm in ("connected", "connected_outlet"):
            for s in SEEDS_NEW:
                base = P.make_instance(12, R, s, dict(partition="random"))
                ref = reference_candidates(base, arm == "connected_outlet")
                inst = net(12, R, s, arm)
                if inst is None:
                    nexc += 1
                    if ref:
                        mism.append((R, arm, s, "excluded but reference has candidates"))
                    continue
                nret += 1
                info = inst.partition_info
                if info["n_candidates"] != len(ref):
                    mism.append((R, arm, s, "count", info["n_candidates"], len(ref)))
                    continue
                key = info["rng_key"]
                idx = int(np.random.default_rng(np.random.SeedSequence(key)).integers(len(ref)))
                if idx != info["selected_index"] or not np.array_equal(inst.region, labels_of(ref[idx], 12)):
                    mism.append((R, arm, s, "selection"))
                reg = np.asarray(inst.region)
                sizes = np.bincount(reg, minlength=R)
                n = 12
                A = np.zeros((n, n))
                for i, j in np.asarray(inst.edges):
                    A[i, j] = A[j, i] = 1
                ok = bool(np.all(sizes == 12 // R))
                for r in range(R):
                    nodes = np.flatnonzero(reg == r)
                    sub = coo_matrix(A[np.ix_(nodes, nodes)])
                    ok &= connected_components(sub, directed=False)[0] == 1
                    if arm == "connected_outlet":
                        ok &= bool(set(nodes.tolist()) & set(int(o) for o in inst.outlet_nodes))
                # canonical labelling: label k is the region with the k-th smallest minimum node
                mins = [int(np.flatnonzero(reg == r).min()) for r in range(R)]
                ok &= mins == sorted(mins)
                if not ok:
                    nbad += 1
    check("1 every retained C and C+O instance (seeds 100-115): balanced, regions connected, outlet in each (C+O), "
          "canonical labels, count and selection match the independent enumeration",
          nbad == 0 and not mism, f"retained {nret}, excluded {nexc}, bad {nbad}, mismatches {mism[:3]}")
    # determinism of the selection and its separation between arms
    a, b = net(12, 4, 101, "connected"), net(12, 4, 101, "connected")
    check("1 selection is deterministic", np.array_equal(a.region, b.region) and a.partition_info == b.partition_info)
    check("1 the partition rng key names seed, stream, nodes, regions and arm; C and C+O keys differ",
          a.partition_info["rng_key"][2:4] == [12, 4]
          and (net(12, 4, 100, "connected_outlet") is None
               or net(12, 4, 100, "connected_outlet").partition_info["rng_key"] != net(12, 4, 100, "connected").partition_info["rng_key"]))
    try:
        generate_instance(12, 5, seed=0, partition="connected")
        check("1 unequal region sizes are refused", False)
    except NoAdmissiblePartition:
        check("1 unequal region sizes are refused", False, "wrong exception")
    except ValueError:
        check("1 unequal region sizes are refused", True)
    try:
        generate_instance(12, 4, seed=0, partition="nonsense")
        check("1 an unknown partition name is refused", False)
    except ValueError:
        check("1 an unknown partition name is refused", True)


# ---- 2 ----

SAME = ("edges", "outlet_nodes", "B", "capacity", "storage", "inflow_mean", "inflow_std", "s0")


def identical_except_region():
    bad = []
    changed = 0
    for R in (6, 4):
        for s in SEEDS_NEW[:6]:
            base = P.make_instance(12, R, s, dict(partition="random"))
            for arm in ("connected", "connected_outlet"):
                inst = net(12, R, s, arm)
                if inst is None:
                    continue
                for k in SAME:
                    if not np.array_equal(getattr(base, k), getattr(inst, k)):
                        bad.append((R, s, arm, k))
                if (inst.capacity_scale, inst.seed, inst.n_nodes, inst.n_regions) != (
                        base.capacity_scale, base.seed, base.n_nodes, base.n_regions):
                    bad.append((R, s, arm, "scalars"))
                changed += not np.array_equal(base.region, inst.region)
                # Phi consistent with region
                phi = np.zeros((R, 12))
                phi[np.asarray(inst.region), np.arange(12)] = 1.0
                if not np.array_equal(phi, inst.Phi):
                    bad.append((R, s, arm, "Phi"))
    check("2 R and C / C+O instances are identical except region and Phi (and Phi matches region)", not bad,
          f"{bad[:3]}; region differs in {changed} pairs")
    # the same with a spread regime, as the sweep's levels transform sits on top
    b = P.make_instance(12, 4, 101, dict(partition="random", spread=0.5))
    c = P.make_instance(12, 4, 101, dict(partition="connected", spread=0.5))
    check("2 the same under the spread transform", all(np.array_equal(getattr(b, k), getattr(c, k)) for k in SAME))
    # the target schedules use the region reference totals: they change with the partition, the draws do not
    ep_r = P.make_episode(101, "step", "H3b1", "tracking", 12, 4, regime=dict(partition="random"))
    ep_c = P.make_episode(101, "step", "H3b1", "tracking", 12, 4, regime=dict(partition="connected"))
    sr, sc = ep_r[2].params, ep_c[2].params
    ref_r = np.asarray(ep_r[0].Phi, float) @ np.asarray(ep_r[0].s0, float)
    ref_c = np.asarray(ep_c[0].Phi, float) @ np.asarray(ep_c[0].s0, float)
    check("2 the step schedule keeps its step time and its draw factors across arms (target / reference identical), "
          "the targets themselves rescale with the region references",
          sr["step_time"] == sc["step_time"] and np.allclose(sr["before"] / ref_r, sc["before"] / ref_c, rtol=1e-12)
          and np.allclose(sr["after"] / ref_r, sc["after"] / ref_c, rtol=1e-12) and not np.allclose(sr["before"], sc["before"]))


# ---- 3 ----

def random_reproduces_logged():
    cells = [("k0.0/12-4", 0, ("constant", "step", "event_response")), ("k0.003/12-6", 1, ("step", "constant"))]
    for cell, seed, fams in cells:
        path = os.path.join(SWEEP, cell, "episodes.jsonl")
        if not os.path.exists(path):
            check(f"3 {cell}: logged sweep episodes present", False, path)
            continue
        recs = {(r["episode"]["seed"], r["episode"]["family"], r["episode"]["mode"], r["episode"]["config"]): r["episode"]
                for r in map(json.loads, open(path))}
        for fam in fams:
            E = recs[(seed, fam, "tracking", "H3b1")]
            for variant, regime in (("omitted", E["regime"]), ("explicit", dict(E["regime"], partition="random"))):
                inst, cfg, sched, rcfg, ep = P.make_episode(E["seed"], E["family"], E["config"], E["mode"], E["nodes"],
                                                            E["regions"], E.get("nested", False), regime)
                T_eff = int(ep.actions.shape[0])
                perf = P.performance(inst, cfg, sched, ep, T_eff)
                ok = (T_eff == E["T_eff"] and (None if ep.terminated_at is None else int(ep.terminated_at)) == E["terminated_at"]
                      and all(np.isclose(perf[k], E[k], rtol=1e-12, atol=0) for k in ("track_rmse_rel", "action_l2_mean", "action_rms_cap"))
                      and np.array_equal(np.asarray(inst.capacity, float), np.asarray(E["capacity"], float))
                      and np.array_equal(np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float), np.asarray(E["ref"], float)))
                check(f"3 {cell} seed {seed} {fam}: partition {variant} reproduces the logged episode", ok,
                      f"track_rmse {perf['track_rmse_rel']:.6g} vs {E['track_rmse_rel']:.6g}")


# ---- 4, 5, 6 ----

def grid_paths():
    from multiprocessing import Pool
    import est_grade
    reg = est_grade.regime(0.0, "connected")  # the sweep's regime (rho 0.01, band 2%, no recovery) plus the arm
    tasks = [(0, "constant", "tracking", "H3b1", 12, 6, False, P.regime_of(reg)),  # seed 0 has no connected 12/6 partition
             (1, "constant", "tracking", "H3b1", 12, 4, False, P.regime_of(reg))]
    out = []
    with Pool(2) as pool:
        for r in pool.imap_unordered(P.run_episode, tasks):
            out.append(r)
    ex = [r for r in out if r["episode"].get("excluded")]
    kept = [r for r in out if not r["episode"].get("excluded")]
    check("5 a network without an admissible partition is recorded as excluded, the rest of the grid continues",
          len(ex) == 1 and len(kept) == 1 and ex[0]["episode"]["seed"] == 0 and not ex[0]["steps"] and not ex[0]["windows"]
          and ex[0]["episode"]["exclusion_reason"] and ex[0]["episode"]["partition"]["info"]["n_candidates"] == 0
          and kept[0]["episode"]["seed"] == 1 and len(kept[0]["windows"]) > 0,
          f"excluded {[(r['episode']['seed'], r['episode']['exclusion_reason']) for r in ex]}, "
          f"kept windows {[len(r['windows']) for r in kept]}")
    check("5 the analysed-episode summary runs on the kept record alone", bool(P.summarise_all(kept, "t")))
    rec = kept[0]
    E = rec["episode"]
    pr = E["partition"]
    ok = (E["regime"]["partition"] == "connected" and pr["info"]["arm"] == "connected" and pr["info"]["n_candidates"] == 299
          and 0 <= pr["info"]["selected_index"] < 299 and all(d["connected"] for d in pr["regions"])
          and len(pr["band_width"]) == 4 and len(pr["schedule_rel"]) == P.L_SCHED and len(pr["storage_total"]) == 4
          and sum(pr["outlets_per_region"]) == sum(d["n_outlets"] for d in pr["regions"]) and set(E["fingerprint"]) == {"instance", "schedule", "rollout"})
    check("4 the first-pass record carries partition, region diagnostics, band widths, schedule and fingerprints", ok,
          f"index {pr['info']['selected_index']} of {pr['info']['n_candidates']}; regions "
          f"{[(d['nodes'], d['n_outlets'], d['directed_route_all']) for d in pr['regions']]}")
    return rec


def controls_and_strength(rec):
    import limits_removed
    import sweep_exact_strength as SX
    E = rec["episode"]
    ctrl = limits_removed.run(rec)
    check("4 the control rebuilds the episode with the first pass's fingerprints (worker process vs here), arm carried",
          ctrl["episode"]["fingerprint_ok"] is True and ctrl["episode"]["partition"] == "connected" and len(ctrl["windows"]) > 0,
          f"{len(ctrl['windows'])} windows")
    wins = [w for w in rec["windows"] if w.get("method") == "smooth" and "strength" in w and w["d_exact"] > 0 and w["Hp"] >= 3]
    wins = sorted(wins, key=lambda w: w["Hp"])[:1]
    if not wins:
        check("4 the strength pass: a smooth window with d_exact > 0 exists in the fixture episode", False)
    else:
        rows, _, _ = SX.work((E, wins))
        check("4 the strength pass rebuilds the episode with the first pass's fingerprints, arm carried",
              bool(rows) and all(r["episode"]["fingerprint_ok"] is True and r["episode"]["partition"] == "connected" for r in rows),
              f"backend {rows[0].get('backend')}, window t {wins[0]['t']} Hp {wins[0]['Hp']}")
        check("4 resume key includes the arm", SX.partition_of(rows[0]["episode"]) == "connected"
              and SX.partition_of(E) == "connected" and SX.partition_of(dict(seed=0)) == "random")
    # a rebuild that drops the partition argument is refused
    inst, cfg, sched, rcfg, ep = P.make_episode(E["seed"], E["family"], E["config"], E["mode"], E["nodes"], E["regions"],
                                                False, dict(E["regime"], partition="random"))
    try:
        P.check_fingerprint(E, inst, sched, ep)
        check("4 a rebuild with the partition dropped is refused", False, "no error")
    except AssertionError as e:
        check("4 a rebuild with the partition dropped is refused", "differs" in str(e))
    # A random record without a fingerprint or partition key is accepted. A connected record requires a fingerprint.
    legacy = {k: v for k, v in E.items() if k not in ("fingerprint", "partition")}
    legacy["regime"] = {k: v for k, v in E["regime"].items() if k != "partition"}
    check("4 an older random-partition record (no fingerprint, no partition key) is passed through as None",
          P.check_fingerprint(legacy, inst, sched, ep) is None)
    try:
        P.check_fingerprint({k: v for k, v in E.items() if k != "fingerprint"}, inst, sched, ep)
        check("4 a connected record without a fingerprint is refused", False)
    except AssertionError:
        check("4 a connected record without a fingerprint is refused", True)
    bad = np.array(ep.states, float)
    bad[3, 0] = np.nan
    try:
        P._hash_arrays(bad)
        check("4 a non-finite fingerprint input is refused", False)
    except ValueError:
        check("4 a non-finite fingerprint input is refused", True)


def prop_replay(rec):
    import contextlib
    import io
    import prop_constraint
    E = rec["episode"]
    ts = [w["t"] for w in rec["windows"] if w["Hp"] == 10 and w.get("method") == "smooth"]
    if not ts:
        check("6 the fixture episode has a smooth H' = 10 window to replay", False)
        return
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = prop_constraint.window("k0.0/12-4", E["seed"], E["family"], ts[0], "connected", logged=E)
    det = out.get("detail", [])
    ok = (out is not None and out["skipped"] is None and out["partition"] == "connected" and out["partition_info"]["arm"] == "connected"
          and out["fingerprint_ok"] is True and out["fingerprint"] == E["fingerprint"] and out["ident_fail"] == 0
          and out["d_u"] == 12 and "[connected]" in buf.getvalue()
          and out["rows"] > 0 and len(det) == out["rows"] and all("outlet" in r and "node" in r and "horizon_day" in r for r in det)
          and any(r.get("skipped") is None and r["rank_change"] in (-1, 0, 1) for r in det)
          and out["weak_node_rows"] >= 0)
    check("6 a C replay through prop_constraint: first-pass fingerprint matches, partition carried, identity holds", ok,
          None if out is None else f"t {ts[0]}, d_ex {out['d_ex']}, node rows {out['rows']}, ident_fail {out['ident_fail']}")
    # the default partition is random and must not match a connected record
    try:
        prop_constraint.window("k0.0/12-4", E["seed"], E["family"], ts[0], "random", logged=E)
        check("6 a replay with the wrong arm is refused", False)
    except AssertionError:
        check("6 a replay with the wrong arm is refused", True)
    # skips are recorded, not raised: an anchor beyond the executed prefix, an excluded network
    with contextlib.redirect_stdout(io.StringIO()):
        beyond = prop_constraint.window("k0.0/12-4", E["seed"], E["family"], 29, "connected", logged=E)
        excl = prop_constraint.window("k0.0/12-6", 0, "constant", 0, "connected")
    check("6 a window beyond the executed prefix and an excluded network are recorded as skips with reasons",
          beyond["skipped"] and "beyond" in beyond["skipped"] and excl["skipped"] and "excluded" in excl["skipped"]
          and beyond["rows"] == 0 and excl["rows"] == 0)
    # the attribution subsample: tasks are every anchor of the seeds, all families
    tasks = prop_constraint.attribution_tasks([100, 101, 102, 103], ("constant", "step", "event_response"))
    check("6 the attribution manifest is every anchor (0-20) of seeds 100-103 for the three families", len(tasks) == 4 * 3 * 21
          and len(set(tasks)) == len(tasks))



# ---- file and record integrity fixtures ----

def independent_reachability_and_masks():
    """Directed in-region outlet reachability by transitive closure, and the event_response low mask from the events."""
    bad = []
    for s in SEEDS_NEW[:8]:
        for R, arm in ((4, "connected_outlet"), (4, "connected"), (6, "connected"), (4, "random")):
            inst = net(12, R, s, arm)
            if inst is None:
                continue
            n = 12
            reg = np.asarray(inst.region)
            outl = set(int(o) for o in inst.outlet_nodes)
            for d in P.region_diagnostics(inst):
                nodes = d["nodes"]
                ix = {v: k for k, v in enumerate(nodes)}
                A = np.eye(len(nodes), dtype=bool)
                for i, j in np.asarray(inst.edges):
                    if int(i) in ix and int(j) in ix:
                        A[ix[int(i)], ix[int(j)]] = True
                for k in range(len(nodes)):  # Floyd-Warshall closure
                    A = A | (A[:, [k]] & A[[k], :])
                outs = [ix[o] for o in nodes if o in outl]
                want = bool(outs) and all(any(A[ix[v], o] for o in outs) for v in nodes)
                if d["directed_route_all"] != want or d["n_outlets"] != len(outs):
                    bad.append((s, R, arm, d["region"]))
    check("extra: directed in-region reachability and outlet counts match an independent closure", not bad, f"{bad[:3]}")
    bad = []
    for s, arm in ((101, "random"), (101, "connected"), (103, "connected"), (102, "connected_outlet")):
        out = P.make_episode(s, "event_response", "H3b1", "tracking", 12, 4, regime=dict(partition=arm)) \
            if net(12, 4, s, arm) is not None else None
        if out is None:
            continue
        inst, cfg, sched, rcfg, ep = out
        rec = P.partition_record(inst, sched, cfg, rcfg)
        L = sched.targets.shape[0]
        lead = int(sched.params["lead"])
        low = np.zeros((L, 4), bool)
        for e in rcfg.events:
            lo, hi = max(e.start - lead, 0), min(e.start + e.duration, L)
            for node in e.nodes:
                low[lo:hi, int(inst.region[node])] = True
        if not np.array_equal(np.asarray(rec["event_response_low"], bool), low) or rec["event_regions"] != sorted(
                {int(inst.region[i]) for e in rcfg.events for i in e.nodes}):
            bad.append((s, arm))
    check("extra: the recorded event_response low mask and event regions match an independent construction", not bad, f"{bad}")
    # nested schedules (no base parameter) must not break the record
    inst, cfg, sched, rcfg, ep = P.make_episode(1, "event_response", "H3b1", "tracking", 12, 4, True, dict(partition="random"))
    rec = P.partition_record(inst, sched, cfg, rcfg)
    check("extra: a nested-target episode still records (event mask not recorded)", rec["event_response_low"] is None
          and len(rec["event_regions"]) >= 1)


def cli_exclusion_and_resume():
    import shutil
    import subprocess
    import tempfile
    import sweep_exact_strength as SX
    d = tempfile.mkdtemp(prefix="conn-fx-")
    py = sys.executable
    cmd = [py, os.path.join(_HERE, "episodes.py"), "--nodes", "12", "--regions", "6", "--partition", "connected", "--seed-list", "0",
           "--configs", "H3b1", "--modes", "tracking", "--no-recovery", "--procs", "2", "--out", d]
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
    ep = os.path.join(d, "episodes.jsonl")
    ex = [json.loads(l) for l in open(os.path.join(d, "excluded.jsonl"))] if os.path.exists(os.path.join(d, "excluded.jsonl")) else []
    meta = json.load(open(os.path.join(d, "pilot.json")))["meta"] if os.path.exists(os.path.join(d, "pilot.json")) else {}
    check("5 the CLI routes an excluded network to excluded.jsonl, leaves episodes.jsonl clean, records it in meta and exits 0",
          r.returncode == 0 and os.path.getsize(ep) == 0 and len(ex) == 3 and len(meta.get("excluded", [])) == 3
          and meta.get("seeds") == 1 and "Excluded" in open(os.path.join(d, "summary.md")).read(),
          f"rc {r.returncode}, excluded {len(ex)} {r.stderr[-200:]}")
    r2 = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
    # episodes.jsonl is empty here, so a rerun is not refused by size; fill it and check the refusal
    open(ep, "w").write("{}\n")
    r3 = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
    check("5 a finished cell is not overwritten without --force", r3.returncode != 0 and "refusing" in (r3.stderr + r3.stdout)
          and open(ep).read() == "{}\n")
    shutil.rmtree(d, ignore_errors=True)
    # strength resume: complete rows skip; partial or stale rows are refused
    win = lambda Hp, t: dict(t=t, Hp=Hp, method="smooth", strength=[1.0], d_exact=2)  # noqa: E731
    E = dict(seed=1, family="constant", mode="tracking", config="H3b1", regime=dict(partition="connected"), fingerprint=dict(a=1))
    eps = [dict(episode=E, windows=[win(3, 0), win(10, 1)])]
    rows_n = iter([(3, 0), (10, 1)] * 4)  # each row carries its (Hp, t) window, as real strength rows do
    def row(fp):
        Hp, t = next(rows_n)
        return dict(episode=dict(seed=1, family="constant", mode="tracking", config="H3b1", partition="connected",
                                 source_fingerprint=fp), t=t, Hp=Hp)
    def refused(rows):
        try:
            SX.plan_tasks(eps, rows, 2)
            return False
        except SystemExit:
            return True
    ok_done = SX.plan_tasks(eps, [row(dict(a=1)), row(dict(a=1))], 2) == []
    ok_new = len(SX.plan_tasks(eps, [], 2)) == 1
    check("5 strength resume: complete rows skip, none runs, partial and stale rows are refused",
          ok_done and ok_new and refused([row(dict(a=1))]) and refused([row(dict(a=2)), row(dict(a=2))]),
          f"done {ok_done}, new {ok_new}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    steps = [balance_and_connectivity, identical_except_region, random_reproduces_logged,
             independent_reachability_and_masks]
    for f in steps:
        try:
            f()
        except Exception as e:  # a crash is a failure, reported with its name
            import traceback
            traceback.print_exc()
            check(f.__name__ + " (crashed)", False, repr(e))
    if not a.quick:
        try:
            cli_exclusion_and_resume()
        except Exception as e:
            import traceback
            traceback.print_exc()
            check("cli_exclusion_and_resume (crashed)", False, repr(e))
        rec = None
        try:
            rec = grid_paths()
        except Exception as e:
            import traceback
            traceback.print_exc()
            check("grid_paths (crashed)", False, repr(e))
        for f in (controls_and_strength, prop_replay):
            if rec is None:
                break
            try:
                f(rec)
            except Exception as e:
                import traceback
                traceback.print_exc()
                check(f.__name__ + " (crashed)", False, repr(e))
    nf = sum(not ok for _, ok in RESULTS)
    print(f"\n{len(RESULTS) - nf}/{len(RESULTS)} fixtures pass")
    sys.exit(1 if nf else 0)
