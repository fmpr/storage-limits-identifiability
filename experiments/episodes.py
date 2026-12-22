"""Run closed-loop identification experiments for multi-node regions in tracking and bands modes.

The pilot pairs tracking and bands with configuration H2b1, 12 nodes and 4 regions, for 2 seeds and 3 families
(12 episodes of T = 30). Select grid configurations with --nodes, --regions, --configs and --seeds.

Pairing. One SeedSequence per purpose, keyed (ROOT, seed, purpose, ...): instance (seed, 0), event
(seed, 1), schedule (seed, 2, family), noise (seed, 3). The mode and the executor config never enter a key, so the
two modes of a seed share topology, forcing, schedule and noise. Priors (seed, 4, family, t, H') are drawn on the
absolute schedule rows, so F and S, both modes and both horizons see the same prior noise on every shared entry.
Step times are drawn from U[4, T-6]. Terminated episodes keep their valid prefix, and windows need every step
executed. Seeds are clusters, not replications.

Per step (exact.classify): smooth / inert_cert / inert_act / inert_enum / switching / unresolved, |W|, |U|, near switches,
and, where the step's action map is affine near its point:
  P1 (tracking)  rank J_m vs rank(Phi B_free), free = first-stage edges with no bound row in S+W (also: in S),
                 split by whether any node-level storage bound is active anywhere in the predicted horizon.
  P3 (tracking, H = 2, no state bound)  J_1 = J_0 rho (rho I + G_1 G_1')^-1 exactly, G_1 = Phi B_free at the second
                 stage (free sets from S and from S+W); if J_0 has full column rank, the pencil zeros against
                 1 + lambda_i / rho; otherwise "rank deficient".
  P4 (bands)     per block-region coordinate: inactive (every band row with exact positive slack) / boundary (an
                 active row with xi = 0) / violation (an active row with xi > 0), against a nonzero action response.
                 Falsifier: inactive with a response. Hard saturation: violation without one.
Per window (anchors 0..20, H' in HPS): steps with one affine map -> modular ranks and principal angles;
switching steps -> exact union of kernel cones (exact.window_identification); unresolved steps -> dropped
(conservative); more than COMBO_CAP piece combinations -> each switching step keeps only its common rows.
Recovery (H' in REC_HPS): oracle-assisted KKT fits with the exact active masks (S + W) at the truth,
"conditional on the oracle masks"; skipped when a step was dropped or reduced.

Usage: python experiments/episodes.py --pilot [--procs 12] [--out results/pilot]
       python experiments/episodes.py --only SEED,FAMILY,MODE,CONFIG  (one episode, timing)
       python experiments/episodes.py --validate                     (one-sided finite differences on pilot episodes)
Episode runs write episodes.jsonl, excluded.jsonl, maps/, pilot.json and summary.md to the output directory.
Validation writes validate.jsonl and validate.json to its output directory.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from fractions import Fraction as Fr
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from core import (ANCHORS, HPS, L_SCHED, PRIMES, SIGMA_PRIOR, T, TAUS, exact_rank,  # noqa: E402
                        identified_basis_rational, int_seed, pin_spectrum, selections, stack_mod, stream)
from exact import (SMOOTH, Ambiguous, certified_kernel, cfg_fr, common_rows, cone_span, exact_point,  # noqa: E402
                       initial_sets, lift, masks, mod_p, network_pqp, rank_q, row_key, solve_exact, sources,
                       window_identification, classify)
from rhplan.executor import ExecutorConfig, execute  # noqa: E402
from rhplan.instance import PARTITIONS, NoAdmissiblePartition, generate_instance, region_diagnostics  # noqa: E402
from rhplan.plans import FAMILIES, PlanSchedule, sample_schedule, step_schedule  # noqa: E402
from rhplan.rollout import EventSpec, RolloutConfig, forecast, rollout  # noqa: E402
from paths import results  # noqa: E402

CONFIGS = {"H2b1": (2, 1), "H3b1": (3, 1)}
REC_HPS = (1, 2, 4)
COMBO_CAP = 256
PILOT = dict(nodes=12, regions=4, configs=("H2b1",), modes=("tracking", "bands"), seeds=2)
OUT = results("pilot")
# Regime sweep parameters.
#   rho        executor action cost
#   band_rel   None: absolute band width 0.1; else w_r = band_rel x (Phi s0)_r, the region's reference total
#              (the same reference the schedules scale their targets by)
#   spread     alpha in [0, 1]: s0 <- alpha s0 + (1 - alpha) fbar storage, fbar = sum s0 / sum storage. One
#              network-wide fill fraction, so every partition of a network gets the same levels (pairing kept)
#   edge_prob  None: generator default (0.15); larger networks pass 0.15 x 11 / (n - 1) to keep the mean degree
#   recovery   oracle-mask recovery fits (not needed for identification counts; about a third of the run time)
#   partition  "random" (the generator's balanced random assignment; every logged sweep) | "connected" | "connected_outlet"
#              Changes region/Phi only, hence the regional reference totals, band widths,
#              target levels and event masks; network, levels, inflows and outlets are bit-identical across arms
#   kappa      node buffer: executor adds kappa ||s_k - fbar storage||^2, fbar = sum s0 / sum storage. This keeps
#              realised node levels more uniform as the effect of the initial spread wears off.
MAPS_DIR = os.environ.get("RHPLAN_MAPS_DIR")  # set by main to <out>/maps; workers inherit it
#   outlet_reserve  None | M >= 0: every outlet node gets a reserve of depth M. The schedule is drawn from
#              the unshifted instance, then s0, storage and the targets are shifted (targets by Phi @ reserve), so the
#              plan Jacobians equal those of an instance whose outlet floors sit at -M. Tracking, kappa 0, no recovery only.
REGIME0 = dict(rho=0.01, band_rel=None, spread=1.0, edge_prob=None, recovery=True, kappa=0.0, partition="random",
               outlet_reserve=None)


# ---------------------------------------------------------------- episodes

def _schedule(inst, family, seed, events):
    rs = np.random.default_rng(stream(seed, 2, FAMILIES.index(family)))
    if family == "step":
        ref = np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)
        before = ref * rs.uniform(0.5, 1.5, ref.size)
        after = ref * rs.uniform(0.5, 1.5, ref.size)
        return step_schedule(before, after, int(rs.integers(4, T - 5)), L_SCHED)
    return sample_schedule(inst, family, L_SCHED, rs, events=events)


def regime_of(regime=None):
    r = dict(REGIME0, **(regime or {}))
    assert set(r) == set(REGIME0), f"unknown regime keys {set(r) - set(REGIME0)}"
    assert 0.0 <= r["spread"] <= 1.0 and r["rho"] > 0 and (r["band_rel"] is None or r["band_rel"] > 0)
    assert r["kappa"] >= 0
    assert r["partition"] in PARTITIONS, f"unknown partition {r['partition']!r}"
    if r["outlet_reserve"] is not None:
        M = r["outlet_reserve"]
        assert isinstance(M, (int, float)) and not isinstance(M, bool) and np.isfinite(M) and M >= 0, f"bad outlet_reserve {M!r}"
        assert r["kappa"] == 0 and r["spread"] == 1.0 and not r["recovery"], \
            "outlet_reserve is defined for kappa 0, spread 1 and no recovery only (a buffer term or spread does not translate)"
    return r


def make_instance(n, R, seed, regime=None):
    """generate_instance with the regime's edge probability and fill spread. The spread transform depends only on
    s0 and storage, which do not depend on R, so all partitions of one network share their levels."""
    r = regime_of(regime)
    kw = {} if r["edge_prob"] is None else dict(extra_edge_prob=r["edge_prob"])
    inst = generate_instance(n, R, seed=int_seed(stream(seed, 0)), partition=r["partition"], **kw)
    if r["spread"] == 1.0:
        return inst
    s0, sto = np.asarray(inst.s0, float), np.asarray(inst.storage, float)
    a = r["spread"]
    s0n = np.clip(a * s0 + (1.0 - a) * (s0.sum() / sto.sum()) * sto, 0.0, sto)
    s0n.setflags(write=False)
    return dataclasses.replace(inst, s0=s0n)


def apply_outlet_reserve(inst, sched, M):
    """The outlet reserve of depth M: M added to the initial level and the storage of every outlet
    node, Phi @ reserve added to every target (and to the region-shaped schedule parameters, so they stay consistent with
    the targets). Everything else is untouched. Returns (instance, schedule)."""
    out = np.zeros(inst.n_nodes)
    out[np.unique(np.asarray(inst.outlet_nodes, int))] = float(M)
    off = np.asarray(inst.Phi, float) @ out
    s0, sto = np.asarray(inst.s0, float) + out, np.asarray(inst.storage, float) + out
    s0.setflags(write=False)
    sto.setflags(write=False)
    params = {k: (np.asarray(v, float) + off if k in ("level", "before", "after", "base") else v) for k, v in sched.params.items()}
    return (dataclasses.replace(inst, s0=s0, storage=sto),
            PlanSchedule(targets=np.asarray(sched.targets, float) + off[None, :], family=sched.family, params=params))


def reserve_offset(inst, M):
    """Phi @ reserve, the region-total shift of the reserve (zeros when M is None)."""
    out = np.zeros(inst.n_nodes)
    if M is not None:
        out[np.unique(np.asarray(inst.outlet_nodes, int))] = float(M)
    return np.asarray(inst.Phi, float) @ out


def reserve_bound(inst, horizon):
    """(T + H) x the largest outflow capacity of any outlet node (its outlet edge plus its outgoing internal edges): an upper
    bound on what an outlet can lose over the episode, so a reserve at least this deep keeps every outlet off its floor."""
    cap, edges, E = np.asarray(inst.capacity, float), np.asarray(inst.edges, int), int(inst.n_edges)
    best = 0.0
    for k, node in enumerate(np.asarray(inst.outlet_nodes, int)):
        out = cap[E + k] + sum(cap[e] for e in range(E) if edges[e, 0] == node)
        best = max(best, float(out))
    return (T + horizon) * best


def episode_parts(seed, family, cfg_name, mode, n, R, nested=False, regime=None):
    """Everything before the rollout, on the UNSHIFTED instance: (inst, cfg, sched, rcfg). The outlet reserve is applied
    after this, so the schedule, the event nodes and the band widths are those of the baseline arm."""
    H, b = CONFIGS[cfg_name]
    r = regime_of(regime)
    if nested and r["partition"] != "random":
        raise ValueError("nested targets are only defined for the random partition")
    if r["outlet_reserve"] is not None and (nested or mode != "tracking"):
        raise ValueError("outlet_reserve is defined for tracking mode without nested targets only")
    inst = make_instance(n, R, seed, r)
    kw = dict(rho=r["rho"])
    if r["kappa"]:
        kw.update(node_buffer=r["kappa"], buffer_frac=float(np.sum(inst.s0) / np.sum(inst.storage)))
    if r["band_rel"] is not None:
        ref = np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)
        kw["band_width"] = tuple(float(v) for v in r["band_rel"] * ref)
    cfg = ExecutorConfig(horizon=H, block_len=b, mode=mode, **kw)
    re = np.random.default_rng(stream(seed, 1))
    start = int(re.integers(6, T - 9))
    nodes = tuple(int(v) for v in sorted(re.choice(inst.n_nodes, 2, replace=False)))
    events = (EventSpec(start, 4, nodes, 2.0),)
    if nested and R < n:
        fine = make_instance(n, n, seed, r)
        assert all(np.array_equal(getattr(fine, k), getattr(inst, k)) for k in ("B", "capacity", "storage", "s0",
                                                                               "inflow_mean", "inflow_std"))
        agg = np.zeros((n, R))
        agg[np.asarray(fine.region), np.asarray(inst.region)] = 1.0  # fine region of node i -> coarse region of node i
        sched = PlanSchedule(targets=_schedule(fine, family, seed, events).targets @ agg, family=family,
                             params={"nested_from": n})
    else:
        sched = _schedule(inst, family, seed, events)
    assert T - 1 + (cfg.n_blocks - 1) * b < L_SCHED, "schedule would clamp"
    rcfg = RolloutConfig(n_steps=T, executor=cfg, noise=True, events=events)
    return inst, cfg, sched, rcfg


def make_episode(seed, family, cfg_name, mode, n, R, nested=False, regime=None):
    """Build and run an episode for the specified network size, regional partition and executor mode.

    nested=True: the schedule is drawn for the n-region partition of the same network (one node per
    region) and summed into the R regions, so targets are nested across region counts and only aggregation differs.
    regime: see REGIME0, which is used when regime is None. With regime["outlet_reserve"] = M the returned
    instance and schedule are the shifted ones (the rollout runs on them)."""
    r = regime_of(regime)
    inst, cfg, sched, rcfg = episode_parts(seed, family, cfg_name, mode, n, R, nested, r)
    if r["outlet_reserve"] is not None:
        inst, sched = apply_outlet_reserve(inst, sched, r["outlet_reserve"])
    ep = rollout(inst, sched.as_plan_fn(cfg), rcfg, seed=int_seed(stream(seed, 3)))
    return inst, cfg, sched, rcfg, ep


def _hash_arrays(*arrs):
    m = hashlib.sha256()
    for a in arrs:
        a = np.ascontiguousarray(np.asarray(a))
        if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
            raise ValueError("a fingerprint input holds NaN or inf: such an episode is never fingerprinted")
        m.update(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return m.hexdigest()[:16]


def episode_fingerprint(inst, sched, ep):
    """Hashes of the instance arrays (region and Phi included), the schedule targets and the rollout (states, actions).
    Every pass that rebuilds an episode (controls, strengths, replays) must reproduce the first pass's values."""
    return dict(instance=_hash_arrays(inst.edges, inst.outlet_nodes, inst.B, inst.capacity, inst.storage, inst.region,
                                      inst.Phi, inst.inflow_mean, inst.inflow_std, inst.s0),
                schedule=_hash_arrays(sched.targets), rollout=_hash_arrays(ep.states, ep.actions))


def partition_of(E):
    """Read the partition arm from a top-level partition string or from the regime, defaulting to "random"."""
    p = E.get("partition")
    if isinstance(p, str):
        return p
    return (E.get("regime") or {}).get("partition", "random")


def check_fingerprint(E, inst, sched, ep):
    """Return True if the rebuilt episode matches the logged fingerprint or None for a random baseline without
    a fingerprint. Raise on a mismatch so a different episode cannot be analysed silently."""
    want = E.get("fingerprint")
    if want is None:
        # A fingerprint is required for a connected partition or an outlet reserve.
        if partition_of(E) != "random" or reserve_of(E) is not None:
            raise AssertionError(f"{partition_of(E)} record (reserve {reserve_of(E)}) without a fingerprint (seed {E.get('seed')}, {E.get('family')})")
        return None
    got = episode_fingerprint(inst, sched, ep)
    if got != want:
        raise AssertionError(f"rebuilt episode differs from the logged one (seed {E['seed']}, {E['family']}, "
                             f"partition {partition_of(E)}): logged {want}, rebuilt {got}")
    return True


def partition_record(inst, sched, cfg, rcfg):
    """Record how region assignment changes the instance, reference totals and schedule for the episode."""
    region = np.asarray(inst.region)
    R = int(inst.n_regions)
    ref = np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)
    ev_nodes = sorted({int(i) for e in rcfg.events for i in e.nodes})
    ev_regions = sorted({int(region[i]) for i in ev_nodes})
    low = None
    if sched.family == "event_response" and "base" in sched.params:  # nested schedules keep no base: mask not recorded
        low = (np.asarray(sched.targets, float) < np.asarray(sched.params["base"], float)[None, :]).tolist()
    return dict(info=inst.partition_info, region=[int(v) for v in region],
                regions=region_diagnostics(inst),
                storage_total=[float(v) for v in np.asarray(inst.Phi, float) @ np.asarray(inst.storage, float)],
                inflow_total=[float(v) for v in np.asarray(inst.Phi, float) @ np.asarray(inst.inflow_mean, float)],
                outlets_per_region=[int(np.sum(region[np.asarray(inst.outlet_nodes)] == r)) for r in range(R)],
                ref=[float(v) for v in ref], ref_median=float(np.median(ref)),
                band_width=[float(v) for v in np.broadcast_to(np.asarray(cfg.band_width, float), (R,))],
                schedule_rel=(np.asarray(sched.targets, float) / ref[None, :]).tolist(),
                event_nodes=ev_nodes, event_regions=ev_regions, event_response_low=low)


class Timer:
    def __init__(self):
        self.t = collections.Counter()

    @contextlib.contextmanager
    def __call__(self, key):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.t[key] += time.perf_counter() - t0


# ---------------------------------------------------------------- outlet-reserve records

def contact_row(inst, res):
    """Row-type contact of one executor call: which node storage rows are solver-active. 'today' is the level after the
    applied action (day 1), 'future' the later predicted levels; outlet rows are not split by day."""
    outl = set(int(o) for o in np.asarray(inst.outlet_nodes, int))
    lo, hi = np.asarray(res.active["s_lo"], bool), np.asarray(res.active["s_hi"], bool)
    row = {}
    for key, A in (("floor", lo), ("ceil", hi)):
        nodes = set(np.flatnonzero(A.any(axis=0)).tolist())
        row[f"out_{key}"] = bool(nodes & outl)
        row[f"int_{key}"] = bool(nodes - outl)
        row[f"int_{key}_today"] = bool(set(np.flatnonzero(A[0]).tolist()) - outl)
        row[f"int_{key}_future"] = bool(set(np.flatnonzero(A[1:].any(axis=0)).tolist()) - outl)
    row["any"] = bool(lo.any() or hi.any())
    return row


def gate_update(acc, rows, inst, res):
    """Accumulate one executor call into the gate and the contact rows: whether an outlet floor row is solver-active, and the
    smallest predicted outlet level over the call's WHOLE forecast horizon (res.s holds days 1..H; the last executed step's
    horizon is included, which is where a too-small reserve would show first)."""
    rows.append(contact_row(inst, res))
    acc["calls"] += 1
    acc["floor_active"] += int(rows[-1]["out_floor"])
    lv = np.asarray(res.s, float)[:, np.unique(np.asarray(inst.outlet_nodes, int))]
    if not np.all(np.isfinite(lv)):  # Python's min drops a NaN silently: count it instead
        acc["nonfinite"] = acc.get("nonfinite", 0) + 1
    else:
        acc["min_slack"] = min(acc["min_slack"], float(np.min(lv)))


def reserve_of(E):
    """Read the outlet reserve from the top level or the regime, defaulting to None.
    If both the top-level reserve and the regime are present, their values must agree."""
    top = E.get("outlet_reserve") if "outlet_reserve" in E else None
    reg = (E.get("regime") or {}).get("outlet_reserve")
    if "outlet_reserve" in E and "regime" in E and top != reg:
        raise AssertionError(f"record carries outlet_reserve {top!r} at top level but {reg!r} in its regime")
    return top if "outlet_reserve" in E else reg


def assert_one_reserve(recs, where):
    """One reserve value per cell directory: a baseline record in a reserve cell (or the reverse) is refused."""
    vals = {reserve_of(r.get("episode", r)) for r in recs}
    assert len(vals) <= 1, f"{where} mixes outlet reserves {vals}: one reserve per cell directory"


def contact_total(rows):
    keys = ("any", "out_floor", "out_ceil", "int_floor", "int_ceil", "int_floor_today", "int_floor_future",
            "int_ceil_today", "int_ceil_future")
    return dict(calls=len(rows), **{k: int(sum(r[k] for r in rows)) for k in keys})


def outlet_gate(inst, ep, acc, M, bound, T_eff):
    """Per-episode gate of the reserve arm: no outlet floor row solver-active in any executor call, every predicted outlet
    level of every call (the last step's forecast horizon included) strictly above the floor, and zero realised outlet
    shortfall. Reported for every arm; read only for the reserve arm."""
    outl = np.unique(np.asarray(inst.outlet_nodes, int))
    sf = np.asarray(ep.shortfall, float)
    # Require inactive outlet floors, strictly positive predicted slack and zero realised outlet shortfall.
    # Check that every executed step was seen and that the minimum predicted slack is finite.
    # A terminated episode also fails: its terminating (infeasible) executor call is not re-executed, so the gate cannot see it.
    calls_ok = bool(T_eff > 0 and acc["calls"] == T_eff)
    finite = bool(np.isfinite(acc["min_slack"]) and acc.get("nonfinite", 0) == 0)
    term = getattr(ep, "terminated_at", None)
    ok = bool(acc["floor_active"] == 0 and acc["min_slack"] > 0.0 and float(sf[:, outl].max(initial=0.0)) == 0.0 and calls_ok and finite
              and term is None)
    return dict(ok=ok, calls_ok=calls_ok, slack_finite=finite, nonfinite_calls=int(acc.get("nonfinite", 0)),
                terminated_at=None if term is None else int(term), calls_expected=int(T_eff), floor_active_calls=int(acc["floor_active"]), min_pred_outlet_slack=float(acc["min_slack"]),
                max_outlet_shortfall=float(sf[:, outl].max(initial=0.0)), calls=int(acc["calls"]), M=float(M),
                bound=float(bound), M_ge_bound=bool(M >= bound))


def reserve_record(inst_u, cfg, sched_u, rcfg_u, inst, sched, ep, M, seed):
    """What the reserve changes and what it must not change: M, the capacity bound, the unshifted reference and schedule
    metadata, event specification, overflow and shortfall by node type, termination, array fingerprints of the shifted
    arrays, and the baseline rollout's realised inflows compared over the common executed prefix."""
    outl = np.unique(np.asarray(inst.outlet_nodes, int))
    interior = np.setdiff1d(np.arange(inst.n_nodes), outl)
    ep0 = rollout(inst_u, sched_u.as_plan_fn(cfg), rcfg_u, seed=int_seed(stream(seed, 3)))
    k = min(int(ep.actions.shape[0]), int(ep0.actions.shape[0]))
    infl, infl0 = np.asarray(ep.inflows, float)[:k], np.asarray(ep0.inflows, float)[:k]
    ov, sf = np.asarray(ep.overflow, float), np.asarray(ep.shortfall, float)
    ref_u = np.asarray(inst_u.Phi, float) @ np.asarray(inst_u.s0, float)
    # baseline_fingerprint must equal the baseline arm's logged fingerprint (the report checks it)
    return dict(M=float(M), baseline_fingerprint=episode_fingerprint(inst_u, sched_u, ep0),
                bound=reserve_bound(inst_u, cfg.horizon), outlet_nodes=[int(v) for v in outl],
                ref_unshifted=[float(v) for v in ref_u], ref_median_unshifted=float(np.median(ref_u)),
                cap_median=float(np.median(inst_u.capacity)),
                events=[dict(start=int(e.start), duration=int(e.duration), nodes=[int(v) for v in e.nodes], multiplier=float(e.multiplier))
                        for e in rcfg_u.events],
                schedule_unshifted_fp=_hash_arrays(sched_u.targets), instance_unshifted_fp=_hash_arrays(inst_u.s0, inst_u.storage),
                shifted_fp=dict(s0=_hash_arrays(inst.s0), storage=_hash_arrays(inst.storage), targets=_hash_arrays(sched.targets)),
                overflow=dict(outlet=float(ov[:, outl].sum()), interior=float(ov[:, interior].sum()) if interior.size else 0.0),
                shortfall=dict(outlet=float(sf[:, outl].sum()), interior=float(sf[:, interior].sum()) if interior.size else 0.0),
                terminated_at=None if ep.terminated_at is None else int(ep.terminated_at),
                baseline_terminated_at=None if ep0.terminated_at is None else int(ep0.terminated_at),
                prefix_steps=k, inflow_match=bool(k > 0 and infl.shape == infl0.shape and np.array_equal(infl, infl0)),
                inflow_max_abs_diff=float(np.max(np.abs(infl - infl0))) if infl.size else 0.0)


# ---------------------------------------------------------------- per-step diagnostics

def analyse_step(inst, cfg, s, x, u, res, enumerate_inert=False):
    P = network_pqp(inst, cfg, s, x, u)
    strong0, U = initial_sets(P, inst, cfg, u, res)
    return P, classify(P, strong0, U, enumerate_inert=enumerate_inert)


def int_rank(A):
    A = np.asarray(A, np.int64)
    return 0 if A.size == 0 else rank_q(A.tolist(), A.shape[1])


def p3_check(inst, cfg, P, sc):
    """J_1 = J_0 rho (rho I + G_1 G_1')^-1 over Q, with G_1 = Phi B_free at the second stage."""
    R = inst.n_regions
    B, Phi = np.rint(inst.B).astype(np.int64), np.rint(inst.Phi).astype(np.int64)
    rho = cfg_fr(cfg.rho)
    J0 = [row[:R] for row in sc.Jobs]
    J1 = [row[R:2 * R] for row in sc.Jobs]
    out = {}
    eig = {}
    for name, rows in (("S", sc.strong), ("SW", sc.strong + sc.weak)):
        mk = masks(P, rows)
        free1 = ~(mk["a_lo"][1] | mk["a_hi"][1])
        G = Phi @ B[:, free1]
        GG = G @ G.T
        K = (rho.numerator * np.eye(R, dtype=np.int64) + rho.denominator * GG).tolist()
        W = solve_exact(K, [[Fr(rho.numerator * int(i == j)) for j in range(R)] for i in range(R)])
        out[f"identity_{name}"] = all(J1[i][j] == sum((J0[i][k] * W[k][j] for k in range(R)), Fr(0))
                                      for i in range(len(J0)) for j in range(R))
        eig[name] = np.linalg.eigvalsh(GG.astype(float))
    out["rank_J0"] = rank_q(J0, R)
    name = "S" if out["identity_S"] else ("SW" if out["identity_SW"] else None)
    if name is not None:
        from decay import pencil_zeros
        Jf = np.array([[float(v) for v in row] for row in sc.Jobs])
        zs, _ = pencil_zeros(Jf, 2, 1, R)
        pred = np.sort(1.0 + np.maximum(eig[name], 0.0) / float(rho))
        found = np.sort(np.abs(zs))
        out["pred_z"] = [round(float(v), 4) for v in pred]
        out["found_z"] = [round(float(v), 4) for v in found]
        if out["rank_J0"] == R:
            out["z_match"] = int(sum(found.size > 0 and np.min(np.abs(found - p) / p) < 0.01 for p in pred))
    return out


def p4_coords(inst, cfg, P, sc):
    """Per block-region coordinate: band-row class and whether the first action responds to it."""
    H, L, R, m = cfg.horizon, cfg.block_len, inst.n_regions, inst.n_actions
    act = set(sc.strong) | set(sc.weak)
    na, nxi = H * m, H * R
    lo0, hi0 = P.offsets["b_lo"][0].start, P.offsets["b_hi"][0].start
    out = []
    for k in range(cfg.n_blocks):
        for r in range(R):
            cls = "inactive"
            for h in range(H):
                if h // L != k:
                    continue
                for start, xoff in ((lo0, na), (hi0, na + nxi)):
                    if start + h * R + r in act:
                        if sc.y[xoff + h * R + r] > 0:
                            cls = "violation"
                        elif cls == "inactive":
                            cls = "boundary"
            resp = any(row[k * R + r] != 0 for row in sc.Jobs)
            out.append((k, r, cls, bool(resp)))
    return out


def step_record(t, inst, cfg, P, sc):
    rec = dict(t=t, status=sc.status, reasons=list(sc.reasons), n_strong=len(sc.strong), n_weak=len(sc.weak),
               n_U=len(sc.U), near=[(row_key(P, i)[0], kind, v) for i, kind, v in sc.near],
               licq_weak=sc.licq_weak, n_polish=sc.n_polish, n_enum=sc.n_enum, basic_reduced=sc.basic_reduced)
    if sc.y is None:
        return rec
    mk = masks(P, set(sc.strong) | set(sc.weak))
    rec["state_bound"] = bool(mk["s_lo"].any() or mk["s_hi"].any())
    # P1 tests the rank law for kappa = 0. With a node buffer the Hessian couples nodes and the action rank can
    # exceed rank(Phi B_free) even without a node bound, so the comparison is descriptive for kappa > 0.
    rec["p1_applicable"] = not cfg.node_buffer
    rec["weak_keys"] = dict(collections.Counter(row_key(P, i)[0] for i in sc.weak))
    if sc.status == "switching":
        rec["n_pieces"] = len(sc.pieces)
        rec["witness"] = [[row_key(P, i)[0] for i in T] for T in sc.witness]
    if sc.status not in SMOOTH:
        return rec
    B, Phi = np.rint(inst.B).astype(np.int64), np.rint(inst.Phi).astype(np.int64)
    rec["rank_obs"] = rank_q(sc.Jobs, P.d)
    ms = masks(P, sc.strong)
    rec["rank_phib_free"] = int_rank(Phi @ B[:, ~(mk["a_lo"][0] | mk["a_hi"][0])])
    rec["rank_phib_free_S"] = int_rank(Phi @ B[:, ~(ms["a_lo"][0] | ms["a_hi"][0])])
    if (cfg.mode == "tracking" and cfg.horizon == 2 and cfg.n_blocks == 2 and not rec["state_bound"]
            and not cfg.node_buffer):  # P3's closed form has no node-buffer term
        rec["p3"] = p3_check(inst, cfg, P, sc)
    if cfg.mode == "bands":
        rec["p4"] = p4_coords(inst, cfg, P, sc)
    return rec


# ---------------------------------------------------------------- one episode

def step_models(scs, d_u):
    """Per step: list of (Jobs, cone rows) pieces for window_identification."""
    out = []
    for sc in scs:
        if sc.status in SMOOTH:
            out.append([(sc.Jobs, [])])
        elif sc.status == "switching":
            out.append([(pc.Jobs, pc.rows) for pc in sc.pieces])
        else:
            out.append([([], [])])
    return out


def fill_spread(inst, states):
    """Realised node-level spread: sd of fill fractions s_i / storage_i, network-wide and within multi-node regions
    (mean over steps; the region figure is None when every region has one node)."""
    f = np.asarray(states, float) / np.asarray(inst.storage, float)
    reg = np.asarray(inst.region)
    multi = [np.flatnonzero(reg == k) for k in range(inst.n_regions) if np.sum(reg == k) > 1]
    within = [float(np.mean([f[t, ix].std() for ix in multi])) for t in range(f.shape[0])] if multi else None
    return dict(fill_sd_network=float(np.mean(f.std(axis=1))),
                fill_sd_region=None if within is None else float(np.mean(within)))


def identified_basis(E0, K, d_u):
    """Exact basis (Fractions) of the identified current-plan functionals {c : c' E0 k = 0 for every k in ker M}, i.e.
    the null space of (E0 K)' over Q. A floating-point complement can pick the wrong subspace."""
    E0 = np.rint(np.asarray(E0)).astype(np.int64)
    nz = [np.flatnonzero(E0[i]) for i in range(d_u)]
    rows = [[sum((int(E0[i, c]) * k[c] for c in nz[i]), Fr(0)) for i in range(d_u)] for k in K]
    return certified_kernel(rows, d_u)[0] if rows else [[Fr(int(i == j)) for j in range(d_u)] for i in range(d_u)]


def precision_spectrum(M, E0, K, d_ex, basis=None):
    """Noise-aware identification. Model the window's logged first actions
    as M theta + noise with iid sd sigma per action coordinate and step, theta = every plan coordinate the window
    touches (non-current blocks are nuisance). A current-plan functional c is estimable iff E0'c is orthogonal to ker M;
    its BLUE has variance sigma^2 (E0'c)' (M'M)^+ (E0'c). On an orthonormal basis Q of the identified subspace the
    covariance is B B' with B = Q' E0 V_r S_r^-1 (thin SVD of M at its exact rank), so the strengths are
    1 / singular values of B: computed from the factor, never from the squared covariance.
    Returns (strengths descending, diagnostics). A direction's standard error is sigma / strength. strengths is None
    when the computation is numerically unreliable (never reported as perfect identification)."""
    if d_ex == 0:
        return [], {}
    d_u, dim = E0.shape
    rM = dim - len(K)
    if basis is None:
        basis = identified_basis(E0, K, d_u)
    assert len(basis) == d_ex, "identified basis dimension differs from d_exact"
    Qb = np.linalg.qr(np.array([[float(v) for v in b] for b in basis]).T)[0]  # (d_u, d_ex), orthonormal
    _, S, Vt = np.linalg.svd(M, full_matrices=False)
    B = (Qb.T @ E0 @ Vt[:rM].T) / S[:rM]
    g = np.linalg.svd(B, compute_uv=False)
    Kf = np.array([[float(v) for v in k] for k in K]).T if K else np.zeros((dim, 0))
    diag = dict(sv_M_min=float(S[rM - 1]) if rM else 0.0, sv_M_max=float(S[0]) if S.size else 0.0,
                estimability_resid=float(np.linalg.norm(Qb.T @ E0 @ Kf) / max(1.0, np.linalg.norm(Kf))) if K else 0.0)
    ok = g.size == d_ex and np.all(np.isfinite(g)) and g[-1] > 0 and (rM == 0 or S[rM - 1] > 1e-14 * S[0])
    diag["ok"] = bool(ok)
    return (sorted((float(1.0 / v) for v in g), reverse=True) if ok else None), diag


def performance(inst, cfg, sched, ep, T_eff, ref=None):
    """Measure realised next-state tracking error relative to each region's reference total.

    Compare region totals with the first plan block and record band violations, contacts and action size.
    The executor's storage bounds are hard, so this measure omits overflow and shortfall."""
    Phi = np.asarray(inst.Phi, float)
    if ref is None:  # the outlet-reserve arm passes the UNSHIFTED reference (the shift cancels in tot - tgt)
        ref = Phi @ np.asarray(inst.s0, float)
    tot = np.asarray(ep.states[1:T_eff + 1], float) @ Phi.T
    tgt = np.stack([sched.plan_at(t, cfg)[0] for t in range(T_eff)])
    dev = (tot - tgt) / ref
    a = np.asarray(ep.actions[:T_eff], float)
    out = dict(track_rmse_rel=float(np.sqrt(np.mean(dev ** 2))), action_l2_mean=float(np.mean(np.linalg.norm(a, axis=1))),
               action_rms_cap=float(np.sqrt(np.mean((a / np.asarray(inst.capacity, float)) ** 2))))
    if cfg.mode == "bands":
        w = np.broadcast_to(np.asarray(cfg.band_width, float), ref.shape)
        gap = np.abs(tot - tgt) - w
        out.update(band_violation_rate=float(np.mean(gap > 1e-9)), band_contact_rate=float(np.mean(np.abs(gap) <= 1e-6)))
    return out


def run_episode(task):
    seed, family, mode, cfg_name, n, R, *rest = task
    nested = bool(rest and rest[0])
    regime = regime_of(rest[1] if len(rest) > 1 else None)
    from kkt_window import window_fit  # cvxpy import inside the worker

    tm = Timer()
    t_start = time.perf_counter()
    try:
        inst, cfg, sched, rcfg, ep = make_episode(seed, family, cfg_name, mode, n, R, nested, regime)
    except NoAdmissiblePartition as e:
        # Recorded, not fatal: the network has no partition for this arm, so it leaves the pairs (the other arms keep it).
        return dict(episode=dict(seed=seed, family=family, mode=mode, config=cfg_name, nodes=n, regions=R, nested=nested,
                                 regime=regime, partition=dict(info=dict(arm=e.arm, n_candidates=0)), excluded=True,
                                 exclusion_reason=str(e)), steps=[], windows=[])
    T_eff = int(ep.actions.shape[0])
    M_res = regime["outlet_reserve"]
    if T_eff == 0:  # terminated at step 0: nothing to analyse; recorded (with a failed gate for the reserve arm), not a crash
        rec0 = dict(seed=seed, family=family, mode=mode, config=cfg_name, nodes=n, regions=R, nested=nested, T_eff=0,
                    terminated_at=None if ep.terminated_at is None else int(ep.terminated_at), regime=regime, excluded=False,
                    n_actions=int(inst.n_actions), n_edges=int(inst.n_edges), fingerprint=episode_fingerprint(inst, sched, ep))
        if M_res is not None:
            rec0["reserve"] = dict(M=float(M_res), gate=dict(ok=False, reason="terminated at step 0"))
        return dict(episode=rec0, steps=[], windows=[])
    # Unshifted view (the baseline arm's instance and schedule): every reference, threshold and schedule record below is
    # taken from it, so the reserve arm's noise-aware scales and event masks are the baseline's.
    if M_res is None:
        inst_u, sched_u, rcfg_u, off = inst, sched, rcfg, np.zeros(R)
    else:
        inst_u, _cfg_u, sched_u, rcfg_u = episode_parts(seed, family, cfg_name, mode, n, R, nested, regime)
        off = reserve_offset(inst_u, M_res)
    base = dict(seed=seed, family=family, mode=mode, config=cfg_name, nodes=n, regions=R, nested=nested, T_eff=T_eff,
                terminated_at=None if ep.terminated_at is None else int(ep.terminated_at),
                n_actions=int(inst.n_actions), regime=regime, n_edges=int(inst.n_edges), excluded=False,
                fingerprint=episode_fingerprint(inst, sched, ep), partition=partition_record(inst_u, sched_u, cfg, rcfg_u))
    if M_res is not None:
        base["reserve"] = reserve_record(inst_u, cfg, sched_u, rcfg_u, inst, sched, ep, M_res, seed)
    totals = np.asarray(ep.states, float) @ np.asarray(inst.Phi, float).T - off[None, :]
    wv = np.broadcast_to(np.asarray(cfg.band_width, float), (R,))
    base["band_width_rel"] = float(np.median(wv) / np.median(totals))  # median band width in median regional reference units
    base["band_width_rel_region"] = float(np.median(wv / np.median(totals, axis=0)))  # per region, then median
    base.update(fill_spread(inst, ep.states))
    base["fill_coords"] = "reserve" if M_res is not None else "original"  # fill fractions of the shifted levels are reserve coordinates
    # Scales for the noise-aware measure: sigma relative to capacity, standard errors relative to the plan scale.
    base["cap_median"] = float(np.median(inst.capacity))
    base["ref_median"] = float(np.median(np.asarray(inst_u.Phi, float) @ np.asarray(inst_u.s0, float)))  # unshifted
    base["capacity"] = [float(v) for v in inst.capacity]  # full vectors for alternative scalings
    base["ref"] = [float(v) for v in np.asarray(inst_u.Phi, float) @ np.asarray(inst_u.s0, float)]  # unshifted
    H, K = cfg.horizon, cfg.n_blocks
    d_u = K * R
    xs = [forecast(inst, t, H, rcfg.events) for t in range(T_eff)]
    Ps, scs, steps = [], [], []
    contact_rows, gate_acc = [], dict(floor_active=0, min_slack=np.inf, calls=0)
    for t in range(T_eff):
        u = sched.plan_at(t, cfg)
        with tm("executor"):
            res = execute(inst, ep.states[t], xs[t], u, cfg)
        gate_update(gate_acc, contact_rows, inst, res)
        assert np.allclose(res.a[0], ep.actions[t], atol=1e-9), "re-executed action differs from the log"
        with tm("classify"):
            P, sc = analyse_step(inst, cfg, ep.states[t], xs[t], u, res)
        Ps.append(P)
        scs.append(sc)
        steps.append(step_record(t, inst, cfg, P, sc))
        # Over every executor call, independent of the exact classification.
        steps[-1]["node_bound_exec"] = bool(np.any(res.active["s_lo"]) or np.any(res.active["s_hi"]))
        if sc.status in SMOOTH and sc.Jobs is not None:  # response strength, not just its rank
            sv = np.linalg.svd(np.array([[float(v) for v in row] for row in sc.Jobs]).reshape(-1, d_u), compute_uv=False)
            nz = sv[: rank_q(sc.Jobs, d_u)]
            steps[-1]["sv_max"] = float(sv[0]) if sv.size else 0.0
            steps[-1]["sv_min_nz"] = float(nz[-1]) if nz.size else 0.0
    base.update(performance(inst, cfg, sched, ep, T_eff, ref=np.asarray(inst_u.Phi, float) @ np.asarray(inst_u.s0, float)))
    base["contact"] = contact_total(contact_rows)
    if M_res is not None:
        base["reserve"]["gate"] = outlet_gate(inst, ep, gate_acc, M_res, base["reserve"]["bound"], T_eff)
    jmod = {}

    def jm(t, rows=None):
        key = (t, None if rows is None else tuple(rows))
        if key not in jmod:
            J = scs[t].Jobs if rows is None else rows
            jmod[key] = {p: mod_p(J, d_u, p) for p in PRIMES}
        return jmod[key]

    models_all = step_models(scs, d_u)
    windows = []
    # Cache for later analyses without rerollout or reclassification: float
    # first-action Jacobians per step (rows = action coordinates in inst order, columns = plan coordinates block-major,
    # NaN where no single affine map), and per window the identified current-plan basis.
    maps = dict(windows={})
    maps["Jobs"] = np.full((T_eff, int(inst.n_actions), d_u), np.nan)
    for t_, sc_ in enumerate(scs):
        if sc_.status in SMOOTH and sc_.Jobs is not None:
            maps["Jobs"][t_] = np.array([[float(v) for v in row] for row in sc_.Jobs]).reshape(-1, d_u)
    for t in ANCHORS:
        for Hp in HPS:
            if t + Hp > T_eff:
                continue
            w = dict(t=t, Hp=Hp)
            plans = [sched.plan_at(t + j, cfg) for j in range(Hp)]
            w["exposed"] = bool(any(np.ptp(np.stack(plans), axis=0).ravel() > 1e-12))
            st = [scs[t + j].status for j in range(Hp)]
            w["n_switching"] = st.count("switching")
            w["n_unresolved"] = st.count("unresolved")
            w["state_bound_steps"] = [j for j in range(Hp) if steps[t + j].get("state_bound")]
            Es, cols, cur = selections(cfg, t, Hp, R)
            models = list(models_all[t:t + Hp])
            ncomb = math.prod(len(m) for m in models)
            w["fallback"] = ncomb > COMBO_CAP
            if w["fallback"]:
                models = [[(common_rows(scs[t + j].pieces)[0], [])] if st[j] == "switching" else models[j]
                          for j in range(Hp)]
            single = all(len(m) == 1 for m in models)
            w["method"] = ("cone" if not single else
                           "smooth" if not (w["n_unresolved"] or w["fallback"]) else "reduced")
            # Dropped (unresolved) steps and common-row fallbacks only remove observations: the count is then a
            # lower bound on the window's identification.
            reduced = bool(w["n_unresolved"] or w["fallback"])
            if single:
                with tm("windows"):
                    Jm, Jf, Mq = [], [], []
                    for j, m in enumerate(models):
                        J = m[0][0]
                        if st[j] in SMOOTH:
                            Jm.append(jm(t + j))
                        elif J:
                            Jm.append({p: mod_p(J, d_u, p) for p in PRIMES})
                        else:
                            Jm.append({p: np.zeros((0, d_u), np.int64) for p in PRIMES})
                        Jf.append(np.array([[float(v) for v in row] for row in J]).reshape(-1, d_u))
                        Mq += lift(J, sources(Es[j]))
                    Mm = stack_mod(Jm, Es)
                    rM_p, dis1 = exact_rank(Mm)
                    rU_p, dis2 = exact_rank({p: np.vstack([Mm[p], Es[0]]) for p in PRIMES})
                    # Certified counts over Q (modular ranks are kept for comparison only).
                    dim = int(cols.size)
                    K, by_sel = certified_kernel(Mq, dim)
                    src0 = [int(np.flatnonzero(Es[0][k])[0]) for k in range(d_u)]
                    rM = dim - len(K)
                    d_ex = d_u - rank_q([[k[c] for c in src0] for k in K], d_u)
                    Kc, _ = certified_kernel([[row[c] for c in cur] for row in Mq], len(cur))
                    w.update(dim_theta=dim, rank_M=rM, d_exact=d_ex, d_lb=d_ex, d_known=len(cur) - len(Kc),
                             d_exact_modp=rM_p + d_u - rU_p, prime_disagree=bool(dis1 or dis2),
                             kernel_by_selection=by_sel)
                    M = np.vstack([J @ E for J, E in zip(Jf, Es)])
                    if rM > 0:
                        sines, U, gap, _ = pin_spectrum(M, Es[0].astype(float), rM)
                    else:
                        sines, U, gap = np.ones(d_u), np.eye(d_u), float("inf")
                    w["sines"] = [float(v) for v in sines]
                    w["gap_M"] = gap
                    basis = identified_basis(Es[0], K, d_u)
                    w["strength"], w["strength_diag"] = precision_spectrum(M, Es[0].astype(float), K, d_ex, basis)
                    maps["windows"][(t, Hp)] = np.array([[float(v) for v in b] for b in basis]).reshape(-1, d_u)
                    for tau in TAUS:
                        w[f"n_le_{tau:.0e}"] = int(np.sum(sines <= tau))
                wi = None
            else:
                with tm("cones"):
                    try:
                        wi = window_identification(models, Es)
                        w.update(d_exact=wi["d_cur"], d_lb=wi["d_lb"])
                    except Ambiguous as e:
                        # An uncertified cone decision: keep only the cone-free bound (complete pieces).
                        wi = window_identification([[(J, []) for J, _ in m] for m in models], Es)
                        w.update(d_exact=wi["d_lb"], d_lb=wi["d_lb"], method="cone_lb", ambiguous=str(e))
                        reduced = True
                        wi = None
                w.update(dim_theta=int(cols.size), n_combos=math.prod(len(m) for m in models))
            w["exact_kind"] = "lower_bound" if reduced else "exact"
            # Recovery requires every step to be classified and kept, even when some steps switch pieces.
            if (regime["recovery"] and Hp in REC_HPS and w["method"] in ("smooth", "cone")
                    and not w["n_unresolved"] and not w["fallback"]):
                with tm("recovery"):
                    w.update(recover(inst, cfg, sched, ep, xs, Ps, scs, window_fit, t, Hp, Es, cols, w, wi,
                                     seed, family))
            windows.append(w)
    if MAPS_DIR:
        os.makedirs(MAPS_DIR, exist_ok=True)
        np.savez_compressed(os.path.join(MAPS_DIR, f"{seed}_{family}_{mode}_{cfg_name}.npz"), Jobs=maps["Jobs"],
                            capacity=np.asarray(inst.capacity, float),
                            ref=np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float),
                            **{f"basis_t{t}_h{h}": b for (t, h), b in maps["windows"].items()})
    prof = dict(tm.t)
    prof["total"] = time.perf_counter() - t_start
    base["profile"] = {k: round(v, 3) for k, v in prof.items()}
    return dict(episode=base, steps=steps, windows=windows)


def recover(inst, cfg, sched, ep, xs, Ps, scs, window_fit, t, Hp, Es, cols, w, wi, seed, family):
    R, K, b = inst.n_regions, cfg.n_blocks, cfg.block_len
    rng = np.random.default_rng(stream(seed, 4, FAMILIES.index(family), t, Hp))
    eps = rng.standard_normal((L_SCHED, R))  # on absolute schedule rows: shared by F, S, modes and horizons
    u_true = sched.plan_at(t, cfg).ravel()
    u_eps = np.array([eps[t + k * b, r] for k in range(K) for r in range(R)])
    uF0 = np.maximum(u_true + SIGMA_PRIOR * np.abs(u_true) * u_eps, 0)
    Wl = Hp + (K - 1) * b
    th_true = np.vstack([sched.targets[t + i] for i in range(Wl)]).ravel()[cols]
    th_eps = np.array([eps[t + c // R, c % R] for c in cols])
    th0 = np.maximum(th_true + SIGMA_PRIOR * np.abs(th_true) * th_eps, 0)
    steps = [(ep.states[t + j], xs[t + j], ep.actions[t + j],
              masks(Ps[t + j], set(scs[t + j].strong) | set(scs[t + j].weak))) for j in range(Hp)]
    def fit(Es_, p0):
        try:
            return window_fit(inst, cfg, steps, Es_, p0)
        except Exception as e:  # cvxpy SolverError: Clarabel gave up; recorded, not fatal
            return None, None, f"solver_error: {type(e).__name__}"

    uF, rF, stF = fit([np.eye(K * R)] * Hp, uF0)
    thS, rS, stS = fit([E.astype(float) for E in Es], th0)
    out = dict(F_status=stF, S_status=stS, res_F=rF, res_S=rS, recovery="conditional on oracle masks")
    if wi is None:
        P_id = identified_basis_rational([scs[t + j].Jobs for j in range(Hp)], Es)
        out["d_exact_q"] = int(P_id.shape[1])
        sines = np.array(w["sines"])
        P_pin = None
        if w.get("rank_M", 0) > 0:
            M = np.vstack([np.array([[float(v) for v in row] for row in scs[t + j].Jobs]) @ Es[j] for j in range(Hp)])
            U = pin_spectrum(M, Es[0].astype(float), w["rank_M"])[1]
            P_pin = U[:, : int(np.sum(sines <= 1e-8))]
    else:
        I = np.array([[float(v) for v in c] for c in wi["I_cur"]]).reshape(-1, K * R).T
        P_id = np.linalg.qr(I)[0] if I.shape[1] else np.zeros((K * R, 0))
        P_pin = None

    def errs(name, u):
        e = u - u_true
        out[f"err_{name}_id"] = float(np.linalg.norm(P_id.T @ e))
        out[f"err_{name}_full"] = float(np.linalg.norm(e))
        if P_pin is not None:
            out[f"err_{name}_pin"] = float(np.linalg.norm(P_pin.T @ e))

    errs("prior", uF0)
    if thS is not None:
        errs("S", Es[0].astype(float) @ thS)
    if uF is not None:
        errs("F", uF)
    out["scale"] = float(np.linalg.norm(u_true))
    return out


# ---------------------------------------------------------------- one-sided finite differences (validation)

def fd_forward(inst, cfg, s, x, u, direction, h):
    """Forward difference quotient of the first action along `direction` (plan-shaped), at step h * (1 + max|u|)."""
    hh = h * (1.0 + float(np.max(np.abs(u))))
    a0 = execute(inst, s, x, u, cfg).a[0]
    a1 = execute(inst, s, x, u + hh * np.asarray(direction, float).reshape(u.shape), cfg).a[0]
    return (a1 - a0) / hh


RETRY_HS = (1e-6, 1e-7, 1e-8, 1e-9)


def safe_radius(P, sc, Jy, dlam, d, held=()):
    """Largest t for which the affine extension along plan direction d stays in the piece: every row with positive
    slack stays inactive and every positive multiplier stays positive. Weak rows are excluded: on a piece's cone their
    slack or multiplier derivative is >= 0. Floats: this only decides which differences enter the gate."""
    dz = np.array([[float(v) for v in row] for row in Jy]) @ d
    t = np.inf
    for i in range(P.mc):
        if i in sc.weak:
            continue
        sl = float(sc.slack[i])
        if sl > 0:
            rate = float(P.Dd[i] @ d) - float(P.C[i] @ dz)
            if rate < 0:
                t = min(t, sl / -rate)
    for i in set(sc.strong) | set(held):
        lam = float(sc.lam.get(i, 0))
        if lam > 0 and dlam is not None and i in dlam:
            rate = float(np.dot([float(v) for v in dlam[i]], d))
            if rate < 0:
                t = min(t, lam / -rate)
    return t


def diagnose(inst, cfg, s, x, u, v, h, pred, sc, tol):
    """A failed executor difference at scale h, re-solved exactly at the perturbed plan (independent of the executor's numerical solution):
    "outside" if the exact active pattern changed (a strong row lost or an inactive row became active: the step
    left the piece neighbourhood), "executor" if the exact solve agrees with the prediction (the executor inaccurate there),
    else "fail"."""
    hh = h * (1.0 + float(np.max(np.abs(u))))
    Pp = network_pqp(inst, cfg, s, x, u + hh * np.asarray(v, float).reshape(u.shape))
    sp_ = exact_point(Pp)
    if sp_.y is None:
        return "fail"
    act_p = set(sp_.strong) | set(sp_.weak)
    base_act = set(sc.strong) | set(sc.weak)
    if not set(sc.strong) <= act_p or (act_p - base_act):
        return "outside"
    fd = np.array([float(sp_.y[o] - sc.y[o]) for o in Pp.obs]) / hh
    return "executor" if float(np.max(np.abs(fd - pred)) / (1 + np.max(np.abs(pred)))) <= tol else "fail"


def spanning_dirs(rows, span, ray, d_u):
    """The interior ray plus one perturbation along each span basis vector, kept inside the cone."""
    if ray is None:
        return []
    r = ray / np.linalg.norm(ray)
    A = np.array([[float(v) for v in row] for row in rows]).reshape(-1, d_u)
    live = A @ r > 1e-12
    out = [r]
    for b in span:
        bf = np.array([float(v) for v in b])
        bf /= np.linalg.norm(bf)
        neg = (A[live] @ bf) < 0
        eps = 0.5 * float(np.min((A[live] @ r)[neg] / -(A[live] @ bf)[neg])) if neg.any() else 0.5
        v = r + min(eps, 0.5) * bf
        out.append(v / np.linalg.norm(v))
    return out


def validate_episode(task, stride=6, hs=(1e-4, 1e-5), max_spanned=8, tol=1e-6):
    """Check one-sided forward differences at two scales,
    recorded separately, and gated only where the step is inside the computed safe radius:
      steps: for every incident piece (pieces are enumerated for inert steps too, up to |W| = WMAX_ENUM) its certified
             interior ray, and for up to max_spanned pieces a set of directions spanning the piece's cone; axis
             directions (both signs) where no enumeration was done;
      windows: for every sigma-cone of the kernel, its interior ray and directions spanning it; the first actions of
             every step must not move.
    Returns pass/fail per check; a failure is an error above tol inside the radius."""
    seed, family, mode, cfg_name, n, R, *rest = task
    inst, cfg, sched, rcfg, ep = make_episode(seed, family, cfg_name, mode, n, R, bool(rest and rest[0]),
                                              rest[1] if len(rest) > 1 else None)
    T_eff = int(ep.actions.shape[0])
    H, d_u = cfg.horizon, cfg.n_blocks * R
    xs = [forecast(inst, t, H, rcfg.events) for t in range(T_eff)]
    rng = np.random.default_rng(stream(seed, 5))
    out = dict(task=list(task), steps=[], windows=[])
    cache = {}

    def step(t):
        if t not in cache:
            u = sched.plan_at(t, cfg)
            res = execute(inst, ep.states[t], xs[t], u, cfg)
            cache[t] = analyse_step(inst, cfg, ep.states[t], xs[t], u, res, enumerate_inert=True)
        return cache[t]

    for t in range(0, T_eff, stride):
        P, sc = step(t)
        if sc.status == "unresolved":
            out["steps"].append(dict(t=t, status=sc.status))
            continue
        checks = []  # (direction, Jobs, Jy, dlam, held rows)
        if sc.pieces:
            spanned = set(rng.choice(len(sc.pieces), min(max_spanned, len(sc.pieces)), replace=False).tolist())
            for k, pc in enumerate(sc.pieces):
                _, ray = cone_span(pc.rows, d_u, interior=True)
                dirs = spanning_dirs(pc.rows, pc.span, ray, d_u) if k in spanned else ([ray / np.linalg.norm(ray)]
                                                                                    if ray is not None else [])
                checks += [(v, pc.Jobs, pc.Jy, pc.dlam, pc.T) for v in dirs]
        else:
            for k in range(d_u):
                for sgn in (1.0, -1.0):
                    e = np.zeros(d_u)
                    e[k] = sgn
                    checks.append((e, sc.Jobs, sc.Jy, sc.dlam, ()))
        u = sched.plan_at(t, cfg)
        err = {h: 0.0 for h in hs}
        outside = executor_bad = unchecked = 0
        for v, Jq, Jy, dl, held in checks:
            rad = safe_radius(P, sc, Jy, dl, v, held)
            pred = np.array([[float(x) for x in row] for row in Jq]) @ v
            accepted = 0
            for h in hs:
                # A difference that leaves the piece is retried at smaller scales: "outside"
                # proves a crossing, not that the derivative before it was right.
                for hr in (h,) + RETRY_HS:
                    if hr > h:
                        continue
                    hh = hr * (1.0 + float(np.max(np.abs(u))))
                    if hh >= rad:
                        outside += 1
                        continue
                    fd = fd_forward(inst, cfg, ep.states[t], xs[t], u, v, hr)
                    e = float(np.max(np.abs(fd - pred)) / (1 + np.max(np.abs(pred))))
                    if e > tol:
                        dg = diagnose(inst, cfg, ep.states[t], xs[t], u, v, hr, pred, sc, tol)
                        if dg == "outside":
                            outside += 1
                            continue
                        if dg == "executor":
                            executor_bad += 1
                            accepted += 1
                            break
                    err[h] = max(err[h], e)
                    accepted += 1
                    break
            unchecked += accepted == 0
        out["steps"].append(dict(t=t, status=sc.status, n_checks=len(checks), near=len(sc.near), n_outside=outside,
                                 n_executor_inaccurate=executor_bad, n_unchecked=unchecked,
                                 err={f"{h:.0e}": v for h, v in err.items()},
                                 ok=max(err.values()) < tol and unchecked == 0))
    for t in (0, 6, 12):
        for Hp in (2, 3):
            if t + Hp > T_eff:
                continue
            ss = [step(t + j) for j in range(Hp)]
            if any(sc.status == "unresolved" for _, sc in ss):
                continue
            Es, cols, cur = selections(cfg, t, Hp, R)
            try:
                wi = window_identification(step_models([sc for _, sc in ss], d_u), Es, interior=True)
            except Exception as e:  # Ambiguous: recorded, not gated
                out["windows"].append(dict(t=t, Hp=Hp, error=str(e)))
                continue
            err = {h: 0.0 for h in hs}
            outside = n = executor_bad = unchecked = 0
            for _, ray, sp, rows in wi["rays"]:
                if ray is None or not np.any(ray):
                    continue
                for v in spanning_dirs(rows, sp, ray, len(ray)):
                    n += 1
                    for j in range(Hp):
                        P, sc = ss[j]
                        u = sched.plan_at(t + j, cfg)
                        du = Es[j].astype(float) @ v
                        rad = safe_radius(P, sc, sc.Jy, sc.dlam, du) if sc.status in SMOOTH else np.inf
                        accepted = 0
                        for h in hs:
                            for hr in (h,) + RETRY_HS:
                                if hr > h:
                                    continue
                                if hr * (1.0 + float(np.max(np.abs(u)))) >= rad:
                                    outside += 1
                                    continue
                                fd = fd_forward(inst, cfg, ep.states[t + j], xs[t + j], u, du, hr)
                                e = float(np.max(np.abs(fd)))
                                if e > tol:
                                    dg = diagnose(inst, cfg, ep.states[t + j], xs[t + j], u, du, hr,
                                                  np.zeros_like(fd), sc, tol)
                                    if dg == "outside":
                                        outside += 1
                                        continue
                                    if dg == "executor":
                                        executor_bad += 1
                                        accepted += 1
                                        break
                                err[h] = max(err[h], e)
                                accepted += 1
                                break
                        unchecked += accepted == 0
            out["windows"].append(dict(t=t, Hp=Hp, n_rays=n, d_cur=wi["d_cur"], n_outside=outside,
                                       n_executor_inaccurate=executor_bad, n_unchecked=unchecked,
                                       err={f"{h:.0e}": v for h, v in err.items()},
                                       ok=max(err.values()) < tol and unchecked == 0))
    return out


# ---------------------------------------------------------------- summary

def summarise(results, title):
    L = [f"# {title}", ""]
    eps = [r for r in results]
    modes = sorted({r["episode"]["mode"] for r in eps})
    term = [r["episode"] for r in eps if r["episode"]["terminated_at"] is not None]
    L.append(f"Episodes: {len(eps)}; terminated early (valid prefix kept): "
             + (", ".join(f"{e['seed']}/{e['family']}/{e['mode']}@{e['terminated_at']}" for e in term) or "none")
             + f". T={T}, anchors {ANCHORS[0]}..{ANCHORS[-1]}, H' in {HPS}.")
    bw = [r["episode"]["band_width_rel"] for r in eps if "band_width_rel" in r["episode"]] or [float("nan")]  # step-0 records carry none
    reg = eps[0]["episode"].get("regime", REGIME0)
    wdef = "0.1 (absolute)" if reg["band_rel"] is None else f"{reg['band_rel']} x each region's reference total Phi s0"
    L.append(f"Regime: {reg}. Band width {wdef}; relative to the median region total: median {np.median(bw):.4f} "
             f"[{min(bw):.4f}, {max(bw):.4f}] over episodes.")
    L.append("")

    L.append("## Step classification")
    L.append("| mode | steps | smooth | inert (cert) | inert (action map) | inert (enum) | switching | unresolved (reasons) "
             "| basic-multiplier reductions | near-switch steps "
             "| \\|W\\| median / p90 / max (non-smooth) | \\|U\\| median / max | LICQ(S+W) fails (tested steps) |")
    L.append("|" + "---|" * 13)
    for mode in modes:
        ss = [s for r in eps if r["episode"]["mode"] == mode for s in r["steps"]]
        c = collections.Counter(s["status"] for s in ss)
        rs = collections.Counter(s["reasons"][0] for s in ss if s["status"] == "unresolved")
        ws = [s["n_weak"] for s in ss if s["status"] not in ("smooth", "unresolved")]
        us = [s["n_U"] for s in ss]
        L.append(f"| {mode} | {len(ss)} | {c['smooth']} | {c['inert_cert']} | {c['inert_act']} | {c['inert_enum']} | "
                 f"{c['switching']} | {c['unresolved']} {dict(rs) if rs else ''} | "
                 f"{sum(bool(s.get('basic_reduced')) for s in ss)} | {sum(bool(s['near']) for s in ss)} | "
                 f"{np.median(ws) if ws else 0:.0f} / {np.percentile(ws, 90) if ws else 0:.0f} / {max(ws, default=0)} | "
                 f"{np.median(us) if us else float("nan"):.0f} / {max(us, default=0)} | {sum(s.get('licq_weak') is False for s in ss)} |")
    wk = collections.Counter()
    for r in eps:
        for s in r["steps"]:
            wk.update({(r["episode"]["mode"], k): v for k, v in s.get("weak_keys", {}).items()})
    L.append("")
    L.append("Weak rows by kind: " + ", ".join(f"{m}/{k} {v}" for (m, k), v in sorted(wk.items())))
    near = collections.Counter((r["episode"]["mode"], k, kind) for r in eps for s in r["steps"] for k, kind, _ in s["near"])
    L.append("Near switches (kept, not snapped): " + (", ".join(f"{m}/{k}/{kind} {v}" for (m, k, kind), v in
                                                           sorted(near.items())) or "none"))
    L.append("")

    L.append("## P1: single-step rank vs rank(Phi B_free) (steps with one affine map)")
    L.append("| mode | node storage bound in horizon | n | equal (free = no bound row in S+W) | equal (free = no row in S) |")
    L.append("|" + "---|" * 5)
    for mode in modes:
        for sb in (False, True):
            ss = [s for r in eps if r["episode"]["mode"] == mode for s in r["steps"]
                  if s["status"] in SMOOTH and s["state_bound"] == sb]
            L.append(f"| {mode} | {'yes' if sb else 'no'} | {len(ss)} | "
                     f"{sum(s['rank_obs'] == s['rank_phib_free'] for s in ss)} | "
                     f"{sum(s['rank_obs'] == s['rank_phib_free_S'] for s in ss)} |")
    L.append("")

    p3 = [s["p3"] for r in eps for s in r["steps"] if "p3" in s]
    if p3:
        R = eps[0]["episode"]["regions"]
        full = [q for q in p3 if q["rank_J0"] == R]
        L.append("## P3 (tracking, H = 2, no state bound)")
        L.append(f"Steps {len(p3)}. Identity J_1 = J_0 W exact: free set from S {sum(q['identity_S'] for q in p3)}, "
                 f"from S+W {sum(q['identity_SW'] for q in p3)}. J_0 full column rank: {len(full)}; their predicted "
                 f"zeros matched within 1%: {sum(q.get('z_match', 0) for q in full)} of "
                 f"{sum(len(q.get('pred_z', [])) for q in full)}. Rank deficient (maximal-minor analysis deferred): "
                 f"{len(p3) - len(full)}, with {sum(len(q.get('found_z', [])) for q in p3 if q['rank_J0'] < R)} "
                 f"pencil zeros found between them.")
        L.append("")

    p4 = [c for r in eps for s in r["steps"] for c in s.get("p4", [])]
    if p4:
        cc = collections.Counter((c[2], c[3]) for c in p4)
        L.append("## P4 (bands): block-region coordinates at steps with one affine map")
        L.append("| class | responds | does not respond |")
        L.append("|---|---|---|")
        for cls in ("inactive", "boundary", "violation"):
            L.append(f"| {cls} | {cc[(cls, True)]} | {cc[(cls, False)]} |")
        L.append(f"Falsifiers of the necessary condition (inactive and responding): {cc[('inactive', True)]}. "
                 f"Hard saturation (violation, no response): {cc[('violation', False)]}.")
        L.append("")

    # matched anchors across modes
    def key(r, w):
        e = r["episode"]
        return (e["seed"], e["family"], e["config"], w["t"], w["Hp"])

    have = collections.defaultdict(set)
    for r in eps:
        for w in r["windows"]:
            have[r["episode"]["mode"]].add(key(r, w))
    matched = set.intersection(*have.values()) if have else set()
    L.append("## Identification of the current plan (windows matched across modes)")
    L.append(f"Matched windows {len(matched)}; unmatched " + ", ".join(f"{m} {len(v - matched)}" for m, v in have.items()) + ".")
    L.append("| mode | H' | exposure | windows | method smooth/cone/reduced/cone_lb | d_exact median [min, max] (lower bounds in) | d_lb (cone) "
             "| d_known | n(sine<=1e-6) | n(<=1e-8) | n(<=1e-10) |")
    L.append("|" + "---|" * 11)

    def fmt(v):
        return "-" if not v else f"{np.median(v):.2f} [{min(v):.2f}, {max(v):.2f}]"

    for mode in modes:
        for Hp in HPS:
            for ex in (False, True):
                ws = [w for r in eps if r["episode"]["mode"] == mode for w in r["windows"]
                      if w["Hp"] == Hp and w["exposed"] == ex and key(r, w) in matched]
                if not ws:
                    continue
                mc = collections.Counter(w["method"] for w in ws)
                sm = [w for w in ws if w["method"] == "smooth"]
                L.append(f"| {mode} | {Hp} | {'changes' if ex else 'constant'} | {len(ws)} | "
                         f"{mc['smooth']}/{mc['cone']}/{mc['reduced']}/{mc['cone_lb']} | {fmt([w['d_exact'] for w in ws])} "
                         f"({sum(w['exact_kind'] != 'exact' for w in ws)}) | "
                         f"{fmt([w['d_lb'] for w in ws if w['method'] == 'cone'])} | {fmt([w['d_known'] for w in sm])} | "
                         + " | ".join(fmt([w[f'n_le_{tau:.0e}'] for w in sm]) for tau in TAUS) + " |")
    L.append("")

    L.append("## P2: exact current-plan directions gained from H' = 1 to H' = 10 (matched anchors)")
    for mode in modes:
        by = {}
        for r in eps:
            if r["episode"]["mode"] != mode:
                continue
            for w in r["windows"]:
                by[key(r, w)] = w
        pairs = [(by[k], by[k[:4] + (10,)], k) for k in by if k[4] == 1 and k[:4] + (10,) in by
                 and k in matched and k[:4] + (10,) in matched]
        gain, flat, und, loss = [], [], [], []
        for a_, b_, k in pairs:
            ex1, ex10 = a_["exact_kind"] == "exact", b_["exact_kind"] == "exact"
            if b_["d_exact"] > a_["d_exact"] and ex1:
                gain.append((b_["d_exact"] - a_["d_exact"], b_))  # b_ may be a lower bound: still a proven gain
            elif ex1 and ex10:
                (flat if b_["d_exact"] == a_["d_exact"] else loss).append(b_)
            else:
                und.append(k)
        L.append(f"- {mode}: {len(pairs)} anchors; proven gain {len(gain)}, proven flat {len(flat)}, loss {len(loss)}, undecided "
                 f"(a lower bound involved) {len(und)}. Gain sizes (lower bounds where H' = 10 is reduced) "
                 f"{dict(sorted(collections.Counter(dg for dg, _ in gain).items()))}; gains with a state bound in the "
                 f"window {sum(bool(b['state_bound_steps']) for _, b in gain)}, with one entering only after step 0 "
                 f"{sum(any(j > 0 for j in b['state_bound_steps']) and 0 not in b['state_bound_steps'] for _, b in gain)}"
                 f"; undecided {[k[:4] for k in und][:6]}.")
    L.append("")

    L.append("## Recovery (oracle-assisted KKT fits, conditional on the oracle masks)")
    L.append("| mode | H' | exposure | windows | F infeasible | solver errors (F/S) | F err_id > 1% of plan norm (prior-dependent, mu = 1e-6) | max res_S | max err_S_id / plan norm | "
             "median err_F_pin / err_prior_pin | d_exact (mod p) = d_exact (Q) |")
    L.append("|" + "---|" * 11)
    for mode in modes:
        for Hp in REC_HPS:
            for ex in (False, True):
                ws = [w for r in eps if r["episode"]["mode"] == mode for w in r["windows"]
                      if w["Hp"] == Hp and w["exposed"] == ex and "F_status" in w]
                if not ws:
                    continue
                fit = [w for w in ws if "err_F_id" in w]
                sfit = [w for w in ws if "err_S_id" in w]
                ratio = [w["err_F_pin"] / w["err_prior_pin"] for w in fit if w.get("err_prior_pin", 0) > 1e-9
                         and "err_F_pin" in w]
                q = [w for w in ws if "d_exact_q" in w]
                L.append(f"| {mode} | {Hp} | {'changes' if ex else 'constant'} | {len(ws)} | {len(ws) - len(fit)} | "
                         f"{sum(str(w['F_status']).startswith('solver') for w in ws)}/"
                         f"{sum(str(w['S_status']).startswith('solver') for w in ws)} | "
                         f"{sum(w['err_F_id'] > 0.01 * w['scale'] for w in fit)}/{len(fit)} | "
                         f"{max((w['res_S'] for w in sfit), default=float('nan')):.1e} | "
                         f"{max((w['err_S_id'] / w['scale'] for w in sfit), default=float('nan')):.1e} | "
                         f"{np.median(ratio) if ratio else float('nan'):.2f} | "
                         f"{sum(w['d_exact_q'] == w['d_exact'] for w in q)}/{len(q)} |")
    L.append("")

    L.append("## Profile (seconds; summed over episodes, then the per-episode mean)")
    keys = ["executor", "classify", "windows", "cones", "recovery", "total"]
    L.append("| mode | episodes | " + " | ".join(keys) + " |")
    L.append("|" + "---|" * (len(keys) + 2))
    for mode in modes:
        pr = [r["episode"].get("profile", {}) for r in eps if r["episode"]["mode"] == mode]
        L.append(f"| {mode} | {len(pr)} | " + " | ".join(
            f"{sum(p.get(k, 0) for p in pr):.0f} ({np.mean([p.get(k, 0) for p in pr]):.1f})" for k in keys) + " |")
    return "\n".join(L)


def summarise_all(results, title):
    """One summary per executor config (plan dimensions differ)."""
    cfgs = sorted({r["episode"]["config"] for r in results})
    return "\n\n".join(summarise([r for r in results if r["episode"]["config"] == c], f"{title}: {c}") for c in cfgs)


# ---------------------------------------------------------------- main

def source_fingerprint():
    """HEAD plus hashes of the uncommitted diff and of untracked experiment files."""
    import hashlib
    import subprocess
    root = os.path.dirname(_HERE)
    git = lambda *c: subprocess.run(["git", "-C", root, *c], capture_output=True).stdout  # noqa: E731
    h = hashlib.sha256(git("diff", "HEAD"))
    for f in sorted(git("ls-files", "--others", "--exclude-standard").decode().split()):
        h.update(f.encode() + open(os.path.join(root, f), "rb").read())
    return dict(head=git("rev-parse", "HEAD").decode().strip(), dirty_sha256=h.hexdigest()[:16])


def regime_args(a):
    return regime_of(dict(rho=a.rho, band_rel=a.band_rel, spread=a.spread, edge_prob=a.edge_prob,
                          recovery=not a.no_recovery, kappa=a.kappa, partition=a.partition,
                          outlet_reserve=a.outlet_reserve))


def parse_seed_list(text):
    """'100-115' (inclusive), '100,103,110' or a mix: an explicit, duplicate-free seed list."""
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    if len(set(out)) != len(out) or not out or min(out) < 0:
        raise ValueError(f"bad seed list {text!r}")
    return out


def seeds_of(a):
    return parse_seed_list(a.seed_list) if a.seed_list else list(range(a.seeds))


def tasks_for(a):
    reg = regime_args(a)
    return [(s, f, m, c, a.nodes, a.regions, a.nested_targets, reg) for s in seeds_of(a) for f in FAMILIES
            for m in a.modes for c in a.configs]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="use the pilot configuration")
    ap.add_argument("--validate", action="store_true", help="one-sided finite differences on the pilot episodes")
    ap.add_argument("--nodes", type=int, default=PILOT["nodes"])
    ap.add_argument("--regions", type=int, default=PILOT["regions"])
    ap.add_argument("--configs", nargs="+", default=list(PILOT["configs"]))
    ap.add_argument("--modes", nargs="+", default=list(PILOT["modes"]))
    ap.add_argument("--seeds", type=int, default=PILOT["seeds"], help="seeds 0..N-1")
    ap.add_argument("--seed-list", default=None, help="explicit seeds, e.g. 100-115 or 100,103 (overrides --seeds)")
    ap.add_argument("--partition", default="random", choices=PARTITIONS, help="region assignment")
    ap.add_argument("--outlet-reserve", type=float, default=None, help="outlet reserve depth M (tracking, kappa 0, --no-recovery)")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--only", default=None, help="seed,family,mode,config")
    ap.add_argument("--nested-targets", action="store_true", help="targets summed from the one-node-per-region draw")
    ap.add_argument("--rho", type=float, default=REGIME0["rho"], help="executor action cost (regime sweep)")
    ap.add_argument("--band-rel", type=float, default=None,
                    help="band width as a fraction of each region's reference total Phi s0 (default: absolute 0.1)")
    ap.add_argument("--spread", type=float, default=1.0, help="fill-fraction spread alpha in [0, 1]; 1 = generator")
    ap.add_argument("--edge-prob", type=float, default=None, help="generator extra-edge probability (default 0.15)")
    ap.add_argument("--no-recovery", action="store_true", help="skip the oracle-mask recovery fits")
    ap.add_argument("--kappa", type=float, default=0.0, help="executor node-buffer weight (0 disables the penalty)")
    ap.add_argument("--force", action="store_true", help="overwrite a finished cell directory (refused by default)")
    a = ap.parse_args()
    if a.only:
        s, f, m, c = a.only.split(",")
        r = run_episode((int(s), f, m, c, a.nodes, a.regions, a.nested_targets, regime_args(a)))
        print(json.dumps(r["episode"]), collections.Counter(x["status"] for x in r["steps"]), len(r["windows"]), "windows")
        sys.exit(0)
    os.makedirs(a.out, exist_ok=True)
    _prev = os.path.join(a.out, "validate.jsonl" if a.validate else "episodes.jsonl")
    if not a.force and os.path.exists(_prev) and os.path.getsize(_prev) > 0:
        sys.exit(f"{_prev} exists and is not empty: refusing to overwrite a finished cell (use --force)")
    if not a.validate:
        os.environ["RHPLAN_MAPS_DIR"] = MAPS_DIR = os.path.join(a.out, "maps")
    tasks = tasks_for(a)
    t0 = time.time()
    fn = validate_episode if a.validate else run_episode
    results = []
    inc = open(os.path.join(a.out, "validate.jsonl" if a.validate else "episodes.jsonl"), "w")
    # Networks with no admissible partition leave the pairs: their records go to excluded.jsonl, never to episodes.jsonl,
    # so every reader of episodes.jsonl sees analysed episodes only.
    exc = open(os.path.join(a.out, "excluded.jsonl"), "w")
    with Pool(min(a.procs, len(tasks))) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, tasks)):
            results.append(r)
            sink = exc if r.get("episode", {}).get("excluded") else inc
            sink.write(json.dumps(r) + "\n")  # saved as each episode lands
            sink.flush()
            print(f"[{i + 1}/{len(tasks)}] {r.get('episode', r.get('task'))} {time.time() - t0:.0f}s", flush=True)
    if a.validate:
        json.dump(results, open(os.path.join(a.out, "validate.json"), "w"))
        st = [s for r in results for s in r["steps"] if "ok" in s]
        wn = [w for r in results for w in r["windows"] if "ok" in w]
        bad = [(r["task"], s) for r in results for s in r["steps"] + r["windows"] if s.get("ok") is False]
        for h in ("1e-04", "1e-05"):
            print(f"h={h}: steps worst rel err {max(s['err'][h] for s in st):.2e}; window rays worst |FD| "
                  f"{max((w['err'][h] for w in wn), default=0):.2e}")
        print(f"steps {len(st)} ({sum(s['n_checks'] for s in st)} directions, {sum(s['n_outside'] for s in st)} "
              f"differences outside the piece neighbourhood, not gated; executor inaccurate where the exact "
              f"solve agrees: {sum(s.get('n_executor_inaccurate', 0) for s in st + wn)}; directions never inside the piece at "
              f"any scale down to 1e-9: {sum(s.get('n_unchecked', 0) for s in st + wn)}); windows {len(wn)} ({sum(w['n_rays'] for w in wn)} kernel-cone directions); "
              f"window errors (Ambiguous) {sum('error' in w for r in results for w in r['windows'])}; FAILURES {len(bad)}")
        for b in bad[:10]:
            print("  FAIL", b)
        sys.exit(1 if bad else 0)
    results.sort(key=lambda r: tuple(str(r["episode"][k]) for k in ("seed", "family", "mode", "config")))
    excluded = [r["episode"] for r in results if r["episode"].get("excluded")]
    results = [r for r in results if not r["episode"].get("excluded")]
    meta = dict(nodes=a.nodes, regions=a.regions, configs=a.configs, modes=a.modes, seeds=len(seeds_of(a)), seed_list=seeds_of(a), T=T, hps=HPS,
                rec_hps=REC_HPS, anchors=ANCHORS, combo_cap=COMBO_CAP, regime=regime_args(a), source=source_fingerprint(),
                excluded=[dict(seed=e["seed"], family=e["family"], mode=e["mode"], config=e["config"],
                               reason=e["exclusion_reason"]) for e in excluded])
    json.dump(dict(meta=meta, results=results), open(os.path.join(a.out, "pilot.json"), "w"))
    n_excl = len(excluded)
    summary = summarise_all(results, f"Episode {'pilot' if a.pilot else 'run'}: {a.nodes} nodes / {a.regions} regions, "
                                 f"{', '.join(a.configs)}, {', '.join(a.modes)}, {len(seeds_of(a))} seeds, "
                                 f"rho {meta['regime']['rho']}, kappa {meta['regime']['kappa']}, partition {meta['regime']['partition']}")
    if n_excl:
        ex = sorted({e["seed"] for e in excluded})
        summary += (f"\n\nExcluded (no admissible {meta['regime']['partition']} partition): {n_excl} episodes, "
                    f"seeds {ex}; recorded in excluded.jsonl with the reason.")
    open(os.path.join(a.out, "summary.md"), "w").write(summary + "\n")
    print(summary)
