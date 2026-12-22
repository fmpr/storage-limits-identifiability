"""Compare alternative starts and stopping rules on selected estimator tail cases and controls.

Question: in the grid's tail cases (truth-free arm, z2/d_ex > 10, s > 0) the estimate is demonstrably suboptimal for
its own objective. Do deployable changes to starts or stopping lower the objective, does recovery improve with it, and
does anything get worse in typical windows?

Re-scoring without new fits (all 287 windows at three noise levels from results/estimator/grid):
  cross-objective re-scoring L_q(theta) = L_p(theta) + mu (||theta - q||^2 - ||theta - p||^2), priors from
  est_grade.arm_priors; and the best of the 16 saved candidates per row (8 truth-free + 8 truth-centred final points)
  under the truth-free objective, an incumbent upper bound on its minimum, graded.
Cases (36 case-noise rows, frozen in plan.json with SELECTION_SEED):
  T  the 18 tail rows (deterministic);
  C1 12 non-tail controls at s > 0: 8 below chi2_{d_ex,0.99} (one per cell x s), 4 intermediate (above it, z2/d_ex <= 10;
     one per cell); identification status alternates, anchors and families rotate, relaxed in that order (family,
     anchor, identification) when a stratum is empty; windows that appear in T are excluded;
  C2 6 s = 0 recovery failures (err_id_rel > 1e-5): 4 with the matched comparator recovered (2 witness gap flagged, 2
     not), 2 with matched-comparator recovery failure (1 flagged, 1 not); cells spread where possible.
  Pilot: 2 T and 2 C1 (one per region count each), 1 C2, drawn from the cases with the same seed, plus the kappa-0 D1
  start and the first D2 start (timing of the stopping strategies); its records count in the full run.
Strategies (truth-free objective, persistence prior, mu = 1e-6, est_fit.fit unchanged):
  A  16 random starts from the current law, persistence + 0.3 |p| N(0, 1), clipped, stream (seed, 8, family, t, H');
     checkpoints +8 and +16.
  B  8 coherent starts p (1 + 0.3 Z_r), one Z per region over all rows, clipped; stream (seed, 9, family, t, H').
  C  window continuation, one path over H' = 1..10 (selections per H'); coordinates map by absolute schedule row and
     region; a row new at stage H' starts at the value of the latest fitted row of its region (persistence of the last
     fitted row), so entries not yet identified carry their earlier values; every stage uses the anchor's persistence
     prior; the last stage is the exact final objective (asserted).
  D1 the tail starts that hit the iteration cap, rerun from the same start with cap D1_CAP.
  D2 the tail starts with a declined pre-stop escape above D2_REL relative, rerun from the same start with acceptance
     threshold D2_REL; an escape accepted below est_fit.ESC_STOP_REL relative is re-evaluated by the exact loss (below)
     at both points and kept only if both evaluations show the decrease.
  G  12 restarts from the original best point: theta_hat + delta ref_r Z, delta in {1%, 5%, 20%} of the regional
     reference ref = Phi s0, entrywise or coherent (one Z per region), two each, clipped; streams (seed, 10, family, t,
     H', 0) entrywise and (..., 1) coherent.
  H  continuation in mu, one path from persistence: mu = 1e-2, 1e-3, 1e-4, 1e-5, then exactly 1e-6.
  E  one start at the truth, T rows only (oracle diagnostic).
Each task re-evaluates the best saved point (L_o) and builds its own window from scratch. Setup, fit time, executor
calls and classification calls are recorded per start or stage.
Exact loss (the "tighter inner solve"): the first actions of the exact rational KKT point (exact.classify, sc.y) in
place of the float executor's, kept where the piece structure stays unresolved; None only if the exact polish fails.
Computed (and timed) for every candidate whose L is below L_o by less than MARGINAL_REL relative, at the original point
of any row with such a candidate, and inside D2.

Usage (with OPENBLAS_NUM_THREADS=1):
    python experiments/start_div.py --stage0 --procs N --out results/start-div
    python experiments/start_div.py --plan --out results/start-div-full
    python experiments/start_div.py --pilot --procs N --out results/start-div-full
    python experiments/start_div.py --procs N [--limit K] --out results/start-div-full
Re-scoring writes stage0.jsonl and supports resuming. Planning freezes plan.json and refuses a changed plan.
The pilot runs the selected pilot rows, one D1 and one D2 task. The full run executes every task and supports resuming.
See start_div_report.py for the report. It reads stage0.jsonl from its output directory when present.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import socket
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import chi2

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

import est_fit  # noqa: E402
import est_grade as G  # noqa: E402
from est_fit import Window, fit  # noqa: E402
from core import L_SCHED, SIGMA_PRIOR, selections, stream  # noqa: E402
from rev_fork import append, lock, read_records, repair_tail, require_threads  # noqa: E402
from rhplan.plans import FAMILIES  # noqa: E402
from paths import results  # noqa: E402

SELECTION_SEED = 20261113
GRID = results("estimator/grid")
OUT = results("start-div")
TAIL_ZD = 10.0
REC_TOL = G.REC_TOL  # 1e-5: s = 0 recovery
N_A, N_B = 16, 8
A_STREAM, B_STREAM, G_STREAM = 8, 9, 10
G_SIZES = (0.01, 0.05, 0.2)
G_KINDS = ("entry", "coherent")
G_REPS = 2
MU_PATH = (1e-2, 1e-3, 1e-4, 1e-5, G.MU)
D1_CAP = 600
D2_REL = 1e-8
MARGINAL_REL = 1e-4  # improvements below this relative margin are numerically ambiguous (the float executor's L was off
# the exact loss by up to 1.6e-5 relative at the 36 original points): they need the exact loss at both points
CHUNK = 4
STRATEGY_PARTS = {"A": N_A // CHUNK, "B": N_B // CHUNK, "G": len(G_SIZES), "C": 1, "H": 1}
KEYFIELDS = ("cell", "seed", "family", "t", "s", "strategy", "part")


def fingerprint():
    """Source fingerprint: est_grade's (estimator, executor, schedules) plus this file, rev_fork.py
    (record helpers) and every rhplan/*.py (est_grade's list omits identify, influence, recover and __init__)."""
    h = hashlib.sha256(G.FINGERPRINT.encode())
    root = os.path.dirname(_HERE)
    for f in [os.path.abspath(__file__), os.path.join(_HERE, "rev_fork.py")] + sorted(glob.glob(os.path.join(root, "rhplan", "*.py"))):
        h.update(os.path.basename(f).encode())
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


FINGERPRINT = fingerprint()


class Guarded:
    """A worker exception becomes a keyed failure record (retried on rerun) instead of killing the pool."""

    def __init__(self, fn, keyfields):
        self.fn, self.keyfields = fn, keyfields

    def __call__(self, task):
        t0 = time.perf_counter()
        try:
            return self.fn(task)
        except Exception:  # noqa: BLE001
            import traceback
            return dict(zip(self.keyfields, task), failed=traceback.format_exc(limit=8), fingerprint=FINGERPRINT,
                        seconds=round(time.perf_counter() - t0, 3), host=socket.gethostname())


# ------------------------------------------------------------------ grid records

def grid_rows():
    """Read estimator grid rows with the expected source fingerprint, keyed by (cell, seed, family, t, s), skipping incomplete windows."""
    out = {}
    for f in sorted(glob.glob(os.path.join(GRID, "*", "fits.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if "skipped" in r:
                continue
            if r["fingerprint"] != G.FINGERPRINT:
                sys.exit(f"{f}: a row of another build ({r['fingerprint']})")
            k = (r["cell"], r["seed"], r["family"], r["t"], r["s"])
            if k in out:
                sys.exit(f"{f}: duplicate row {k}")
            out[k] = r
    return out


def zd(r):
    return r["arms"]["truth_free"]["est"]["z2"] / r["d_ex"]


def q99(d):
    return float(chi2.ppf(0.99, d))


def slim(r):
    """What a task needs from the grid row (carried in plan.json, hashed into the plan id)."""
    A = r["arms"]["truth_free"]
    return dict(d_ex=r["d_ex"], d_u=r["d_u"], L_rec=A["L_hat"], best=A["best"], est=A["est"], label=A["label"],
                gap_flag=A["gap_flag"], matched=A["matched"], theta_hat=A["starts"][A["best"]]["theta"],
                starts=[dict(L=s["L"], label=s["label"], n_iter=s["n_iter"], seconds=s["seconds"], forgone=s["forgone"])
                        for s in A["starts"]])


# ------------------------------------------------------------------ re-scoring saved fits

def stage0_task(task):
    cell, seed, family, t, recs = task
    T0 = time.perf_counter()
    inst, cfg, sched, ep, xs, noise = G.episode(seed, family, cell)
    w = G.setup_window(inst, cfg, sched, ep, xs, t)
    assert w["complete"]
    R = int(inst.n_regions)
    ref_med = float(np.median(np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)))
    cap_med = float(np.median(inst.capacity))
    pri = G.arm_priors(seed, family, t, G.HP, w["cols"], R, w["theta_true"], w["persistence"])
    p, q = pri["truth_free"][0], pri["truth_centred"][0]
    out = dict(cell=cell, seed=seed, family=family, t=t, d_ex=w["d_ex"], d_u=w["d_u"], fingerprint=FINGERPRINT,
               by_s={})
    for s, r in sorted(recs.items()):
        sigma = s * cap_med
        tf, tc = r["arms"]["truth_free"], r["arms"]["truth_centred"]
        th_tf = np.asarray(tf["starts"][tf["best"]]["theta"], float)
        shift = lambda th, a, b: G.MU * float(np.sum((th - a) ** 2) - np.sum((th - b) ** 2))  # noqa: E731
        L_tc_of_tf = tf["L_hat"] + shift(th_tf, q, p)  # truth-free estimate under the truth-centred objective
        pool = [("truth_free", i, st["L"], np.asarray(st["theta"], float)) for i, st in enumerate(tf["starts"])]
        pool += [("truth_centred", i, st["L"] + shift(np.asarray(st["theta"], float), p, q),
                  np.asarray(st["theta"], float)) for i, st in enumerate(tc["starts"])]
        arm, i, L_inc, th_inc = min(pool, key=lambda c: c[2])
        g_inc = G.grade(w, th_inc, sigma, ref_med)
        out["by_s"][f"{s:g}"] = dict(
            L_tf_hat=tf["L_hat"], L_tc_hat=tc["L_hat"], L_tc_of_tf=L_tc_of_tf,
            tf_beats_tc_strict=bool(L_tc_of_tf < tc["L_hat"]),
            tf_beats_tc_tol=bool(L_tc_of_tf < tc["L_hat"] - G.GAP_TOL * (1.0 + tc["L_hat"])),
            pool_arm=arm, pool_start=i, pool_L=L_inc, pool_below_tf=bool(L_inc < tf["L_hat"] - G.GAP_TOL * (1.0 + tf["L_hat"])),
            pool_err_id_rel=g_inc["err_id_rel"], pool_z2=g_inc.get("z2"),
            tf_err_id_rel=tf["est"]["err_id_rel"], tf_z2=tf["est"].get("z2"),
            check_tf_L=float(min(st["L"] for st in tf["starts"]) - tf["L_hat"]))
    out["seconds"] = round(time.perf_counter() - T0, 2)
    return out


def run_stage0(out_dir, procs):
    rows = grid_rows()
    wins = {}
    for k, r in rows.items():
        wins.setdefault(k[:4], {})[k[4]] = r
    path = os.path.join(out_dir, "stage0.jsonl")
    lk = lock(path)  # noqa: F841
    repair_tail(path)
    keyf = lambda r: (r["cell"], r["seed"], r["family"], r["t"])  # noqa: E731
    done, failed = read_records(path, keyf, FINGERPRINT)
    tasks = [k + (wins[k],) for k in sorted(wins) if k not in done]
    print(f"stage 0: {len(tasks)} windows to do ({len(done)} done, {len(failed)} failed before and retried) -> {path}",
          flush=True)
    t0 = time.time()
    with Pool(procs) as pool, open(path, "a") as f:
        for i, rec in enumerate(pool.imap_unordered(Guarded(stage0_task, ("cell", "seed", "family", "t")), tasks)):
            append(f, rec)
            tag = "FAILED" if "failed" in rec else f"{rec['seconds']} s"
            print(f"[{i + 1}/{len(tasks)}] {keyf(rec)} {tag} ({(time.time() - t0) / 60:.1f} min)", flush=True)


# ------------------------------------------------------------------ case selection

def select_cases(rows):
    rng = np.random.default_rng(SELECTION_SEED)
    cells = list(G.CELLS)
    T = sorted(k for k, r in rows.items() if k[4] > 0 and zd(r) > TAIL_ZD)
    t_wins = {k[:4] for k in T}
    full = lambda k: rows[k]["d_ex"] == rows[k]["d_u"]  # noqa: E731
    lo = [k for k, r in rows.items() if k[4] > 0 and k[:4] not in t_wins and r["arms"]["truth_free"]["est"]["z2"] <= q99(r["d_ex"])]
    mid = [k for k, r in rows.items() if k[4] > 0 and k[:4] not in t_wins
           and r["arms"]["truth_free"]["est"]["z2"] > q99(r["d_ex"]) and zd(r) <= TAIL_ZD]

    def pick(pool, cell, s, ident, anchor, fam, used):
        """Random within the stratum; relax family, then anchor, then identification status."""
        base = [k for k in pool if k[0] == cell and k[4] == s and k[:4] not in used]
        for cond in (lambda k: full(k) == ident and k[3] == anchor and k[2] == fam,
                     lambda k: full(k) == ident and k[3] == anchor,
                     lambda k: full(k) == ident,
                     lambda k: True):
            c = sorted(k for k in base if cond(k))
            if c:
                return c[int(rng.integers(len(c)))]
        raise RuntimeError(f"no control for {cell} s {s}")

    C1, used = [], set(t_wins)
    i = 0
    for ci, cell in enumerate(cells):
        for si, s in enumerate((0.01, 0.1)):
            k = pick(lo, cell, s, (ci + si) % 2 == 0, G.ANCHORS[0::2][i % 3], FAMILIES[i % 3], used)
            C1.append(("C1_below", k))
            used.add(k[:4])
            i += 1
    for ci, cell in enumerate(cells):
        k = pick(mid, cell, (0.01, 0.1)[ci % 2], ci % 2 == 0, G.ANCHORS[0::2][i % 3], FAMILIES[i % 3], used)
        C1.append(("C1_intermediate", k))
        used.add(k[:4])
        i += 1

    def m_fail(r):
        m = r["arms"]["truth_free"]["matched"]
        return m is None or m["err_id_rel"] > REC_TOL

    c2pool = [k for k, r in rows.items() if k[4] == 0.0 and r["arms"]["truth_free"]["est"]["err_id_rel"] > REC_TOL]
    C2, used2 = [], set()
    for mf, gap, n in ((False, True, 2), (False, False, 2), (True, True, 1), (True, False, 1)):
        for _ in range(n):
            st = sorted(k for k in c2pool if m_fail(rows[k]) == mf and rows[k]["arms"]["truth_free"]["gap_flag"] == gap
                        and k[:4] not in used2)
            fresh = [k for k in st if k[0] not in {c[0] for c in used2}] or st  # spread cells where possible
            k = fresh[int(rng.integers(len(fresh)))]
            C2.append(("C2_matched_fail" if mf else "C2_matched_ok", k))
            used2.add(k[:4])
    cases = [("T", k) for k in T] + C1 + C2
    pilot = []
    for grp, pred in (("T", lambda k: k[0].endswith("12-4")), ("T", lambda k: k[0].endswith("12-6")),
                      ("C1", lambda k: k[0].endswith("12-4")), ("C1", lambda k: k[0].endswith("12-6")), ("C2", lambda k: True)):
        c = sorted(k for g, k in cases if g.startswith(grp) and pred(k) and k not in pilot)
        pilot.append(c[int(rng.integers(len(c)))])
    return cases, pilot


def tail_starts(rows, T):
    """D1: tail starts that hit the iteration cap; D2: tail starts with a declined pre-stop escape above D2_REL."""
    d1, d2 = [], []
    for k in T:
        for i, st in enumerate(rows[k]["arms"]["truth_free"]["starts"]):
            if st["label"] == "iter_cap":
                d1.append((k, i))
            if st.get("forgone") is not None and st["forgone"] > D2_REL:
                d2.append((k, i))
    return d1, d2


def plan(rows=None):
    rows = rows if rows is not None else grid_rows()
    cases, pilot = select_cases(rows)
    T = [k for g, k in cases if g == "T"]
    d1, d2 = tail_starts(rows, T)
    tasks = []
    for g, k in cases:
        for strat, n in STRATEGY_PARTS.items():
            tasks += [k + (strat, part) for part in range(n)]
        if g == "T":
            tasks.append(k + ("E", 0))
    tasks += [k + ("D1", i) for k, i in d1] + [k + ("D2", i) for k, i in d2]
    pil = {tuple(k) for k in pilot}
    d1_0 = next(k + ("D1", i) for k, i in d1 if k[0].startswith("k0.0/"))  # the kappa-0 capped start
    pilot_tasks = [tk for tk in tasks if tk[:5] in pil] + [d1_0, d2[0][0] + ("D2", d2[0][1])]
    info = dict(fingerprint=FINGERPRINT, grid_build=G.FINGERPRINT, selection_seed=SELECTION_SEED,
                cases=[[g] + list(k) for g, k in cases], pilot=[list(k) for k in pilot],
                d1=[list(k) + [i] for k, i in d1], d2=[list(k) + [i] for k, i in d2],
                pilot_tasks=[list(tk) for tk in pilot_tasks],
                tasks=[list(tk) for tk in tasks], n_tasks=len(tasks),
                rows={json.dumps(list(k)): slim(rows[k]) for _, k in cases})
    info["plan_id"] = plan_hash(info)
    return info


def plan_hash(info):
    return hashlib.sha256(json.dumps({k: v for k, v in info.items() if k != "plan_id"}, sort_keys=True).encode()).hexdigest()[:16]


def load_plan(out_dir, recompute=True):
    """The frozen plan, authenticated: its content hash equals its id and, with recompute, a fresh plan() from the grid
    records equals it (an edited or corrupted plan.json, changed grid records or changed selection code is refused)."""
    p_path = os.path.join(out_dir, "plan.json")
    if not os.path.exists(p_path):
        sys.exit("no frozen plan: run --plan first")
    frozen = json.load(open(p_path))
    if plan_hash(frozen) != frozen["plan_id"]:
        sys.exit(f"{p_path}: content does not match its plan id {frozen['plan_id']}")
    if frozen["fingerprint"] != FINGERPRINT:
        sys.exit(f"plan.json is of build {frozen['fingerprint']}, this is {FINGERPRINT}")
    if recompute and plan()["plan_id"] != frozen["plan_id"]:
        sys.exit(f"{p_path}: a fresh plan from the grid records differs from the frozen one")
    return frozen


# ------------------------------------------------------------------ strategies

def draws_entry(seed, family, t, sk, n, cols, R, sub=()):
    E = np.random.default_rng(stream(seed, sk, FAMILIES.index(family), t, G.HP, *sub)).standard_normal((n, L_SCHED, R))
    return [np.array([E[i, t + c // R, c % R] for c in cols]) for i in range(n)]


def draws_region(seed, family, t, sk, n, cols, R, sub=()):
    Z = np.random.default_rng(stream(seed, sk, FAMILIES.index(family), t, G.HP, *sub)).standard_normal((n, R))
    return [np.array([Z[i, c % R] for c in cols]) for i in range(n)]


def a_starts(seed, family, t, cols, R, p):
    return [np.maximum(p + SIGMA_PRIOR * np.abs(p) * e, 0.0) for e in draws_entry(seed, family, t, A_STREAM, N_A, cols, R)]


def b_starts(seed, family, t, cols, R, p):
    return [np.maximum(p * (1.0 + SIGMA_PRIOR * z), 0.0) for z in draws_region(seed, family, t, B_STREAM, N_B, cols, R)]


def g_starts(seed, family, t, cols, R, ref, theta_hat):
    """12 restarts: for each size, entrywise then coherent, two each (index = size * 4 + kind * 2 + rep)."""
    n = len(G_SIZES) * G_REPS
    ent = draws_entry(seed, family, t, G_STREAM, n, cols, R, sub=(0,))
    coh = draws_region(seed, family, t, G_STREAM, n, cols, R, sub=(1,))
    refc = np.array([ref[c % R] for c in cols])
    out = []
    for si, d in enumerate(G_SIZES):
        for kind, Z in (("entry", ent), ("coherent", coh)):
            for rep in range(G_REPS):
                out.append((d, kind, rep, np.maximum(theta_hat + d * refc * Z[si * G_REPS + rep], 0.0)))
    return out


EXACT_CALLS = {"executor": 0, "classify": 0, "exact_point": 0}  # calls made by exact-loss checks (per process)


def exact_a0(step, u, res):
    """The exact first action at u: the exact KKT point of the step's PQP (exact.classify from the executor's
    initial sets; if that polish fails, exact.exact_point, a fresh float start independent of the executor), read
    from sc.y even where the piece structure stays unresolved; None only if both polishes fail."""
    from exact import classify, exact_point, initial_sets, network_pqp
    um = np.asarray(u, float).reshape(step.K, step.R)
    P = network_pqp(step.inst, step.cfg, step.s, step.x, um)
    strong0, U = initial_sets(P, step.inst, step.cfg, um, res)
    sc = classify(P, strong0, U)
    EXACT_CALLS["classify"] += 1
    if sc.y is None:
        sc = exact_point(P)
        EXACT_CALLS["exact_point"] += 1
    if sc.y is None:
        return None
    return np.array([float(sc.y[v]) for v in P.obs])


def exact_L(win, theta):
    """The loss with exact first actions (exact_a0) in place of the float executor's; None if any step's polish fails.
    Uses its own window, so the strategy's call counters are untouched."""
    th = np.maximum(np.asarray(theta, float), 0.0)
    ev = win.evaluate(th)
    EXACT_CALLS["executor"] += len(win.steps)
    L = win.mu * float(np.sum((th - win.prior) ** 2))
    for j, st in enumerate(win.steps):
        a0 = exact_a0(st, win.u(j, th), ev.handles[j])
        if a0 is None:
            return None
        L += float(np.sum((a0 - win.a_obs[j]) ** 2))
    return L


D2_STATS = {}


def pre_stop_d2(win, ev, stats, allflip=True):
    """est_fit.pre_stop with acceptance above D2_REL; between D2_REL and ESC_STOP_REL the decrease must also show in the
    exact loss at both points."""
    e2, k = est_fit.escape(win, ev, stats, allflip=allflip)
    if e2 is not None and ev.L > 0:
        rel = (ev.L - e2.L) / ev.L
        if rel > est_fit.ESC_STOP_REL:
            return e2, k
        if rel > D2_REL:
            chk = Window(win.steps, win.Es, win.a_obs, win.prior, win.mu)
            c0 = dict(EXACT_CALLS)
            x0, x1 = exact_L(chk, ev.theta), exact_L(chk, e2.theta)
            calls = {k: EXACT_CALLS[k] - c0[k] for k in EXACT_CALLS}
            ok = x0 is not None and x1 is not None and x0 - x1 > D2_REL * x0
            D2_STATS.setdefault("checks", []).append(dict(rel=rel, exact_before=x0, exact_after=x1, accepted=bool(ok),
                                                          calls=calls))
            if ok:
                return e2, k
        stats["forgone"] = rel
    return None, "local_min_tol" if k == "local_min_tol" else "small_decrease"


def recheck(rec, L, theta, L_o, chk):
    """Exact loss of a numerically ambiguous candidate (below L_o by less than MARGINAL_REL relative), timed."""
    if L < L_o and (L_o - L) < MARGINAL_REL * L_o:
        t0, c0 = time.perf_counter(), dict(EXACT_CALLS)
        rec["L_exact"] = exact_L(chk, theta)
        rec["recheck_s"] = round(time.perf_counter() - t0, 3)
        rec["recheck_calls"] = {k: EXACT_CALLS[k] - c0[k] for k in EXACT_CALLS}


def fit_record(win, th0, w, sigma, ref_med, L_o, chk, **kw):
    n0, c0 = win.n_exec, win.n_classify
    f = fit(win, th0, **kw)
    g = G.grade(w, f.theta, sigma, ref_med)
    rec = dict(L=f.L, label=f.label, n_iter=f.n_iter, n_escape=f.n_escape, seconds=round(f.seconds, 3),
               n_exec=win.n_exec - n0, n_classify=win.n_classify - c0, forgone=f.forgone, err_id_rel=g["err_id_rel"],
               z2=g.get("z2"), theta=[float(v) for v in f.theta])
    recheck(rec, f.L, f.theta, L_o, chk)
    return f, rec


def carry(prev, cols, R, prior):
    """Stage start from the previous stage's fit {(row, region): value}, rows relative to the anchor: an entry fitted
    before keeps its value; a new row takes the value of the latest fitted row of its region; the prior otherwise."""
    last = {}
    for (row, r) in prev:
        last[r] = max(last.get(r, -1), row)
    return np.array([prev.get((c // R, c % R), prev.get((last.get(c % R, -1), c % R), prior[i])) for i, c in enumerate(cols)])


def continuation(inst, cfg, w, a_obs, t, sigma, ref_med, L_o, chk):
    R, K, b = int(inst.n_regions), cfg.n_blocks, cfg.block_len
    phi_s = np.asarray(inst.Phi, float) @ w["steps"][0].s
    prev, stages, th = None, [], None
    for hp in range(1, G.HP + 1):
        Es, cols, _ = selections(cfg, t, hp, R)
        prior = np.tile(phi_s, hp + (K - 1) * b)[cols]
        start = prior.copy() if prev is None else carry(prev, cols, R, prior)
        win_h = Window(w["steps"][:hp], [E.astype(float) for E in Es], a_obs[:hp], prior, G.MU)
        f = fit(win_h, start)
        stages.append(dict(Hp=hp, L=f.L, label=f.label, n_iter=f.n_iter, seconds=round(f.seconds, 3),
                           n_exec=win_h.n_exec, n_classify=win_h.n_classify, dim=len(cols)))
        prev = {(c // R, c % R): float(v) for c, v in zip(cols, f.theta)}
        th = f.theta
    assert list(cols) == list(w["cols"]) and np.array_equal(prior, w["persistence"]), "last stage is not the final objective"
    g = G.grade(w, th, sigma, ref_med)
    rec = dict(L=stages[-1]["L"], label=stages[-1]["label"], seconds=round(sum(x["seconds"] for x in stages), 3),
               n_exec=sum(x["n_exec"] for x in stages), n_classify=sum(x["n_classify"] for x in stages),
               err_id_rel=g["err_id_rel"], z2=g.get("z2"), theta=[float(v) for v in th], stages=stages)
    recheck(rec, rec["L"], th, L_o, chk)
    return rec


def mu_path(w, a_obs, p, sigma, ref_med, L_o, chk):
    th, stages = p.copy(), []
    for mu in MU_PATH:
        win_m = Window(w["steps"], w["Es"], a_obs, p, mu)
        f = fit(win_m, th)
        stages.append(dict(mu=mu, L=f.L, label=f.label, n_iter=f.n_iter, seconds=round(f.seconds, 3),
                           n_exec=win_m.n_exec, n_classify=win_m.n_classify))
        th = f.theta
    assert MU_PATH[-1] == G.MU
    g = G.grade(w, th, sigma, ref_med)
    rec = dict(L=stages[-1]["L"], label=stages[-1]["label"], seconds=round(sum(x["seconds"] for x in stages), 3),
               n_exec=sum(x["n_exec"] for x in stages), n_classify=sum(x["n_classify"] for x in stages),
               err_id_rel=g["err_id_rel"], z2=g.get("z2"), theta=[float(v) for v in th], stages=stages)
    recheck(rec, rec["L"], th, L_o, chk)
    return rec


def run_task(task):
    cell, seed, family, t, s, strat, part, row, plan_id = task
    T0 = time.perf_counter()
    inst, cfg, sched, ep, xs, noise = G.episode(seed, family, cell)
    w = G.setup_window(inst, cfg, sched, ep, xs, t)  # builds this task's own NetSteps (cold)
    assert w["complete"] and w["d_ex"] == row["d_ex"]
    setup_s = time.perf_counter() - T0
    R = int(inst.n_regions)
    cap_med = float(np.median(inst.capacity))
    ref = np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)
    ref_med = float(np.median(ref))
    sigma = s * cap_med
    a_obs = [ep.actions[t + j] + sigma * noise[t + j] for j in range(G.HP)]
    p, starts = G.arm_priors(seed, family, t, G.HP, w["cols"], R, w["theta_true"], w["persistence"])["truth_free"]
    th_hat = np.asarray(row["theta_hat"], float)
    win = Window(w["steps"], w["Es"], a_obs, p, G.MU)
    chk = Window(w["steps"], w["Es"], a_obs, p, G.MU)  # rechecks and the original point: not charged to the strategy
    L_o = chk.evaluate(th_hat).L
    g_o = G.grade(w, th_hat, sigma, ref_med)
    base = dict(cell=cell, seed=seed, family=family, t=t, s=s, strategy=strat, part=part, plan_id=plan_id,
                fingerprint=FINGERPRINT, host=socket.gethostname(), d_ex=w["d_ex"], d_u=w["d_u"], sigma=sigma,
                ref_med=ref_med, L_rec=row["L_rec"], L_o=L_o, L_o_drift=float(L_o - row["L_rec"]),
                err_o=g_o["err_id_rel"], z2_o=g_o.get("z2"), setup_s=round(setup_s, 3))
    fits = []
    if strat == "A":
        sa = a_starts(seed, family, t, w["cols"], R, p)
        for i in range(part * CHUNK, (part + 1) * CHUNK):
            _, r = fit_record(win, sa[i], w, sigma, ref_med, L_o, chk)
            fits.append(dict(r, idx=i))
    elif strat == "B":
        sb = b_starts(seed, family, t, w["cols"], R, p)
        for i in range(part * CHUNK, (part + 1) * CHUNK):
            _, r = fit_record(win, sb[i], w, sigma, ref_med, L_o, chk)
            fits.append(dict(r, idx=i))
    elif strat == "G":
        gs = g_starts(seed, family, t, w["cols"], R, ref, th_hat)
        for i in range(part * CHUNK, (part + 1) * CHUNK):
            d, kind, rep, th0 = gs[i]
            _, r = fit_record(win, th0, w, sigma, ref_med, L_o, chk)
            fits.append(dict(r, idx=i, size=d, kind=kind, rep=rep))
    elif strat == "C":
        fits.append(dict(continuation(inst, cfg, w, a_obs, t, sigma, ref_med, L_o, chk), idx=0))
    elif strat == "H":
        fits.append(dict(mu_path(w, a_obs, p, sigma, ref_med, L_o, chk), idx=0))
    elif strat == "E":
        _, r = fit_record(win, w["theta_true"], w, sigma, ref_med, L_o, chk)
        fits.append(dict(r, idx=0))
    elif strat == "D1":
        _, r = fit_record(win, starts[part], w, sigma, ref_med, L_o, chk, max_it=D1_CAP)
        fits.append(dict(r, idx=part, L_orig_start=row["starts"][part]["L"], label_orig_start=row["starts"][part]["label"]))
    elif strat == "D2":
        D2_STATS.clear()
        saved = est_fit.pre_stop
        est_fit.pre_stop = pre_stop_d2
        try:
            _, r = fit_record(win, starts[part], w, sigma, ref_med, L_o, chk)
        finally:
            est_fit.pre_stop = saved
        fits.append(dict(r, idx=part, L_orig_start=row["starts"][part]["L"], label_orig_start=row["starts"][part]["label"],
                         d2_checks=list(D2_STATS.get("checks", []))))
    else:
        raise ValueError(strat)
    if any("L_exact" in fr for fr in fits):
        t1, c0 = time.perf_counter(), dict(EXACT_CALLS)
        base["L_o_exact"] = exact_L(chk, th_hat)
        base["recheck_o_s"] = round(time.perf_counter() - t1, 3)
        base["recheck_o_calls"] = {k: EXACT_CALLS[k] - c0[k] for k in EXACT_CALLS}
    base["fits"] = fits
    base["seconds"] = round(time.perf_counter() - T0, 3)
    return base


def task_key(r):
    return tuple(r[k] for k in KEYFIELDS)


def run(out_dir, procs, pilot_only, limit):
    frozen = load_plan(out_dir)
    require_threads()
    pid = frozen["plan_id"]
    path = os.path.join(out_dir, "runs.jsonl")
    lk = lock(path)  # noqa: F841
    repair_tail(path)
    done, failed = read_records(path, task_key, FINGERPRINT)
    planned_set = {tuple(tk) for tk in frozen["tasks"]}
    stray = [k for k in list(done) + list(failed) if k not in planned_set]
    if stray:
        sys.exit(f"{path} holds {len(stray)} records outside the frozen plan (e.g. {stray[0]}): new --out")
    bad = [k for k, r in list(done.items()) + list(failed.items()) if r.get("plan_id") != pid]
    if bad:
        sys.exit(f"{path} holds {len(bad)} rows of another plan: new --out")
    tasks = [tuple(tk) for tk in frozen["tasks"]]
    if pilot_only:
        pt = {tuple(tk) for tk in frozen["pilot_tasks"]}
        tasks = [tk for tk in tasks if tk in pt]
    tasks = [tk for tk in tasks if tk not in done]
    # longest first: tail rows, then the capped reruns
    order = {"D1": 0, "E": 1, "C": 2, "H": 2, "A": 3, "G": 3, "B": 3, "D2": 4}
    is_t = {tuple(c[1:]) for c in frozen["cases"] if c[0] == "T"}
    tasks.sort(key=lambda tk: (tk[:5] not in is_t, order[tk[5]]))
    tasks = tasks[:limit]
    print(f"{len(tasks)} tasks -> {path} (build {FINGERPRINT}, plan {pid}, host {socket.gethostname()}; {len(done)} done, "
          f"{len(failed)} failed before and retried)", flush=True)
    t0 = time.time()
    payload = [tk + (frozen["rows"][json.dumps(list(tk[:5]))], pid) for tk in tasks]
    with Pool(procs) as pool, open(path, "a") as f:
        for i, rec in enumerate(pool.imap_unordered(Guarded(run_task, KEYFIELDS), payload)):
            if "failed" in rec:
                rec["plan_id"] = pid
            append(f, rec)
            tag = "FAILED " + rec["failed"].splitlines()[-1] if "failed" in rec else f"{rec['seconds']} s"
            print(f"[{i + 1}/{len(tasks)}] {task_key(rec)} {tag} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage0", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.stage0:
        require_threads()
        return run_stage0(a.out, a.procs)
    if a.plan:
        info = plan()
        p_path = os.path.join(a.out, "plan.json")
        if os.path.exists(p_path):
            old = json.load(open(p_path))
            if old["plan_id"] != info["plan_id"]:
                sys.exit(f"{p_path} is frozen (plan {old['plan_id']}); this would give {info['plan_id']}")
        json.dump(info, open(p_path, "w"), indent=1)
        print(json.dumps({k: v for k, v in info.items() if k not in ("tasks", "rows")}, indent=1))
        return
    run(a.out, a.procs, a.pilot, a.limit)


if __name__ == "__main__":
    main()
