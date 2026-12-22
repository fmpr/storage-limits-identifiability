"""Generate bounded plan revisions and execute them from saved anchor states.

Timing. At step tau the planner revises, then the executor acts. v_t is the schedule after the revision at t; the
estimand for a window anchored at t is c_true = rows t..t+K-1 of v_t (= E0 theta_t, theta_t the anchor snapshot).

Anchor forks. Each window branches from the grid episode at its anchor state s_t with v_t = the grid schedule. Arm 0
keeps the schedule frozen and reproduces the grid window bit for bit. Revised arms change rows > t only, after t: the
first revision is at tau = t + 1. Every arm uses the grid episode's realised inflows x_tau (so the same inflow noise)
and, downstream, the same action-noise draw (stream 6, absolute time).

Offsets. A revision history is carried as the offsets of the executed plans from the anchor snapshot:
    u_j = E_j theta_t + r_j,   r_j shape (K, R),   j = 0..H'-1,   r_0 = 0.
Entry (j, k, r) is the departure of schedule row t + j + k*b of region r, as held at tau = t + j, from v_t. Any r with
r_0 = 0 is realisable (at tau the planner may set rows tau..tau+(K-1)b freely), so adverse revisions are given as r.
Size = max_{j,k,r} |r_{j,k,r}| / ref_r, ref = Phi s0. Random paths are rescaled to equality; adverse ones satisfy <=.

Random laws (stream (seed, 7, family, shape, t), paired across eps: the raw path is drawn once and rescaled):
  level  a Gaussian walk: each replanning tau = t+1..t+H'-1 shifts all future rows of region r by g_{tau,r} ~ N(0,1);
         D_tau[row, r] = sum_{t < tau' <= tau} g_{tau',r} for every row >= tau.
  white  independent draws per row: D_tau[row, r] = sum_{t < tau' <= tau} g_{tau',row,r}.
  r_j[k, r] = ref_r * c * D_{t+j}[t + j + k*b, r], with c set so that the maximum departure is exactly eps.

Data plumbing (the reason this module exists apart from est_grade): est_grade.py:221 sets b_true = a_log - M theta_true
and its BLUE shortcut is theta_true + lstsq(M, noise); both would absorb the revision into the intercept. Here the
snapshot theta_t, the executed plans u_j and the offsets r_j are stored apart, the intercepts are b_j = a_j - G_j u_j
with G_j the first-action map of the piece at the executed plan (episodes.analyse_step), and every fit regresses the
actual revised response.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

import est_grade as G  # noqa: E402
from est_reduce import KEYS, active_vector  # noqa: E402
from core import stream  # noqa: E402
from exact import SMOOTH, masks  # noqa: E402
from episodes import analyse_step  # noqa: E402
from rhplan.executor import execute, first_action  # noqa: E402
from rhplan.plans import FAMILIES  # noqa: E402
from paths import results  # noqa: E402

HP = G.HP
CELLS_P1 = ("k0.0/12-4", "k0.0/12-6")
ANCHORS_P1 = (0, 8, 16)
SHAPES = ("level", "white")
EPS_RANDOM = (0.001, 0.01, 0.05)
EPS_ADVERSE = (0.001, 0.01)
EPS_MAX = 0.05
MIN_TARGET_REL = 0.1  # unrevised targets are at least 0.1 ref (sample_schedule: 0.5 x (1 - 0.8)); asserted
OUT = results("revisions")


def rev_fingerprint():
    """est_grade's fingerprint (estimator, executor, schedules) plus the revision sources."""
    h = hashlib.sha256(G.FINGERPRINT.encode())
    for f in ("rev_fork.py", "rev_affine.py", "rev_matched.py", "rev_est.py"):
        p = os.path.join(_HERE, f)
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


def preselected(cells=CELLS_P1, anchors=ANCHORS_P1):
    """Preselected windows for the revision experiment: (cell, seed, family, t), every complete grid window at the anchors (144)."""
    return [(c, s, f, t) for c in cells for (s, f, t) in G.eligible(c, anchors)]


def ref_vector(inst):
    return np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)


# ------------------------------------------------------------------ revision laws

def raw_path(seed, family, t, shape, K, R, b, Hp=HP):
    """Unscaled departures D (Hp, K, R) in reference units, D[0] = 0 (the anchor's own plan is never revised)."""
    sh = SHAPES.index(shape)
    rng = np.random.default_rng(stream(seed, 7, FAMILIES.index(family), sh, t))
    W = Hp + (K - 1) * b  # schedule rows the window's executed plans read, relative to t
    D = np.zeros((Hp, K, R))
    if shape == "level":
        g = rng.standard_normal((Hp - 1, R))  # replanning tau = t + 1 .. t + Hp - 1
        cum = np.cumsum(g, axis=0)
        for j in range(1, Hp):
            D[j] = cum[j - 1][None, :]
    else:
        g = rng.standard_normal((Hp - 1, W, R))
        cum = np.cumsum(g, axis=0)  # cum[j-1, row] = sum of draws at tau' = t+1..t+j for that row
        for j in range(1, Hp):
            for k in range(K):
                D[j, k] = cum[j - 1, j + k * b]
    return D


def random_offsets(seed, family, t, shape, eps, ref, K, R, b, Hp=HP):
    """r (Hp, K, R) with maximum departure exactly eps (relative to ref, per region)."""
    D = raw_path(seed, family, t, shape, K, R, b, Hp)
    m = float(np.max(np.abs(D)))
    assert m > 0
    return (eps / m) * D * np.asarray(ref, float)[None, None, :]


def departure(r, ref):
    return float(np.max(np.abs(np.asarray(r) / np.asarray(ref, float)[None, None, :]), initial=0.0))


def check_offsets(r, ref, eps, exact):
    """Rows <= t never revised (r_0 = 0); maximum departure == eps (random) or <= eps (adverse)."""
    r = np.asarray(r, float)
    assert np.all(r[0] == 0.0), "the anchor's own plan (rows of v_t at tau = t) must not be revised"
    d = departure(r, ref)
    if exact:
        assert abs(d - eps) <= 1e-12 * eps, f"random path departure {d} != eps {eps}"
    else:
        assert d <= eps * (1 + 1e-12), f"adverse departure {d} > eps {eps}"
    return d


def check_no_clip(theta_t, ref, R):
    """Unrevised targets are at least MIN_TARGET_REL ref, so departures up to EPS_MAX never reach 0."""
    rel = np.asarray(theta_t, float).reshape(-1, R) / np.asarray(ref, float)[None, :]
    lo = float(np.min(rel))
    assert lo >= MIN_TARGET_REL * (1 - 1e-12) > EPS_MAX, f"unrevised target at {lo} ref"
    return lo


# ------------------------------------------------------------------ forks

def fork(inst, cfg, ep, xs, t, theta_t, Es, r, Hp=HP):
    """Roll the window out from the anchor state s_t with executed plans u_j = E_j theta_t + r_j and the grid's
    realised inflows. Same arithmetic as rhplan.rollout.rollout. Returns dict(states (Hp+1, n), u (Hp, K, R), a (Hp, m),
    res [ExecResult], terminated_at (j or None))."""
    K, R = cfg.n_blocks, int(inst.n_regions)
    Bm = np.asarray(inst.B, dtype=float)
    storage = np.array(inst.storage, dtype=float)
    s = np.array(ep.states[t], dtype=float)
    states, us, acts, ress = [s.copy()], [], [], []
    for j in range(Hp):
        u = (np.asarray(Es[j], float) @ theta_t).reshape(K, R) + np.asarray(r[j], float)
        assert np.all(u >= 0.0), "revised plan below zero"
        res = execute(inst, s, xs[t + j], u, cfg)
        if res.status == "infeasible":
            return dict(states=np.array(states), u=np.array(us), a=np.array(acts), res=ress, terminated_at=j)
        a = first_action(res)
        z = s + Bm @ a + ep.inflows[t + j]
        s = np.clip(z, 0.0, storage)
        states.append(s.copy())
        us.append(u)
        acts.append(a)
        ress.append(res)
    return dict(states=np.array(states), u=np.array(us), a=np.array(acts), res=ress, terminated_at=None)


def fork_maps(inst, cfg, xs, t, fk, d_u):
    """Exact classification at the executed plans. Returns dict(statuses, smooth, G [(m, d_u)], act [bool vec],
    masks [exact strong + weak rows, KEYS order], jobs [exact maps, Fractions]).
    G is the first-action map of the (unique) piece; only smooth or inert steps have one."""
    statuses, Gs, acts, true_acts, jobs = [], [], [], [], []
    for j, (u, res) in enumerate(zip(fk["u"], fk["res"])):
        P, sc = analyse_step(inst, cfg, fk["states"][j], xs[t + j], u, res)
        statuses.append(sc.status)
        acts.append(active_vector(res))
        if sc.status in SMOOTH:
            Gs.append(np.array([[float(v) for v in row] for row in sc.Jobs]).reshape(-1, d_u))
            jobs.append(sc.Jobs)
            mk = masks(P, set(sc.strong) | set(sc.weak))  # exact masks of the piece (as est_grade.setup_window)
            true_acts.append(np.concatenate([mk[k].ravel() for k in KEYS]))
        else:
            Gs.append(None)
            true_acts.append(None)
            jobs.append(None)
    return dict(statuses=statuses, smooth=all(s in SMOOTH for s in statuses), G=Gs, act=acts, masks=true_acts,
                jobs=jobs)


def intercepts(a, Gs, u):
    """b_j = a_j - G_j u_j at the EXECUTED plan (never a_j - G_j E_j theta_t, which would absorb the revision)."""
    return [np.asarray(aj, float) - Gj @ np.asarray(uj, float).ravel() for aj, Gj, uj in zip(a, Gs, u)]


def stack_maps(Gs, Es):
    return np.vstack([Gj @ np.asarray(E, float) for Gj, E in zip(Gs, Es)])


def window(cell, seed, family, t):
    """Arm 0 setup from the grid (est_grade.setup_window: exact F, d_ex, pieces at the truth) plus the episode."""
    inst, cfg, sched, ep, xs, noise = G.episode(seed, family, cell)
    w = G.setup_window(inst, cfg, sched, ep, xs, t)
    assert w["complete"], "preselected windows are complete grid windows"
    ref = ref_vector(inst)
    w.update(ref=ref, ref_med=float(np.median(ref)), cap_med=float(np.median(inst.capacity)),
             no_clip_min=check_no_clip(w["theta_true"], ref, int(inst.n_regions)))
    return inst, cfg, sched, ep, xs, noise, w


# ------------------------------------------------------------------ records (resume safety)

def require_threads():
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        sys.exit("set OPENBLAS_NUM_THREADS=1 (threads are pinned for reproducible timing)")


def lock(path):
    """Exclusive non-blocking lock on <path>.lock for the writer's lifetime (no concurrent writers)."""
    import fcntl
    fh = open(path + ".lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"{path} is being written by another process")
    return fh


def repair_tail(path):
    """Under the writer lock, before appending: a final line without its newline is either a complete record (the
    newline is added) or an interrupted write (it is cut off), so appends always start on a fresh line."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as fh:
        data = fh.read()
        if data.endswith(b"\n"):
            return
        cut = data.rfind(b"\n") + 1
        try:
            json.loads(data[cut:])
            fh.write(b"\n")
        except json.JSONDecodeError:
            fh.truncate(cut)
            print(f"warning: {path}: removed an interrupted final record", file=sys.stderr)


def read_records(path, keyfn, fingerprint=None):
    """Keyed records from a JSONL file. A truncated final line (interrupted write) is ignored with a warning; any other
    unparsable line is fatal. A completed record supersedes a failure record for the same key; two completed records for
    one key, or a record of another build (when fingerprint is given), are fatal. Returns (done, failed) dicts."""
    done, failed = {}, {}
    if not os.path.exists(path):
        return done, failed
    lines = open(path).read().split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"warning: {path}: ignoring a truncated final record", file=sys.stderr)
                continue
            sys.exit(f"{path}: unparsable record at line {i + 1}")
        if fingerprint is not None and r.get("fingerprint") != fingerprint:
            sys.exit(f"{path} holds a record of another build ({r.get('fingerprint')} != {fingerprint}): new --out")
        k = keyfn(r)
        if "failed" in r:
            if k not in done:
                failed[k] = r
            continue
        if k in done:
            sys.exit(f"{path}: duplicate completed record for {k}")
        done[k] = r
        failed.pop(k, None)
    return done, failed


def append(fh, rec):
    """One record per line, flushed and fsynced, so an interruption can only truncate the final line."""
    fh.write(json.dumps(rec) + "\n")
    fh.flush()
    os.fsync(fh.fileno())


class Guarded:
    """Wrap a module-level worker so an exception becomes a keyed failure record instead of killing the pool
    (a class, not a closure, so the pool can pickle it)."""

    def __init__(self, fn, keyfields):
        self.fn, self.keyfields = fn, keyfields

    def __call__(self, task):
        try:
            return self.fn(task)
        except Exception:  # noqa: BLE001
            import traceback
            return dict(zip(self.keyfields, task), failed=traceback.format_exc(limit=8), fingerprint=rev_fingerprint())
