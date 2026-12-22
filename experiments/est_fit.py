"""Fit a plan without oracle masks using active-set Gauss-Newton with an exact escape step.

Loss over a window of H' logged steps, theta = the schedule entries the window touches:
    L(theta) = sum_j ||a0(s_j, x_j, E_j theta) - a~_j||^2 + mu ||theta - theta_prior||^2,   theta >= 0.
a0 is the executor's first action: continuous and piecewise affine in theta, so L is piecewise quadratic.

From theta^k:
 1. execute every step: actions, masks (slack <= 1e-7), L;
 2. Gauss-Newton on the affine extension of the current masks (est_reduce.StepQP.affine), bounded least squares with the
    ridge term, backtracking on the true L (alpha = 1 .. 1/64, Armijo 1e-4). Inconsistent masks are repaired from the
    exact classification (strong + weak rows);
 3. region step: the exact minimum of L over the closure of the current piece (est_reduce.region_qp);
 4. escape: classify every step exactly (exact.classify). Inert weak rows are removed first: a smooth or inert step
    has one affine first-action map on a whole neighbourhood. If every step is resolved and the switching steps have at
    most COMBO_CAP piece combinations, minimise the local model of L on each combination's cone (theta >= 0, the
    switching pieces' cone rows). This is the region step on every incident piece, read on its tangent cone: a convex
    QP whose minimum at theta^k for every combination is equivalent to theta^k being a local minimum of L (with exact
    minimisation). Every predicted decrease above FLOOR is followed on the true L (alpha down to 2^-30); if none shows
    and none exceeds CERT_TOL (1 + L): "local_min_tol", with the model gap recorded. A finite threshold is not a
    certificate, so no label certifies.
    Otherwise (an unresolved step, too many combinations, a failed solve, a predicted decrease that does not show on the
    true L): single flips of every uncertain row and the all-flip combination, as region steps; else "stall". Failed
    solves are counted by caller ("fail_region:" main loop, "fail_flip:" fallback) with the raw status; a reported
    infeasibility is not taken as proof that a flipped piece is empty.
 5. stop: local_min_tol, stall, relative decrease < 1e-10 over two iterations, or 150 iterations ("iter_cap"). A small
    decrease first runs the escape at the current point: GN and region steps can creep along a kink while the escape
    still finds a decrease. The escape is accepted only if it lowers L by more than
    ESC_STOP_REL = 1e-6 relative; otherwise the path stops, as "local_min_tol" or
    "small_decrease", and the declined relative decrease is kept ("forgone"). None of these is a certificate;
    "local_min_tol" is the strongest.
At the stop the point is classified once more: "near_kink" counts rows the executor marks active
(slack <= 1e-7) that the exact classification calls inactive, and "unresolved_steps" the steps it could not resolve.
Every candidate is accepted only after re-execution shows a lower L, so the path is monotone whatever the masks. Solver
results other than optimal are counted as failures and never accepted.

The window is written against a small interface (Window + step models with .qp, .execute, .classify) so toy maps can be
plugged in (est_fixtures.py).
"""
from __future__ import annotations

import itertools
import math
import os
import sys
import time
from dataclasses import dataclass, field

import clarabel
import numpy as np
import scipy.sparse as sp
from scipy.optimize import lsq_linear

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

from est_reduce import KEYS, StepQP, _settings, active_vector, in_piece, reduce_step, region_qp, solved  # noqa: E402
from exact import SMOOTH, exact_point, initial_sets, network_pqp, classify  # noqa: E402

MAX_IT = 150
ALPHAS = tuple(2.0 ** -i for i in range(7))  # 1 .. 1/64
ESC_ALPHAS = tuple(2.0 ** -i for i in range(31))  # escape: the model is exact only near theta^k
ARMIJO = 1e-4
SMALL = 1e-10
ESC_STOP_REL = 1e-6  # pre-stop escape: accepted only if it lowers L by more than this, relative
CERT_TOL = 1e-9  # "local_min_tol": no incident piece's model predicts a decrease above CERT_TOL (1 + L) that shows
FLOOR = 1e-15  # predicted decreases above FLOOR (1 + L) are followed on the true L
COMBO_CAP = 256  # maximum number of incident piece combinations searched
LS_TOL = 1e-12


# ------------------------------------------------------------------ step models

@dataclass
class Local:
    """Exact classification of one step at a point."""
    status: str  # smooth | inert_* | switching | unresolved
    a0: np.ndarray | None = None  # exact first action (float)
    J: np.ndarray | None = None  # (m, d_u) first-action map on the neighbourhood (smooth / inert)
    pieces: list = field(default_factory=list)  # switching: (J, cone rows (k, d_u), act mask)
    act: np.ndarray | None = None  # strong + weak rows (None if unresolved)
    uncertain: list = field(default_factory=list)  # rows the fallback flips: U minus inert weak rows (smooth / inert),
    # weak + U (switching), U (unresolved)
    strong: list = field(default_factory=list)
    weak: list = field(default_factory=list)


def local_from_class(P, sc, m) -> Local:
    mc = P.mc

    def mask(rows):
        v = np.zeros(mc, bool)
        v[list(rows)] = True
        return v

    if sc.status == "unresolved" or sc.y is None:
        return Local(status="unresolved", uncertain=list(sc.U))
    fl = lambda rows: np.array([[float(v) for v in r] for r in rows], float)  # noqa: E731
    a0 = np.array([float(sc.y[v]) for v in P.obs])
    loc = Local(status=sc.status, a0=a0, act=mask(set(sc.strong) | set(sc.weak)), strong=list(sc.strong),
                weak=list(sc.weak))
    if sc.status in SMOOTH:
        loc.J = fl(sc.Jobs).reshape(m, -1)
        loc.uncertain = sorted(set(sc.U) - set(sc.weak))  # near-switch rows stay; inert weak rows are justified out
    else:  # switching
        loc.pieces = [(fl(pc.Jobs).reshape(m, -1), fl(pc.rows).reshape(len(pc.rows), -1), mask(set(sc.strong) | set(pc.T)))
                      for pc in sc.pieces]
        loc.uncertain = sorted(set(sc.weak) | set(sc.U))
    return loc


class NetStep:
    """One logged executor call (tracking): the executor, its float reduction and its exact classification."""

    def __init__(self, inst, cfg, s, x):
        from rhplan.executor import execute
        self._execute = execute
        self.inst, self.cfg, self.s, self.x = inst, cfg, np.asarray(s, float), np.asarray(x, float)
        self.K, self.R = cfg.n_blocks, int(inst.n_regions)
        self.qp: StepQP = reduce_step(inst, cfg, s, x)
        self.m = self.qp.m

    def execute(self, u):
        res = self._execute(self.inst, self.s, self.x, np.asarray(u, float).reshape(self.K, self.R), self.cfg)
        if res.status != "optimal":
            raise RuntimeError(f"executor: {res.status}")
        return res.a[0].copy(), active_vector(res), res

    def classify(self, u, res) -> Local:
        um = np.asarray(u, float).reshape(self.K, self.R)
        P = network_pqp(self.inst, self.cfg, self.s, self.x, um)
        strong0, U = initial_sets(P, self.inst, self.cfg, um, res)
        return local_from_class(P, classify(P, strong0, U), self.m)


class PQPStep:
    """A hand-built step (fixtures): float StepQP plus an exact PQP builder pqp(u) for classification. Executes by an
    exact classification of the PQP at u (so the toy's 'executor' is exact)."""

    def __init__(self, qp: StepQP, pqp_of):
        self.qp, self.pqp_of, self.m = qp, pqp_of, qp.m

    def execute(self, u):
        P = self.pqp_of(u)
        sc = exact_point(P)
        if sc.y is None:
            raise RuntimeError("toy step: no exact point")
        y = np.array([float(v) for v in sc.y])
        sl = self.qp.d - self.qp.C @ y
        return y[: self.m].copy(), sl <= 1e-7, (P, sc)

    def classify(self, u, handle) -> Local:
        P, sc = handle
        return local_from_class(P, sc, self.m)


# ------------------------------------------------------------------ window

@dataclass
class Eval:
    theta: np.ndarray
    L: float
    a0: list
    acts: list
    handles: list
    locs: list | None = None  # exact classification at theta, computed on demand


class Window:
    def __init__(self, steps, Es, a_obs, prior, mu):
        self.steps, self.Es = steps, [np.asarray(E, float) for E in Es]
        self.a_obs = [np.asarray(a, float) for a in a_obs]
        self.prior, self.mu = np.asarray(prior, float), float(mu)
        self.p = self.prior.size
        self.n_exec = 0
        self.n_classify = 0

    def u(self, j, theta):
        return self.Es[j] @ theta

    def evaluate(self, theta) -> Eval:
        theta = np.maximum(np.asarray(theta, float), 0.0)
        a0s, acts, hs = [], [], []
        L = self.mu * float(np.sum((theta - self.prior) ** 2))
        for j, st in enumerate(self.steps):
            a0, act, h = st.execute(self.u(j, theta))
            self.n_exec += 1
            a0s.append(a0)
            acts.append(act)
            hs.append(h)
            L += float(np.sum((a0 - self.a_obs[j]) ** 2))
        return Eval(theta, L, a0s, acts, hs)

    def classify(self, ev: Eval):
        if ev.locs is None:
            self.n_classify += len(self.steps)
            ev.locs = [st.classify(self.u(j, ev.theta), ev.handles[j]) for j, st in enumerate(self.steps)]
        return ev.locs

    def stack(self, maps):
        """maps[j] = (r_j, G_j) with a0_j(u) = r_j + G_j u. Returns (A, b): a0(theta) = b + A theta, stacked."""
        A = np.vstack([G @ E for (_, G), E in zip(maps, self.Es)])
        b = np.concatenate([r for r, _ in maps])
        return A, b

    def a_cat(self):
        return np.concatenate(self.a_obs)


def bounded_ls(A, y, prior, mu):
    """min ||A th - y||^2 + mu ||th - prior||^2, th >= 0 (BVLS on the augmented system). Returns (th, ok)."""
    p = A.shape[1]
    sq = math.sqrt(mu)
    Aa = np.vstack([A, sq * np.eye(p)]) if mu > 0 else A
    ya = np.concatenate([y, sq * np.asarray(prior, float)]) if mu > 0 else y
    try:
        res = lsq_linear(Aa, ya, bounds=(0.0, np.inf), method="bvls", tol=LS_TOL, max_iter=50 * p)
    except Exception:  # noqa: BLE001
        return None, False
    th = np.maximum(res.x, 0.0)
    g = 2.0 * (Aa.T @ (Aa @ th - ya))
    scale = 1e-8 * (1.0 + float(np.max(np.abs(2.0 * Aa.T @ ya), initial=0.0)))
    free = th > 0
    ok = res.status >= 1 and np.all(np.abs(g[free]) <= scale) and np.all(g[~free] >= -scale)
    return th, bool(ok)


def cone_ls(A, y, prior, mu, Gc, hc):
    """min ||A th - y||^2 + mu ||th - prior||^2 s.t. th >= 0, Gc th <= hc, in residual form (Clarabel). (th, val, ok)."""
    if Gc is None or Gc.shape[0] == 0:
        th, ok = bounded_ls(A, y, prior, mu)
        if not ok:
            return None, None, False
        return th, float(np.sum((A @ th - y) ** 2) + mu * np.sum((th - prior) ** 2)), True
    n, p = A.shape
    # variables [th (p), r (n)];  r = A th - y
    Pd = np.r_[np.full(p, 2.0 * mu), np.full(n, 2.0)]
    q = np.r_[-2.0 * mu * np.asarray(prior, float), np.zeros(n)]
    Aeq = sp.hstack([sp.csr_matrix(A), -sp.identity(n)], format="csr")
    Ain = sp.vstack([sp.hstack([-sp.identity(p), sp.csr_matrix((p, n))]),
                     sp.hstack([sp.csr_matrix(Gc), sp.csr_matrix((Gc.shape[0], n))])], format="csr")
    Am = sp.vstack([Aeq, Ain], format="csc")
    b = np.r_[y, np.zeros(p), hc]
    sol = clarabel.DefaultSolver(sp.diags(Pd, format="csc"), q, Am, b,
                                 [clarabel.ZeroConeT(n), clarabel.NonnegativeConeT(p + Gc.shape[0])], _settings()).solve()
    if not solved(sol.status):
        return None, None, False
    th = np.maximum(np.asarray(sol.x)[:p], 0.0)
    return th, float(np.sum((A @ th - y) ** 2) + mu * np.sum((th - prior) ** 2)), True


# ------------------------------------------------------------------ the estimator

@dataclass
class FitResult:
    theta: np.ndarray
    L: float
    label: str
    path: list  # (iteration, kind, alpha or None, L)
    n_iter: int
    n_solver_fail: int
    n_repair: int
    n_escape: int
    seconds: float
    acts: list = field(default_factory=list)
    fails: dict = field(default_factory=dict)  # solver failures by kind
    model_gap: float | None = None  # local_min_tol: largest predicted model decrease at the stop
    near_kink: int | None = None  # rows the executor marks active that the exact classification calls inactive, at
    # the stop, over resolved steps
    unresolved_steps: int | None = None  # steps the exact classification could not resolve at the stop
    forgone: float | None = None  # a pre-stop escape decrease declined as <= ESC_STOP_REL, relative to L


def _try_direction(win, ev, d, slope, alphas):
    """Backtracking with Armijo on the true L. Returns (Eval, alpha) or (None, None)."""
    if not (slope < 0):
        return None, None
    for al in alphas:
        e2 = win.evaluate(ev.theta + al * d)
        if e2.L < ev.L and e2.L <= ev.L + ARMIJO * al * slope:
            return e2, al
    return None, None


def _slope(win, A, b, ev, d):
    r = b + A @ ev.theta - win.a_cat()
    return float(2.0 * r @ (A @ d) + 2.0 * win.mu * (ev.theta - win.prior) @ d)


def gn_step(win, ev, stats):
    maps = []
    acts = list(ev.acts)
    locs = None
    for j, st in enumerate(win.steps):
        aff = st.qp.affine(acts[j])
        if aff is None:
            if locs is None:
                locs = win.classify(ev)
            stats["repair"] += 1
            if locs[j].act is None:
                return None, acts
            acts[j] = locs[j].act
            aff = st.qp.affine(acts[j])
            if aff is None:
                return None, acts
        maps.append(aff)
    A, b = win.stack(maps)
    th, ok = bounded_ls(A, win.a_cat() - b, win.prior, win.mu)
    if not ok:
        stats["fail"] += 1; stats["fail_gn"] += 1
        return None, acts
    d = th - ev.theta
    e2, al = _try_direction(win, ev, d, _slope(win, A, b, ev, d), ALPHAS)
    return (None if e2 is None else (e2, al)), acts


def region_step(win, ev, acts, stats, repair=True):
    """Minimise the loss over the piece defined by the given masks. A failed solve with numerical masks (an empty or inconsistent piece: a row at
    slack up to 1e-7 held active) is retried once with the exact masks (strong + weak rows) of every resolved step."""
    th, status = region_qp([st.qp for st in win.steps], win.Es, acts, win.a_obs, win.prior, win.mu)
    if th is None:  # every unsuccessful solve is counted, also when the repair then succeeds
        stats["fail"] += 1
        key = ("fail_region:" if repair else "fail_flip:") + status
        stats[key] = stats.get(key, 0) + 1
        if repair:
            locs = win.classify(ev)
            exact = [l.act if l.act is not None else a for l, a in zip(locs, acts)]
            if any(not np.array_equal(e, a) for e, a in zip(exact, acts)):
                stats["repair"] += 1
                th, status = region_qp([st.qp for st in win.steps], win.Es, exact, win.a_obs, win.prior, win.mu)
                if th is None:
                    stats["fail"] += 1
                    stats["fail_region_repaired:" + status] = stats.get("fail_region_repaired:" + status, 0) + 1
                else:
                    stats["repair_ok"] = stats.get("repair_ok", 0) + 1
    if th is None:
        return None
    e2 = win.evaluate(th)
    return e2 if e2.L < ev.L else None


def escape(win, ev, stats, allflip=True):
    """Search incident pieces for a decrease. Returns (Eval, kind) for an accepted decrease, or (None, label)."""
    stats["escape"] += 1
    stats["model_gap"] = 0.0
    locs = win.classify(ev)
    resolved = all(l.status != "unresolved" for l in locs)
    sw = [j for j, l in enumerate(locs) if l.status == "switching"]
    ncomb = math.prod(len(locs[j].pieces) for j in sw) if sw else 1
    failed = False
    if resolved and ncomb <= COMBO_CAP:
        a_cat = win.a_cat()
        a0 = np.concatenate([l.a0 for l in locs])
        m0 = float(np.sum((a0 - a_cat) ** 2) + win.mu * np.sum((ev.theta - win.prior) ** 2))
        cands = []
        for combo in itertools.product(*[range(len(locs[j].pieces)) for j in sw]):
            pick = dict(zip(sw, combo))
            Js, Gc = [], []
            for j, l in enumerate(locs):
                if j in pick:
                    J, rows, _ = l.pieces[pick[j]]
                    if rows.size:
                        Gc.append(-(rows @ win.Es[j]))
                else:
                    J = l.J
                Js.append(J)
            A = np.vstack([J @ E for J, E in zip(Js, win.Es)])
            b = a0 - A @ ev.theta
            Gm = np.vstack(Gc) if Gc else None
            th, val, ok = cone_ls(A, a_cat - b, win.prior, win.mu, Gm, None if Gm is None else Gm @ ev.theta)
            if not ok:
                failed = True
                stats["fail"] += 1; stats["fail_cone"] += 1
                continue
            stats["model_gap"] = max(stats.get("model_gap", 0.0), m0 - val)
            if val < m0 - FLOOR * (1.0 + m0):
                cands.append((val, th, A, b))
        for val, th, A, b in sorted(cands, key=lambda c: c[0]):
            d = th - ev.theta
            e2, al = _try_direction(win, ev, d, _slope(win, A, b, ev, d), ESC_ALPHAS)
            if e2 is not None:
                return e2, "escape_cone"
        # Every incident piece solved and none predicts a decrease above CERT_TOL that shows on the true L. Not a
        # certificate (a finite threshold admits strict non-minima); the model gap is kept.
        if not failed and stats.get("model_gap", 0.0) <= CERT_TOL * (1.0 + m0):
            return None, "local_min_tol"
    # fallback: single flips and the all-flip combination, as region steps
    base = [l.act if l.act is not None else ev.acts[j] for j, l in enumerate(locs)]
    unc = [(j, i) for j, l in enumerate(locs) for i in l.uncertain]
    trials = [[(j, i)] for j, i in unc]
    if allflip and len(unc) > 1:
        trials.append(unc)
    best = None
    for tr in trials:
        acts = [a.copy() for a in base]
        for j, i in tr:
            acts[j][i] = not acts[j][i]
        e2 = region_step(win, ev, acts, stats, repair=False)
        if e2 is not None and (best is None or e2.L < best.L):
            best = e2
    if best is not None:
        return best, "escape_flip"
    return None, "stall"


def pre_stop(win, ev, stats, allflip=True):
    """Run the escape before a small-decrease stop. Returns (Eval, kind) to continue, or (None, label)
    to stop. A decrease of at most ESC_STOP_REL * L is declined and recorded in stats["forgone"]."""
    e2, k = escape(win, ev, stats, allflip=allflip)
    if e2 is not None and ev.L - e2.L > ESC_STOP_REL * ev.L:
        return e2, k
    if e2 is not None:
        stats["forgone"] = (ev.L - e2.L) / ev.L
    return None, "local_min_tol" if k == "local_min_tol" else "small_decrease"


def final_class(win, ev):
    """At the stop: (near_kink, unresolved_steps), see the module docstring."""
    locs = win.classify(ev)
    near = int(sum(np.sum(a & ~l.act) for a, l in zip(ev.acts, locs) if l.act is not None))
    return near, int(sum(l.act is None for l in locs))


def fit(win: Window, theta0, max_it=MAX_IT, allflip=True) -> FitResult:
    t0 = time.perf_counter()
    stats = dict(fail=0, fail_gn=0, fail_cone=0, repair=0, escape=0)
    ev = win.evaluate(theta0)
    path = [(0, "start", None, ev.L)]
    hist = [ev.L]
    label = "iter_cap"
    it = 0
    for it in range(1, max_it + 1):
        out, acts = gn_step(win, ev, stats)
        kind, al = None, None
        if out is not None:
            ev, al = out
            kind = "gn"
        if kind is None:
            e2 = region_step(win, ev, acts, stats)
            if e2 is not None:
                ev, kind = e2, "region"
        if kind is None:
            e2, k = escape(win, ev, stats, allflip=allflip)
            if e2 is None:
                label = k
                break
            ev, kind = e2, k
        path.append((it, kind, al, ev.L))
        hist.append(ev.L)
        if len(hist) >= 3 and hist[-3] - hist[-1] <= SMALL * hist[-3]:
            e2, k = pre_stop(win, ev, stats, allflip=allflip)
            if e2 is None:
                label = k
                break
            ev = e2
            path.append((it, k, None, ev.L))
            hist.append(ev.L)
    near, unres = final_class(win, ev)
    return FitResult(theta=ev.theta, L=ev.L, label=label, path=path, n_iter=it, n_solver_fail=stats["fail"],
                     n_repair=stats["repair"], n_escape=stats["escape"], seconds=time.perf_counter() - t0,
                     acts=[a.copy() for a in ev.acts],
                     fails={k: v for k, v in stats.items()
                            if (k.startswith("fail_") or k.startswith("repair_")) and v},
                     model_gap=stats.get("model_gap") if label == "local_min_tol" else None, near_kink=near,
                     unresolved_steps=unres, forgone=stats.get("forgone"))


def oracle_fit(win: Window, acts):
    """Comparator (c): the region step with the given (true) masks, from the window's prior. Polished: the bounded
    least-squares minimiser of the piece's affine extension is the region optimum when the executor reproduces it
    there and theta lies in every step's piece (inactive rows feasible, a non-negative multiplier on the active rows:
    est_reduce.in_piece; first-action agreement alone does not show it).
    Returns (Eval or None, how)."""
    maps = [st.qp.affine(a) for st, a in zip(win.steps, acts)]
    if all(m is not None for m in maps):
        A, b = win.stack(maps)
        th, ok = bounded_ls(A, win.a_cat() - b, win.prior, win.mu)
        if ok:
            e = win.evaluate(th)
            if (np.max(np.abs(np.concatenate(e.a0) - (b + A @ th))) <= 1e-9
                    and all(in_piece(st.qp, a, E, th) for st, a, E in zip(win.steps, acts, win.Es))):
                return e, "affine_interior"
    th, status = region_qp([st.qp for st in win.steps], win.Es, acts, win.a_obs, win.prior, win.mu)
    if th is None:
        return None, status
    return win.evaluate(th), "region_qp"
