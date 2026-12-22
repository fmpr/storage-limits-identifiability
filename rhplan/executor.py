"""Solve the receding-horizon quadratic programme for tracking or bands control.

Given the current levels ``s`` (written s_0 below), a forecast of inflows ``x_forecast`` (rows x_0..x_{H-1})
and a plan ``u``, the executor solves one convex QP over the horizon and returns the action sequence,
the predicted levels, the multipliers, the active set and a KKT certificate. Only ``a_0`` is applied
by the closed-loop rollout.

Decision variables
------------------
* ``a[k]`` for k = 0..H-1, each of length ``inst.n_actions`` (flows, incidence-matrix column order).
* ``s[k]`` for k = 0..H-1 holding the predicted levels s_1..s_H (so ``s[k]`` is the level after
  action ``a[k]``), each of length ``inst.n_nodes``.
* bands mode only: ``xi_lo[k]``, ``xi_hi[k]`` for k = 0..H-1, each of length ``inst.n_regions``.

Plan
----
``u`` has shape ``(n_blocks, n_regions)`` with ``n_blocks = ceil(H / block_len)``. The target for the
predicted level ``s[k]`` is ``target[k] = u[k // block_len]``.

Problem (all constraints hard, with s_0 = the given ``s``)
--------------------------------------------------------
dynamics:   s[k] = s_prev + B a[k] + x_forecast[k],  where s_prev = s_0 for k = 0, else s[k-1]
bounds:     0 <= a[k] <= inst.capacity,   0 <= s[k] <= inst.storage

tracking objective:  sum_k ||Phi s[k] - target[k]||^2 + rho * sum_k ||a[k]||^2
node buffer (both modes, added to the objective; off by default):
                     + kappa * sum_k ||s[k] - buffer_frac * storage||^2      (kappa = cfg.node_buffer >= 0)
bands (soft):        Phi s[k] >= target[k] - w - xi_lo[k],   Phi s[k] <= target[k] + w + xi_hi[k],
                     xi_lo[k] >= 0, xi_hi[k] >= 0
bands objective:     rho * sum_k ||a[k]||^2 + sum_k (M * 1'(xi_lo[k] + xi_hi[k])
                                                    + eps * (||xi_lo[k]||^2 + ||xi_hi[k]||^2))

Lagrangian and multiplier signs
-------------------------------
L = f + sum_k nu[k]'(s[k] - s_prev - B a[k] - x_forecast[k])
      + sum_k [ lam_a_lo[k]'(-a[k]) + lam_a_hi[k]'(a[k] - capacity)
              + lam_s_lo[k]'(-s[k]) + lam_s_hi[k]'(s[k] - storage) ]
      + bands: sum_k [ lam_b_lo[k]'(target[k] - w - xi_lo[k] - Phi s[k])
                     + lam_b_hi[k]'(Phi s[k] - target[k] - w - xi_hi[k])
                     + lam_xi_lo[k]'(-xi_lo[k]) + lam_xi_hi[k]'(-xi_hi[k]) ]
All lam_* >= 0; nu is free. Each inequality is written g <= 0 with slack -g >= 0.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field

import clarabel
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from rhplan.instance import Instance, is_feasible


ACTIVE_TOL = 1e-7  # an inequality is active iff its slack (-g) <= ACTIVE_TOL


@dataclass(frozen=True)
class ExecutorConfig:
    horizon: int  # H >= 1
    block_len: int  # >= 1
    mode: str  # "tracking" or "bands"
    rho: float = 1e-2  # > 0
    band_width: float | tuple = 0.1  # w >= 0, bands mode: a scalar, or one width per region (length n_regions)
    slack_lin: float = 10.0  # M > 0, bands mode
    slack_quad: float = 1e-2  # eps > 0, bands mode
    node_buffer: float = 0.0  # kappa >= 0: weight on keeping every node near buffer_frac of its storage
    buffer_frac: float = 0.5  # in [0, 1]

    @property
    def n_blocks(self) -> int:
        """ceil(horizon / block_len)."""
        h = _as_pos_int("horizon", self.horizon)
        b = _as_pos_int("block_len", self.block_len)
        return -(-h // b)


@dataclass
class ExecResult:
    status: str  # "optimal" or "infeasible"
    a: np.ndarray | None  # (H, n_actions)
    s: np.ndarray | None  # (H, n_nodes) predicted levels s_1..s_H
    xi_lo: np.ndarray | None  # (H, n_regions) in bands mode, else None
    xi_hi: np.ndarray | None  # (H, n_regions) in bands mode, else None
    objective: float | None  # f at the returned primal point, recomputed from it (not the solver's report)
    multipliers: dict = field(default_factory=dict)
    """Keys "nu" (H, n_nodes); "a_lo", "a_hi" (H, n_actions); "s_lo", "s_hi" (H, n_nodes);
    bands only: "b_lo", "b_hi", "xi_lo", "xi_hi" (H, n_regions). Signs as in the module Lagrangian."""
    active: dict = field(default_factory=dict)
    """Same inequality keys as ``multipliers`` (not "nu"); boolean arrays, True iff slack <= ACTIVE_TOL."""
    certificate: dict = field(default_factory=dict)
    """Computed from the returned primal point and multipliers only:
    "primal_residual": max over all constraints of the violation (0 if satisfied; dynamics in abs value);
    "stationarity_residual": max abs entry of the gradient of L with respect to all decision variables;
    "dual_feasibility": min over all lam_* entries (should be >= 0 up to tolerance; 0.0 if no inequalities);
    "complementarity": sum over all inequalities of lam * slack;
    "dual_value": objective - complementarity (equal to the Lagrangian dual value when stationarity holds);
    "gap": objective - dual_value."""


def expand_plan(u: np.ndarray, cfg: ExecutorConfig, n_regions: int) -> np.ndarray:
    """Return the per-step targets, shape (H, n_regions): row k is u[k // block_len].

    Raise ValueError if ``u`` does not have shape (cfg.n_blocks, n_regions).
    """
    H = _as_pos_int("cfg.horizon", cfg.horizon)
    L = _as_pos_int("cfg.block_len", cfg.block_len)
    R = _as_pos_int("n_regions", n_regions)
    u = _as_float_array("u", u)
    n_blocks = -(-H // L)
    if u.shape != (n_blocks, R):
        raise ValueError(f"u has shape {u.shape}, expected ({n_blocks}, {R})")
    return u[np.arange(H) // L].copy()


def execute(
    inst: Instance,
    s: np.ndarray,
    x_forecast: np.ndarray,
    u: np.ndarray,
    cfg: ExecutorConfig,
) -> ExecResult:
    """Solve the executor QP described in the module docstring.

    * Validate inputs: ``s`` shape (n_nodes,), ``x_forecast`` shape (H, n_nodes), ``u`` shape
      (n_blocks, n_regions), a valid ``cfg`` (mode in {"tracking", "bands"}, positive horizon, block_len,
      rho, slack_lin, slack_quad, non-negative band_width). Raise ValueError otherwise. Do not modify
      the inputs (instance arrays may be read-only).
    * If no feasible point exists (use ``rhplan.instance.is_feasible(inst, s, x_forecast)``; the bands
      are soft, so feasibility does not depend on the plan), return status "infeasible" with every
      other field None or empty.
    * Otherwise solve to high accuracy (e.g. cvxpy with Clarabel, tolerances ~1e-10) and return status
      "optimal" with all fields filled. The optimum is unique (the objective is strictly convex in the
      actions and slacks, and the levels are fixed by the dynamics).
    * On an in-domain call: primal_residual < 1e-6, stationarity_residual < 1e-6 * (1 + max |multiplier|),
      dual_feasibility > -1e-8, |gap| <= 1e-7 * (1 + |objective|).
    """
    p = _validate_config(cfg)
    n, R, m = int(inst.n_nodes), int(inst.n_regions), int(inst.n_actions)
    H = p["H"]
    s0 = _as_float_array("s", s)
    if s0.shape != (n,):
        raise ValueError(f"s has shape {s0.shape}, expected ({n},)")
    x = _as_float_array("x_forecast", x_forecast)
    if x.shape != (H, n):
        raise ValueError(f"x_forecast has shape {x.shape}, expected ({H}, {n})")
    target = expand_plan(u, cfg, R)
    if not (np.all(np.isfinite(s0)) and np.all(np.isfinite(x)) and np.all(np.isfinite(target))):
        raise ValueError("s, x_forecast and u must be finite")
    B = np.asarray(inst.B, dtype=float)
    if B.shape != (n, m):
        raise ValueError(f"inst.B has shape {B.shape}, expected ({n}, {m})")

    if not is_feasible(inst, s0, x):
        return ExecResult(status="infeasible", a=None, s=None, xi_lo=None, xi_hi=None, objective=None)

    qp = _build_qp(inst, s0, x, target, p)
    z, y = _solve_ipm(qp)
    # is_feasible accepts bound violations up to 1e-9, so on the feasibility boundary the exact QP
    # may have no point at all. Relax the hard bounds by a few multiples of that tolerance; the
    # certificate below is still measured against the original constraints.
    for relax in (4e-9, 4e-8, 4e-7):
        if z is not None:
            break
        qp = dict(qp, h=qp["h"] + relax * qp["hard_rows"])
        z, y = _solve_ipm(qp)
    if z is None:
        raise RuntimeError("executor QP could not be solved although the horizon is feasible")
    best = _unpack(qp, z, y, active_set=None)
    best_cert = _evaluate(inst, s0, x, target, p, best)

    def accept(cand: dict) -> bool:
        ev = _evaluate(inst, s0, x, target, p, cand)
        return _certificate_ok(ev) and (
            ev["objective"] <= best_cert["objective"] + 1e-9 * (1.0 + abs(best_cert["objective"])))

    polished = _polish(qp, z, y, accept)
    if polished is not None:
        best, best_cert = polished, _evaluate(inst, s0, x, target, p, polished)

    bands = p["mode"] == "bands"
    return ExecResult(
        status="optimal",
        a=best["a"],
        s=best["s"],
        xi_lo=best["xi_lo"] if bands else None,
        xi_hi=best["xi_hi"] if bands else None,
        objective=best_cert["objective"],
        multipliers=best["mult"],
        active=best_cert["active"],
        certificate=best_cert["certificate"],
    )


def first_action(res: ExecResult) -> np.ndarray:
    """Return a copy of ``res.a[0]``; raise ValueError if the result is not optimal."""
    if getattr(res, "status", None) != "optimal" or getattr(res, "a", None) is None:
        raise ValueError("first_action needs an optimal ExecResult")
    return np.array(res.a[0], dtype=float, copy=True)


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------

_MODES = ("tracking", "bands")
_INEQ_KEYS_TRACKING = ("a_lo", "a_hi", "s_lo", "s_hi")
# Inequalities that are plain variable bounds: key -> (variable, bound side).
_VAR_BOUNDS = {"a_lo": ("a", "lo"), "a_hi": ("a", "hi"), "s_lo": ("s", "lo"), "s_hi": ("s", "hi"),
               "xi_lo": ("xi_lo", "lo"), "xi_hi": ("xi_hi", "lo")}


def _as_pos_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _as_real(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _as_float_array(name: str, value) -> np.ndarray:
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc


def _validate_config(cfg) -> dict:
    if not isinstance(cfg, ExecutorConfig):
        raise ValueError(f"cfg must be an ExecutorConfig, got {type(cfg).__name__}")
    mode = cfg.mode
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError(f"cfg.mode must be one of {_MODES}, got {mode!r}")
    p = {
        "mode": mode,
        "H": _as_pos_int("cfg.horizon", cfg.horizon),
        "L": _as_pos_int("cfg.block_len", cfg.block_len),
        "rho": _as_real("cfg.rho", cfg.rho),
        "w": _band_width(cfg.band_width),
        "M": _as_real("cfg.slack_lin", cfg.slack_lin),
        "eps": _as_real("cfg.slack_quad", cfg.slack_quad),
        "kappa": _as_real("cfg.node_buffer", cfg.node_buffer),
        "fbuf": _as_real("cfg.buffer_frac", cfg.buffer_frac),
    }
    if not p["kappa"] >= 0:
        raise ValueError(f"cfg.node_buffer must be >= 0, got {p['kappa']}")
    if not 0 <= p["fbuf"] <= 1:
        raise ValueError(f"cfg.buffer_frac must be in [0, 1], got {p['fbuf']}")
    for key, name in (("rho", "rho"), ("M", "slack_lin"), ("eps", "slack_quad")):
        if not p[key] > 0:
            raise ValueError(f"cfg.{name} must be > 0, got {p[key]}")
    if not np.all(np.asarray(p["w"]) >= 0):
        raise ValueError(f"cfg.band_width must be >= 0, got {p['w']}")
    return p


def _band_width(value):
    """A float, or a read-only (n_regions,) float array for per-region widths (checked against R in _build_qp)."""
    if np.ndim(value) == 0:
        return _as_real("cfg.band_width", value)
    w = np.array(_as_float_array("cfg.band_width", value), dtype=float, copy=True)  # never freeze the caller's array
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)):
        raise ValueError(f"cfg.band_width must be a finite scalar or a 1-D vector, got {value!r}")
    w.setflags(write=False)
    return w


# --------------------------------------------------------------------------------------------
# QP in matrix form:  min 1/2 z'Pz + q'z (+ const)   s.t.  A_eq z = b_eq,  G z <= h
# z = [a_0..a_{H-1}, s_1..s_H, (bands) xi_lo[0..H-1], xi_hi[0..H-1]], each block row-major in k.
# Row k of A_eq is s[k] - s_prev - B a[k] (rhs x[k], plus s_0 for k = 0), and every G row is one
# inequality g <= 0 written exactly as in the module Lagrangian, so Clarabel's duals (whose KKT
# condition is P z + q + A' y = 0) are nu and lam with the frozen signs.
# --------------------------------------------------------------------------------------------


def _build_qp(inst: Instance, s0: np.ndarray, x: np.ndarray, target: np.ndarray, p: dict) -> dict:
    H, rho, w, M, eps = p["H"], p["rho"], p["w"], p["M"], p["eps"]
    bands = p["mode"] == "bands"
    B = sp.csr_matrix(np.asarray(inst.B, dtype=float))
    Phi = sp.csr_matrix(np.asarray(inst.Phi, dtype=float))
    cap = np.asarray(inst.capacity, dtype=float)
    storage = np.asarray(inst.storage, dtype=float)
    n, m = B.shape
    R = Phi.shape[0]
    na, ns, nxi = H * m, H * n, (H * R if bands else 0)
    nz = na + ns + 2 * nxi
    sl_a, sl_s = slice(0, na), slice(na, na + ns)
    sl_xl, sl_xh = slice(na + ns, na + ns + nxi), slice(na + ns + nxi, nz)
    I_H = sp.identity(H, format="csr")

    # Objective.
    P_blocks = [2.0 * rho * sp.identity(na, format="csr")]
    q = np.zeros(nz)
    if np.ndim(w) and np.shape(w) != (R,):  # checked in both modes
        raise ValueError(f"cfg.band_width has {np.size(w)} entries, expected one per region ({R})")
    if bands:
        P_blocks.append(sp.csr_matrix((ns, ns)))
        P_blocks.append(2.0 * eps * sp.identity(2 * nxi, format="csr"))
        q[na + ns:] = M
    else:
        P_blocks.append(sp.kron(I_H, 2.0 * (Phi.T @ Phi), format="csr"))
        q[sl_s] = (-2.0 * (target @ Phi.toarray())).reshape(-1)
    kappa = p["kappa"]
    if kappa > 0:  # node buffer: + kappa ||s - fbuf storage||^2 per stage (the constant is left out of the QP)
        P_blocks[1] = P_blocks[1] + 2.0 * kappa * sp.identity(ns, format="csr")
        q[sl_s] += -2.0 * kappa * np.tile(p["fbuf"] * np.asarray(inst.storage, dtype=float), H)
    P = sp.block_diag(P_blocks, format="csc")

    # Dynamics.
    shift = sp.identity(H, format="csr") - sp.eye(H, k=-1, format="csr")
    A_eq = sp.hstack([sp.kron(I_H, -B), sp.kron(shift, sp.identity(n)),
                      sp.csr_matrix((ns, 2 * nxi))], format="csr")
    b_eq = x.reshape(-1).copy()
    b_eq[:n] += s0

    # Inequalities, one block per multiplier key.
    def rows(cols: dict, nrows: int):
        parts = []
        for sl in (sl_a, sl_s, sl_xl, sl_xh):
            size = sl.stop - sl.start
            parts.append(cols.get(sl.start, sp.csr_matrix((nrows, size))) if size else None)
        return sp.hstack([b for b in parts if b is not None], format="csr")

    I_a, I_s = sp.identity(na, format="csr"), sp.identity(ns, format="csr")
    blocks = [
        ("a_lo", rows({sl_a.start: -I_a}, na), np.zeros(na), (H, m)),
        ("a_hi", rows({sl_a.start: I_a}, na), np.tile(cap, H), (H, m)),
        ("s_lo", rows({sl_s.start: -I_s}, ns), np.zeros(ns), (H, n)),
        ("s_hi", rows({sl_s.start: I_s}, ns), np.tile(storage, H), (H, n)),
    ]
    if bands:
        I_x = sp.identity(nxi, format="csr")
        PhiH = sp.kron(I_H, Phi, format="csr")
        t = target.reshape(-1)
        w = np.broadcast_to(w, (H, R)).reshape(-1)
        blocks += [
            ("b_lo", rows({sl_s.start: -PhiH, sl_xl.start: -I_x}, nxi), w - t, (H, R)),
            ("b_hi", rows({sl_s.start: PhiH, sl_xh.start: -I_x}, nxi), t + w, (H, R)),
            ("xi_lo", rows({sl_xl.start: -I_x}, nxi), np.zeros(nxi), (H, R)),
            ("xi_hi", rows({sl_xh.start: -I_x}, nxi), np.zeros(nxi), (H, R)),
        ]
    G = sp.vstack([b[1] for b in blocks], format="csr")
    h = np.concatenate([b[2] for b in blocks])
    offsets, start = {}, 0
    for key, Gk, _, shape in blocks:
        offsets[key] = (slice(start, start + Gk.shape[0]), shape)
        start += Gk.shape[0]

    hard_rows = np.zeros(h.size)
    for key in _INEQ_KEYS_TRACKING:
        hard_rows[offsets[key][0]] = 1.0

    return dict(P=P, q=q, A_eq=A_eq, b_eq=b_eq, G=G, h=h, offsets=offsets, hard_rows=hard_rows,
                sl_a=sl_a, sl_s=sl_s, sl_xl=sl_xl, sl_xh=sl_xh, H=H, n=n, m=m, R=R, bands=bands)


def _clarabel_settings(tol: float, presolve: bool = True, equilibrate: bool = True):
    st = clarabel.DefaultSettings()
    st.verbose = False
    st.max_iter = 500
    st.tol_gap_abs = tol
    st.tol_gap_rel = tol
    st.tol_feas = tol
    st.tol_ktratio = min(1e-6, st.tol_ktratio)
    st.presolve_enable = presolve
    st.equilibrate_enable = equilibrate
    return st


def _run_clarabel(P, q, A, b, n_eq, n_ineq, settings):
    cones = []
    if n_eq:
        cones.append(clarabel.ZeroConeT(n_eq))
    if n_ineq:
        cones.append(clarabel.NonnegativeConeT(n_ineq))
    P_up = sp.triu(P, format="csc")
    solver = clarabel.DefaultSolver(P_up, q, sp.csc_matrix(A), b, cones, settings)
    sol = solver.solve()
    status = str(sol.status)
    return status, np.asarray(sol.x, dtype=float), np.asarray(sol.z, dtype=float)


def _solve_ipm(qp: dict):
    """Interior-point solve of the full QP. Returns (z, y) with y = [nu, lam], or (None, None)."""
    A = sp.vstack([qp["A_eq"], qp["G"]], format="csc")
    b = np.concatenate([qp["b_eq"], qp["h"]])
    n_eq, n_in = qp["A_eq"].shape[0], qp["G"].shape[0]
    attempts = [(1e-12, True, True), (1e-10, True, True), (1e-10, False, False), (1e-9, False, False)]
    fallback = None
    for tol, pre, eq in attempts:
        status, z, y = _run_clarabel(qp["P"], qp["q"], A, b, n_eq, n_in, _clarabel_settings(tol, pre, eq))
        if status.endswith("Solved") and not status.endswith("AlmostSolved"):
            return z, y
        if status.endswith("AlmostSolved") and fallback is None and np.all(np.isfinite(z)):
            fallback = (z, y)
    return fallback if fallback is not None else (None, None)


def _polish(qp: dict, z: np.ndarray, y: np.ndarray, accept) -> dict | None:
    """Active-set polish of an interior-point solution.

    Interior-point iterates stop at a distance of order sqrt(mu) from the boundary on degenerate
    constraints (active with a zero multiplier), and on ill-conditioned instances (small rho) that
    leaves the actions visibly off and such constraints flagged inactive. For a few guesses of the
    active set (strict complementarity, then slack thresholds), solve the equality-constrained QP
    exactly, recover the minimum-norm non-negative multipliers that certify it, and return the
    first candidate that ``accept`` approves. Returns None if no guess is certified.
    """
    G, h, b_eq = qp["G"], qp["h"], qp["b_eq"]
    n_eq = qp["A_eq"].shape[0]
    lam = y[n_eq:]
    slack = h - G @ z
    scale = 1.0 + max(float(np.max(np.abs(h), initial=0.0)), float(np.max(np.abs(b_eq), initial=0.0)))
    viol_tol = 1e-10 * scale
    # Strongly active: slack << lam; inactive: lam << slack; degenerate: both ~ sqrt(mu), with a
    # ratio set by the curvature. Sweep the ratio, then plain slack thresholds.
    guesses = [slack < c * lam for c in (1.0, 1e1, 1e2, 1e3, 1e4, 1e5)]
    guesses += [(slack < lam) | (slack <= tau * scale) for tau in (1e-8, 1e-6, 1e-4)]
    seen = []
    for act in guesses:
        if any(np.array_equal(act, prev) for prev in seen):
            continue
        seen.append(act)
        sol = None
        for _ in range(4):  # primal repair: add the constraints the equality QP violates
            sol = _solve_eqp(qp, act)
            if sol is None:
                break
            violated = G @ sol[0] - h > viol_tol
            if not violated.any():
                break
            act = act | violated
            sol = None
        if sol is None:
            continue
        zp, yp = sol
        lam_tol = 1e-12 * (1.0 + float(np.max(np.abs(yp), initial=0.0)))
        if np.any(yp[n_eq:][act] < -lam_tol):
            # Degenerate active set: the KKT solve picked multipliers of the wrong sign out of a
            # non-unique family. Look for non-negative ones certifying the same point.
            yp = _recover_duals(qp, zp, act)
            if yp is None:
                continue
        cand = _unpack(qp, zp, yp, active_set=act)
        if accept(cand):
            return cand
    return None


def _solve_eqp(qp: dict, act: np.ndarray):
    """Minimise the QP objective with the dynamics and the inequalities in ``act`` as equalities.

    Solves the KKT system [[P, C'], [C, 0]] [z; y] = [-q; d] by a regularised sparse LU with
    iterative refinement (a proximal-point iteration, so dependent but consistent rows are fine).
    Returns (z, y) with y = [nu, lam] (lam zero off ``act``), or None if the system is inconsistent.
    """
    idx = np.flatnonzero(act)
    C = sp.vstack([qp["A_eq"], qp["G"][idx]], format="csc")
    d = np.concatenate([qp["b_eq"], qp["h"][idx]])
    nz, nc = C.shape[1], C.shape[0]
    K = sp.bmat([[qp["P"], C.T], [C, None]], format="csc")
    delta = 1e-9
    reg = sp.diags(np.concatenate([np.full(nz, delta), np.full(nc, -delta)]), format="csc")
    try:
        lu = splu((K + reg).tocsc())
    except RuntimeError:
        return None
    rhs = np.concatenate([-qp["q"], d])
    sol = np.zeros(nz + nc)
    rscale = 1.0 + float(np.max(np.abs(rhs), initial=0.0))
    for _ in range(50):
        r = rhs - K @ sol
        if float(np.max(np.abs(r), initial=0.0)) <= 1e-14 * rscale:
            break
        sol = sol + lu.solve(r)
    if not np.all(np.isfinite(sol)):
        return None
    z = sol[:nz]
    if float(np.max(np.abs(C @ z - d), initial=0.0)) > 1e-11 * rscale:
        return None
    n_eq = qp["A_eq"].shape[0]
    lam = np.zeros(qp["G"].shape[0])
    lam[idx] = sol[nz + n_eq:]
    return z, np.concatenate([sol[nz:nz + n_eq], lam])


def _recover_duals(qp: dict, zp: np.ndarray, act: np.ndarray) -> np.ndarray | None:
    """Minimum-norm multipliers certifying ``zp``: lam >= 0 on ``act``, lam = 0 elsewhere, nu free,
    and stationarity  P zp + q + A_eq' nu + G' lam = 0.  Returns y = [nu, lam] or None."""
    idx = np.flatnonzero(act)
    n_eq, k = qp["A_eq"].shape[0], idx.size
    grad = qp["P"] @ zp + qp["q"]
    # Variables w = [nu, lam_act]; minimise 1/2 ||lam_act||^2.
    P = sp.block_diag([sp.csc_matrix((n_eq, n_eq)), sp.identity(k)], format="csc")
    A = sp.vstack([
        sp.hstack([qp["A_eq"].T, qp["G"][idx].T]),
        sp.hstack([sp.csr_matrix((k, n_eq)), -sp.identity(k)]),
    ], format="csc")
    b = np.concatenate([-grad, np.zeros(k)])
    settings = _clarabel_settings(1e-10, presolve=False)
    settings.max_iter = 100
    status, w, _ = _run_clarabel(P, np.zeros(n_eq + k), A, b, grad.size, k, settings)
    if not status.endswith("Solved") or not np.all(np.isfinite(w)):
        return None
    lam = np.zeros(qp["G"].shape[0])
    lam[idx] = w[n_eq:]
    return np.concatenate([w[:n_eq], lam])


def _unpack(qp: dict, z: np.ndarray, y: np.ndarray, active_set) -> dict:
    H, n, m, R = qp["H"], qp["n"], qp["m"], qp["R"]
    n_eq = qp["A_eq"].shape[0]
    out = {
        "a": z[qp["sl_a"]].reshape(H, m).copy(),
        "s": z[qp["sl_s"]].reshape(H, n).copy(),
        "xi_lo": z[qp["sl_xl"]].reshape(H, R).copy() if qp["bands"] else None,
        "xi_hi": z[qp["sl_xh"]].reshape(H, R).copy() if qp["bands"] else None,
    }
    mult = {"nu": y[:n_eq].reshape(H, n).copy()}
    lam = y[n_eq:]
    for key, (sl, shape) in qp["offsets"].items():
        mult[key] = np.maximum(lam[sl], 0.0).reshape(shape)
    out["mult"] = mult
    if active_set is not None:
        # Put variables on a bound row the polish enforced as an equality exactly on it: a "lo" row
        # reads -v <= h (so v = -h), a "hi" row reads v <= h (so v = h).
        for key, (var, side) in _VAR_BOUNDS.items():
            if key not in qp["offsets"]:
                continue
            sl, shape = qp["offsets"][key]
            mask = active_set[sl].reshape(shape)
            bound = qp["h"][sl].reshape(shape)
            out[var][mask] = -bound[mask] if side == "lo" else bound[mask]
    return out


# --------------------------------------------------------------------------------------------
# Objective, active set and certificate, computed from the primal point and multipliers only
# --------------------------------------------------------------------------------------------


def _evaluate(inst: Instance, s0: np.ndarray, x: np.ndarray, target: np.ndarray, p: dict, sol: dict) -> dict:
    B = np.asarray(inst.B, dtype=float)
    Phi = np.asarray(inst.Phi, dtype=float)
    cap = np.asarray(inst.capacity, dtype=float)
    storage = np.asarray(inst.storage, dtype=float)
    rho, w, M, eps = p["rho"], p["w"], p["M"], p["eps"]
    bands = p["mode"] == "bands"
    a, s, mu = sol["a"], sol["s"], sol["mult"]
    nu = mu["nu"]
    Phis = s @ Phi.T  # (H, R)

    if bands:
        xl, xh = sol["xi_lo"], sol["xi_hi"]
        objective = float(rho * np.sum(a * a) + M * np.sum(xl + xh) + eps * (np.sum(xl * xl) + np.sum(xh * xh)))
    else:
        dev = Phis - target
        objective = float(np.sum(dev * dev) + rho * np.sum(a * a))
    kappa = p["kappa"]
    if kappa > 0:
        sdev = s - p["fbuf"] * storage[None, :]
        objective += float(kappa * np.sum(sdev * sdev))

    s_prev = np.vstack([s0[None, :], s[:-1]])
    dyn = s - s_prev - a @ B.T - x

    slacks = {"a_lo": a, "a_hi": cap[None, :] - a, "s_lo": s, "s_hi": storage[None, :] - s}
    if bands:
        slacks.update({"b_lo": Phis - target + w + xl, "b_hi": target + w + xh - Phis,
                       "xi_lo": xl, "xi_hi": xh})

    # Gradient of the Lagrangian.
    g_a = 2.0 * rho * a - nu @ B - mu["a_lo"] + mu["a_hi"]
    nu_next = np.vstack([nu[1:], np.zeros((1, nu.shape[1]))])
    g_s = nu - nu_next - mu["s_lo"] + mu["s_hi"]
    grads = [g_a]
    if bands:
        g_s = g_s + (mu["b_hi"] - mu["b_lo"]) @ Phi
        grads.append(M + 2.0 * eps * xl - mu["b_lo"] - mu["xi_lo"])
        grads.append(M + 2.0 * eps * xh - mu["b_hi"] - mu["xi_hi"])
    else:
        g_s = g_s + 2.0 * (Phis - target) @ Phi
    if kappa > 0:
        g_s = g_s + 2.0 * kappa * sdev
    grads.append(g_s)

    primal = float(np.max(np.abs(dyn), initial=0.0))
    complementarity = 0.0
    dual_feas = None
    active = {}
    for key, sl in slacks.items():
        primal = max(primal, float(np.max(-sl, initial=0.0)))
        lam = mu[key]
        complementarity += float(np.sum(lam * sl))
        lo = float(np.min(lam)) if lam.size else None
        if lo is not None:
            dual_feas = lo if dual_feas is None else min(dual_feas, lo)
        active[key] = sl <= ACTIVE_TOL
    stationarity = max(float(np.max(np.abs(g), initial=0.0)) for g in grads)
    dual_value = objective - complementarity
    certificate = {
        "primal_residual": primal,
        "stationarity_residual": stationarity,
        "dual_feasibility": 0.0 if dual_feas is None else dual_feas,
        "complementarity": complementarity,
        "dual_value": dual_value,
        "gap": objective - dual_value,
    }
    max_mult = max(float(np.max(np.abs(v), initial=0.0)) for v in mu.values())
    return {"objective": objective, "active": active, "certificate": certificate, "max_mult": max_mult}


def _certificate_ok(ev: dict) -> bool:
    """Gate for accepting a polished point: the docstring bounds with a 1000x margin."""
    c = ev["certificate"]
    f = 1e-3
    return (
        c["primal_residual"] < 1e-6 * f
        and c["stationarity_residual"] < 1e-6 * f * (1.0 + ev["max_mult"])
        and c["dual_feasibility"] > -1e-8 * f
        and abs(c["gap"]) <= 1e-7 * f * (1.0 + abs(ev["objective"]))
    )
