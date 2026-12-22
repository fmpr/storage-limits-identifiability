"""Recover the nearest compatible non-negative plan from one logged action and a given active set.

Setting. One logged executor call: level ``s``, forecast ``x_forecast`` and the observed first action
``a_obs = a*_0(u_true)`` (``execute``, either mode). The plan ``u_true`` is hidden. Many plans can
reproduce ``a_obs``. The recovery returns the member of that class closest to a
prior plan ``u_prior``, inside one critical region:

    minimise    1/2 ||u - u_prior||^2                      (Frobenius norm over the (n_blocks, n_regions) plan)
    over        the plan u and the executor's primal and dual variables (z, nu, lam)
    subject to  u >= 0  (entrywise);
                (z, nu, lam) satisfy the KKT conditions of the executor QP at plan u, with the active set
                fixed to ``active``:
                  - stationarity of the executor's Lagrangian (executor module docstring) in every decision
                    variable;
                  - the dynamics;
                  - every inequality marked active holds with equality and has multiplier >= 0;
                  - every inequality marked inactive holds (g <= 0) and has multiplier = 0;
                a_0 = a_obs (the first action of z).

``active`` has the keys and shapes of ``ExecResult.active`` for the given mode. In the benchmark it is the
active set of the true solution (oracle-assisted). It is not observable from the action alone: the tail of
the horizon is hidden.

Why this is the right local problem. With the active set fixed, the KKT conditions are linear in
(u, z, nu, lam). In tracking mode u enters stationarity linearly; in bands mode it enters the band
constraints' right-hand sides linearly. So the feasible set is a polyhedron (the closure of the critical
region of ``active``, intersected with the observation a_0 = a_obs and u >= 0). The objective is strictly
convex in u, so the optimal plan u_hat is unique whenever the problem is feasible. KKT conditions are
sufficient for the convex executor QP, so ``execute(inst, s, x_forecast, u_hat, cfg)`` returns the z of the
solution, and its first action is a_obs. That holds on the region's boundary too.

What the answer means. The executed action identifies the plan only up to its class; the prior
selects the representative and does not improve structural identifiability. Claims about u_true below assume
u_true >= 0 and that u_true is feasible for this problem with the given mask (in the benchmark, fixtures are
certified so). Then: ||u_hat - u_prior|| <= ||u_true - u_prior||; and if identify reports status "ok" at u_true
with rank_m == d_u, u_true is the only plan in the closed compatible region that reproduces a_obs, so
u_hat == u_true. Scope: this is the nearest representative *within the region of the given mask*, with
horizon-wide information supplied by the oracle. It is not action-only recovery and not the globally
nearest representative across regions.

Precision checks. Tested domain: rho, slack_quad >= 1e-3, instance data O(1)-O(10) from generate_instance,
both modes, horizon >= 1.
  * u_hat matches a certified (polished) solution of the problem above to within 1e-5 * (1 + max |u_hat|),
    entrywise; u_hat >= -1e-5 * (1 + max |u_hat|). Note that a constraint can be active with a zero
    multiplier (e.g. u >= 0 when the prior already sits on it): an interior-point solve stops ~sqrt(mu)
    short of such a constraint, so solve to tight tolerance or polish.
  * ``fit_residual`` <= 1e-5 * (1 + max |a_obs|); ``distance`` <= ||u_true - u_prior|| + 1e-5 * (1 + max |u_true|).
  * status "infeasible" exactly when the problem has no feasible point (e.g. an active set inconsistent
    with a_obs). Tested only on clear cases: a certified feasible problem, or an active set that
    contradicts a_obs by >= 1e-3. Note that the mask is a numerical snapshot: an inactive row may become
    tight (g = 0 is allowed), but an active row is held at equality exactly.

Validation (ValueError): ``a_obs`` not finite real of shape (n_actions,); ``u_prior`` not finite real of shape
(n_blocks, n_regions); ``active`` with a missing or extra key for the mode, or a mask of the wrong shape or
non-bool dtype; any input or config ``execute`` would reject; the executor horizon infeasible at
(s, x_forecast) (a physical infeasibility, distinct from status "infeasible" of the inverse problem).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.linalg import lu_factor, lu_solve, svd
from scipy.optimize import linprog, lsq_linear

from rhplan.executor import (ExecResult, ExecutorConfig, _build_qp, _clarabel_settings, _recover_duals, _run_clarabel,
                          _validate_config, execute, expand_plan)
from rhplan.identify import IdentReport, _linear_system, _slacks, identify
from rhplan.instance import Instance

CONSISTENCY_TOL = 1e-6  # scaled; an equality on u inconsistent by less than this is round-off, not a contradiction
RANK_TOL = 1e-9  # relative singular-value cutoff for the rank of constraint matrices (as in the identification LICQ test)


@dataclass
class RecoveryResult:
    status: str  # "optimal" or "infeasible"
    u: np.ndarray | None  # (n_blocks, n_regions) the recovered plan u_hat; None if infeasible
    distance: float | None  # ||u_hat - u_prior|| (Frobenius); None if infeasible
    fit_residual: float | None  # max |first action of execute(u_hat) - a_obs|; None if infeasible
    region_margin: float | None
    """Diagnostic. With the SUPPLIED mask ``active``: the minimum over (the executor's multipliers
    exec_result.multipliers[key] at rows the mask marks active) and (the M2 slacks -g, recomputed from
    exec_result's primal point, at rows the mask marks inactive), over every inequality key (not "nu", not
    the u >= 0 bounds). +inf if there are no inequalities. At a regular point (LICQ) a value ~0 means u_hat
    lies on the region's boundary; under LICQ failure the multipliers are not unique and the value only
    describes the returned dual solution. None if infeasible."""
    exec_result: ExecResult | None  # execute(inst, s, x_forecast, u_hat, cfg); None if infeasible
    ident: IdentReport | None  # rhplan.identify.identify at u_hat (may be "degenerate", e.g. on the boundary:
    # the status stays "optimal" and the report has J = None, ranks -1); None if infeasible


def recover_plan(inst: Instance, s: np.ndarray, x_forecast: np.ndarray, a_obs: np.ndarray, cfg: ExecutorConfig,
                 active: dict, u_prior: np.ndarray) -> RecoveryResult:
    """Solve the recovery problem of the module docstring. Validation as in the module docstring.
    Do not modify the inputs. Deterministic.
    """
    p = _validate_config(cfg)
    if p["kappa"] != 0:
        raise NotImplementedError("recover: the node-buffer term (cfg.node_buffer > 0) is not supported")
    H, R, m = p["H"], int(inst.n_regions), int(inst.n_actions)
    n_blocks = int(cfg.n_blocks)
    a_obs = _real_array("a_obs", a_obs, (m,))
    u_prior = _real_array("u_prior", u_prior, (n_blocks, R))
    # Every input check of the executor (s, x_forecast, cfg, instance shapes) and the physical feasibility of the
    # horizon, which does not depend on the plan.
    base = execute(inst, s, x_forecast, u_prior, cfg)
    if base.status != "optimal":
        raise ValueError("the executor horizon is infeasible at (s, x_forecast)")
    shapes = {key: np.shape(val) for key, val in base.active.items()}
    mask = _validate_mask(active, shapes)

    s0 = np.array(s, dtype=float)
    x = np.array(x_forecast, dtype=float)
    out = _build_outer(inst, s0, x, a_obs, p, mask, u_prior)
    w = None if out is None else _solve_outer(out)
    if w is None:
        return RecoveryResult(status="infeasible", u=None, distance=None, fit_residual=None, region_margin=None,
                              exec_result=None, ident=None)

    d = out["d_u"]
    u_hat = np.maximum(w[:d], 0.0).reshape(n_blocks, R)
    ident = identify(inst, s0, x, u_hat, cfg)
    res = ident.result
    fit = float(np.max(np.abs(np.asarray(res.a[0], dtype=float) - a_obs), initial=0.0))
    slk = _slacks(inst, p, expand_plan(u_hat, cfg, R), res)
    margin = math.inf
    for key, msk in mask.items():
        vals = np.concatenate([np.asarray(res.multipliers[key], dtype=float)[msk], slk[key][~msk]])
        if vals.size:
            margin = min(margin, float(np.min(vals)))
    return RecoveryResult(status="optimal", u=u_hat, distance=float(np.linalg.norm(u_hat - u_prior)),
                          fit_residual=fit, region_margin=margin, exec_result=res, ident=ident)


def class_distance_bound(inst: Instance, s: np.ndarray, x_forecast: np.ndarray, u_true: np.ndarray,
                         cfg: ExecutorConfig, u_prior: np.ndarray) -> RecoveryResult:
    """Oracle convenience for experiments: run ``recover_plan`` with a_obs and active taken from
    execute(inst, s, x_forecast, u_true, cfg). Raise ValueError if that call is not "optimal". The mask is
    the executor's numerical snapshot, so a row that is near-active but not exactly tight can make the
    inverse problem infeasible; that is returned as status "infeasible", not raised."""
    res = execute(inst, s, x_forecast, u_true, cfg)
    if res.status != "optimal":
        raise ValueError(f"executor result at u_true is {res.status!r}, not 'optimal'")
    return recover_plan(inst, s, x_forecast, np.array(res.a[0], dtype=float), cfg, res.active, u_prior)


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------


def _real_array(name: str, value, shape: tuple) -> np.ndarray:
    try:
        arr = np.asarray(value)
    except Exception as exc:  # noqa: BLE001 - anything that is not an array is invalid input
        raise ValueError(f"{name} must be a real array") from exc
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real numeric array, got dtype {arr.dtype}")
    if arr.shape != shape:
        raise ValueError(f"{name} has shape {arr.shape}, expected {shape}")
    arr = np.array(arr, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _validate_mask(active, shapes: dict) -> dict:
    if not isinstance(active, dict):
        raise ValueError(f"active must be a dict, got {type(active).__name__}")
    if set(active) != set(shapes):
        raise ValueError(f"active has keys {sorted(map(str, active))}, expected {sorted(shapes)}")
    out = {}
    for key, shape in shapes.items():
        arr = np.asarray(active[key])
        if arr.dtype != np.bool_:
            raise ValueError(f"active[{key!r}] must have bool dtype, got {arr.dtype}")
        if arr.shape != shape:
            raise ValueError(f"active[{key!r}] has shape {arr.shape}, expected {shape}")
        out[key] = np.array(arr, dtype=bool)
    return out


# --------------------------------------------------------------------------------------------
# Reduction to a small QP in the plan.
#
# With the active set A fixed, the KKT conditions of the executor are the linear system of the equality-constrained
# QP  min 1/2 z'Pz + q(u)'z  s.t.  C z = d(u),  C = [A_eq; G_A],  d(u) = [b_eq; h0_A + dh_A u],
# with q(u) = q0 + dq u (tracking) and h(u) = h0 + dh u (bands). Write C = U S V' (SVD, numerical rank r),
# C_r = U_r' C (full row rank). P is positive definite on null(C) (the dynamics fix the levels from the
# actions; rho > 0 on the actions and eps > 0 on the slacks), so
#   [[P, C_r'], [C_r, 0]] [z; y_r] = [-q(u); U_r' d(u)]
# has a unique solution, affine in u: z(u) = z0 + Zu u, y_r(u) = y0 + Yu u. The KKT system is solvable iff
# U_0' d(u) = 0 (consistency of dependent active rows), and the full multiplier set is
# y = U_r y_r(u) + U_0 t, t free (non-unique exactly when LICQ fails). So the inverse problem is, in w = (u, t):
#   min 1/2 ||u - u_prior||^2
#   s.t.  Zu[a_0] u = a_obs - z0[a_0],   U_0' D u = -U_0' d0                 (equalities on u)
#         G_I z(u) <= h_I(u)                                                (inactive rows hold)
#         lam_A = [U_r y_r(u) + U_0 t]_ineq >= 0,   u >= 0.
# A dependent equality row on u (zero gradient, e.g. an action pinned at a bound by an active row) is
# checked for consistency with tolerance CONSISTENCY_TOL and dropped: the mask is a numerical snapshot, so
# a pinned row can disagree with a_obs by round-off. A larger inconsistency makes the problem infeasible.
# --------------------------------------------------------------------------------------------


def _build_outer(inst: Instance, s0: np.ndarray, x: np.ndarray, a_obs: np.ndarray, p: dict, mask: dict,
                 u_prior: np.ndarray) -> dict | None:
    H, R = p["H"], int(inst.n_regions)
    qp = _build_qp(inst, s0, x, np.zeros((H, R)), p)  # data at target = 0: q0, h0, b_eq
    lin = _linear_system(inst, p, np.zeros((H, R)))  # dense P, A_eq, G (same rows) and dq, dh
    P, A_eq, G, dq, dh = lin["P"], lin["A_eq"], lin["G"], lin["dq"], lin["dh"]
    q0, h0, b_eq = np.asarray(qp["q"]), np.asarray(qp["h"]), np.asarray(qp["b_eq"])
    N, d, m, ne = lin["N"], lin["d_u"], int(inst.n_actions), A_eq.shape[0]

    act = np.zeros(G.shape[0], dtype=bool)
    for key, (sl, _) in lin["offsets"].items():
        act[sl] = mask[key].reshape(-1)
    ia, ii = np.flatnonzero(act), np.flatnonzero(~act)
    k = ia.size

    C = np.vstack([A_eq, G[ia]])
    d0 = np.concatenate([b_eq, h0[ia]])
    D = np.vstack([np.zeros((ne, d)), dh[ia]])
    U, sv, _ = svd(C, full_matrices=True)
    r = int(np.count_nonzero(sv > RANK_TOL * max(1.0, float(sv[0]) if sv.size else 0.0)))
    U_r, U_0 = U[:, :r], U[:, r:]
    C_r = U_r.T @ C
    K = np.zeros((N + r, N + r))
    K[:N, :N] = P
    K[:N, N:] = C_r.T
    K[N:, :N] = C_r
    rhs = np.zeros((N + r, 1 + d))
    rhs[:N, 0], rhs[:N, 1:] = -q0, -dq
    rhs[N:, 0], rhs[N:, 1:] = U_r.T @ d0, U_r.T @ D
    sol = _solve_refined(K, rhs)
    z0, Zu = sol[:N, 0], sol[:N, 1:]
    y0, Yu = sol[N:, 0], sol[N:, 1:]

    # Equalities on u: observation, then consistency of dependent active rows.
    E = np.vstack([Zu[:m], U_0.T @ D])
    e = np.concatenate([a_obs - z0[:m], -U_0.T @ d0])
    escale = 1.0 + max(float(np.max(np.abs(a_obs), initial=0.0)), float(np.max(np.abs(d0), initial=0.0)))
    if E.shape[0]:
        UE, sE, VEt = svd(E, full_matrices=True)
        rE = int(np.count_nonzero(sE > RANK_TOL * max(1.0, float(sE[0]) if sE.size else 0.0)))
        resid = UE[:, rE:].T @ e  # the part of e no plan can produce
        if resid.size and float(np.max(np.abs(resid))) > CONSISTENCY_TOL * escale:
            return None
        E_r = sE[:rE, None] * VEt[:rE]
        e_r = UE[:, :rE].T @ e
    else:
        E_r, e_r = np.zeros((0, d)), np.zeros(0)

    # Inequalities in w = (u, t).
    nt = U_0.shape[1]
    Lr, L0 = U_r[ne:], U_0[ne:]  # multiplier rows of the active inequalities
    G_I = G[ii]
    rows_I = np.hstack([G_I @ Zu - dh[ii], np.zeros((ii.size, nt))])
    rhs_I = h0[ii] - G_I @ z0
    rows_L = np.hstack([-Lr @ Yu, -L0])
    rhs_L = Lr @ y0
    rows_U = np.hstack([-np.eye(d), np.zeros((d, nt))])
    G_out = np.vstack([rows_I, rows_L, rows_U])
    h_out = np.concatenate([rhs_I, rhs_L, np.zeros(d)])
    # Coefficients come out of LU solves, so structural zeros carry round-off. Zero entries at round-off
    # level; a row with no gradient left is a constant condition 0 <= h: drop it if it holds to tolerance,
    # else the problem is infeasible (a solver would otherwise chase a +-1e-15 right-hand side).
    hscale = 1.0 + float(np.max(np.abs(h_out), initial=0.0))
    G_out[np.abs(G_out) <= 1e-13 * (1.0 + float(np.max(np.abs(G_out), initial=0.0)))] = 0.0
    empty = ~np.any(G_out, axis=1)
    if np.any(h_out[empty] < -CONSISTENCY_TOL * hscale):
        return None
    G_out, h_out = G_out[~empty], h_out[~empty]
    A_out = np.hstack([E_r, np.zeros((E_r.shape[0], nt))])
    nw = d + nt
    P_out = sp.block_diag([sp.identity(d), sp.csc_matrix((nt, nt))], format="csc")
    q_out = np.zeros(nw)
    q_out[:d] = -u_prior.reshape(-1)
    return dict(P=P_out, q=q_out, A_eq=sp.csr_matrix(A_out), b_eq=e_r, G=sp.csr_matrix(G_out), h=h_out, d_u=d,
                n_t=nt, n_ineq_I=ii.size, n_act=k, u_prior=u_prior.reshape(-1).copy())


def _solve_refined(K: np.ndarray, rhs: np.ndarray, steps: int = 4) -> np.ndarray:
    lu = lu_factor(K)
    X = lu_solve(lu, rhs)
    for _ in range(steps):
        res = rhs - K @ X
        if not np.any(res):
            break
        X = X + lu_solve(lu, res)
    if not np.all(np.isfinite(X)):
        raise RuntimeError("fixed-active-set KKT system could not be solved")
    return X


def _objective(out: dict, w: np.ndarray) -> float:
    r = w[:out["d_u"]] - out["u_prior"]
    return 0.5 * float(r @ r)


def _scale(out: dict) -> float:
    return 1.0 + max(float(np.max(np.abs(out["b_eq"]), initial=0.0)), float(np.max(np.abs(out["h"]), initial=0.0)),
                     float(np.max(np.abs(out["q"]), initial=0.0)))


def _solve_outer(out: dict) -> np.ndarray | None:
    """Interior-point solve of the reduced QP, then an active-set polish. None iff infeasible."""
    A = sp.vstack([out["A_eq"], out["G"]], format="csc")
    b = np.concatenate([out["b_eq"], out["h"]])
    n_eq, n_in = out["A_eq"].shape[0], out["G"].shape[0]
    scale = _scale(out)
    d, nw = out["d_u"], out["P"].shape[0]
    # t (the multiplier null-space coordinates) does not enter the objective; a tiny proximal term keeps the
    # interior-point iterates bounded. It only guides the active-set guess: the polish is exact.
    P_reg = out["P"] + sp.diags(np.concatenate([np.zeros(d), np.full(nw - d, 1e-10)]), format="csc")
    w = y = None
    infeasible = False
    # Infeasibility is declared only if no setting solves the problem: presolve/equilibration can report a
    # feasible but degenerate problem (a lower-dimensional feasible set) as infeasible.
    for tol, pre, eq in [(1e-12, True, True), (1e-12, False, False), (1e-10, True, True), (1e-10, False, False),
                         (1e-9, False, True)]:
        st = _clarabel_settings(tol, pre, eq)
        st.max_iter = 1000
        status, wz, yz = _run_clarabel(P_reg, out["q"], A, b, n_eq, n_in, st)
        if status.endswith("Solved") and np.all(np.isfinite(wz)):
            w, y = wz, yz
            if not status.endswith("AlmostSolved"):
                break
        elif "PrimalInfeasible" in status:
            infeasible = True
    if w is None:
        if infeasible:
            return None
        raise RuntimeError("recovery QP could not be solved")

    polished = _polish(out, w, y, scale, certified_only=True)
    if polished is not None:
        return polished
    # No certified guess: an active-set QP solve (HiGHS) of the same small problem, accepted if certified.
    alt = _highs_qp(out)
    if alt is not None and _certified(out, alt, scale):
        return alt
    polished = _polish(out, w, y, scale)
    if polished is not None:
        return polished
    viol = max(float(np.max(np.abs(out["A_eq"] @ w - out["b_eq"]), initial=0.0)),
               float(np.max(out["G"] @ w - out["h"], initial=0.0)))
    if viol > 1e-6 * scale:
        return None
    return w


def _polish(out: dict, w: np.ndarray, y: np.ndarray, scale: float, certified_only: bool = False) -> np.ndarray | None:
    """Active-set polish of the interior-point point.

    For guesses of the active inequalities, solve the equality-constrained QP exactly, repairing primal
    violations by adding the violated rows. A guess is accepted when its point is feasible and certified
    optimal by non-negative multipliers (the problem is convex, so a KKT point is optimal and its u is the
    unique optimum). If no guess is certified, return the feasible candidate of lowest objective provided it
    is no worse than the interior-point point; else None.
    """
    G, h = out["G"], out["h"]
    n_eq = out["A_eq"].shape[0]
    lam = np.maximum(y[n_eq:], 0.0)
    slack = h - G @ w
    viol_tol = 1e-10 * scale
    f_ipm = _objective(out, w)
    guesses = [slack < c * lam for c in (1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e-1, 1e-2)]
    guesses += [(slack < lam) | (slack <= tau * scale) for tau in (1e-10, 1e-8, 1e-6, 1e-4)]
    seen, best = [], None
    for act in guesses:
        if any(np.array_equal(act, prev) for prev in seen):
            continue
        seen.append(act)
        wp = None
        for _ in range(8):  # primal repair: add the inequalities the equality QP violates
            sol = _solve_eqp_dense(out, act, scale)
            if sol is None:
                break
            violated = G @ sol[0] - h > viol_tol
            if not violated.any():
                wp = sol[0]
                break
            fixed_t = _repair_t(out, sol[0], viol_tol)  # t is not unique: another t may fit this u
            if fixed_t is not None:
                wp = fixed_t
                break
            act = act | violated
        if wp is None:
            continue
        if _certified(out, wp, scale):
            return wp
        f = _objective(out, wp)
        if best is None or f < best[0]:
            best = (f, wp)
    if not certified_only and best is not None and best[0] <= f_ipm + 1e-12 * (1.0 + f_ipm):
        return best[1]
    return None


def _highs_qp(out: dict) -> np.ndarray | None:
    """Solve the reduced QP with HiGHS (active-set QP). Returns w or None."""
    try:
        import highspy
    except ImportError:  # pragma: no cover - HiGHS ships with the environment
        return None
    nw = out["P"].shape[0]
    Aall = sp.vstack([out["A_eq"], out["G"]], format="csc")
    inf = highspy.kHighsInf
    hs = highspy.Highs()
    hs.setOptionValue("output_flag", False)
    hs.setOptionValue("primal_feasibility_tolerance", 1e-10)
    hs.setOptionValue("dual_feasibility_tolerance", 1e-10)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = nw, Aall.shape[0]
    lp.col_cost_ = out["q"]
    lp.col_lower_, lp.col_upper_ = np.full(nw, -inf), np.full(nw, inf)
    lp.row_lower_ = np.concatenate([out["b_eq"], np.full(out["G"].shape[0], -inf)])
    lp.row_upper_ = np.concatenate([out["b_eq"], out["h"]])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = Aall.indptr, Aall.indices, Aall.data
    model = highspy.HighsModel()
    model.lp_ = lp
    Pl = sp.tril(out["P"], format="csc")
    model.hessian_.dim_ = nw
    model.hessian_.format_ = highspy.HessianFormat.kTriangular
    model.hessian_.start_, model.hessian_.index_, model.hessian_.value_ = Pl.indptr, Pl.indices, Pl.data
    try:
        hs.passModel(model)
        hs.run()
        if hs.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            return None
        w = np.array(hs.getSolution().col_value, dtype=float)
    except Exception:  # noqa: BLE001 - a failed fallback is not an error
        return None
    return w if w.shape == (nw,) and np.all(np.isfinite(w)) else None


def _repair_t(out: dict, w: np.ndarray, viol_tol: float) -> np.ndarray | None:
    """Keep u of ``w`` and look for multiplier coordinates t with every inequality satisfied (LP feasibility,
    HiGHS). Returns the repaired w, or None."""
    d, nt = out["d_u"], out["n_t"]
    if nt == 0:
        return None
    G = out["G"].tocsc()
    Gt, Gu = G[:, d:], G[:, :d]
    rhs = out["h"] - Gu @ w[:d]
    rows = np.flatnonzero(np.diff(Gt.tocsr().indptr) > 0)
    if np.any(rhs[np.setdiff1d(np.arange(rhs.size), rows)] < -viol_tol):
        return None  # a violated row that t cannot move
    lp = linprog(np.zeros(nt), A_ub=Gt[rows], b_ub=rhs[rows] - 0.5 * viol_tol, bounds=(None, None), method="highs",
                 options={"primal_feasibility_tolerance": 1e-10})
    if lp.status != 0 or lp.x is None:
        return None
    w2 = np.array(w, copy=True)
    w2[d:] = lp.x
    if float(np.max(G @ w2 - out["h"], initial=0.0)) > viol_tol:
        return None
    return w2


def _solve_eqp_dense(out: dict, act: np.ndarray, scale: float):
    """Minimise the reduced objective with the equalities and the inequalities in ``act`` held as equalities.

    Dense: SVD of the constraint matrix, a consistency check of the dependent rows (to 1e-9 * scale, so
    rows that agree up to round-off are accepted), then the KKT system with the full-row-rank part, solved by
    least squares (t may be non-unique; u is not). Returns (w, y) with y = [y_eq, lam] (lam zero off
    ``act``) in the sign convention P w + q + A_eq' y_eq + G' lam = 0, or None if inconsistent.
    """
    idx = np.flatnonzero(act)
    A = out["A_eq"].toarray()
    C = np.vstack([A, out["G"][idx].toarray()])
    dvec = np.concatenate([out["b_eq"], out["h"][idx]])
    nw, n_eq = A.shape[1], A.shape[0]
    P = out["P"].toarray()
    if C.shape[0]:
        U, sv, _ = svd(C, full_matrices=True)
        r = int(np.count_nonzero(sv > RANK_TOL * max(1.0, float(sv[0]) if sv.size else 0.0)))
        if r < C.shape[0] and float(np.max(np.abs(U[:, r:].T @ dvec))) > 1e-9 * scale:
            return None
        U_r = U[:, :r]
    else:
        U_r = np.zeros((0, 0))
        r = 0
    C_r = U_r.T @ C if r else np.zeros((0, nw))
    K = np.zeros((nw + r, nw + r))
    K[:nw, :nw] = P
    K[:nw, nw:] = C_r.T
    K[nw:, :nw] = C_r
    rhs = np.concatenate([-out["q"], U_r.T @ dvec if r else np.zeros(0)])
    sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
    for _ in range(2):
        sol = sol + np.linalg.lstsq(K, rhs - K @ sol, rcond=None)[0]
    if not np.all(np.isfinite(sol)) or float(np.max(np.abs(K @ sol - rhs), initial=0.0)) > 1e-9 * scale:
        return None
    w = sol[:nw]
    yc = U_r @ sol[nw:] if r else np.zeros(C.shape[0])
    lam = np.zeros(out["G"].shape[0])
    lam[idx] = yc[n_eq:]
    return w, np.concatenate([yc[:n_eq], lam])


def _certified(out: dict, wp: np.ndarray, scale: float) -> bool:
    """True iff ``wp`` is feasible and non-negative multipliers on its tight rows certify it as a KKT point."""
    G, h, A, b = out["G"], out["h"], out["A_eq"], out["b_eq"]
    slack = h - G @ wp
    if (float(np.max(np.abs(A @ wp - b), initial=0.0)) > 1e-9 * scale
            or float(np.min(slack, initial=0.0)) < -1e-9 * scale):
        return False
    tight = slack <= 1e-9 * scale
    n_eq = A.shape[0]
    grad0 = out["P"] @ wp + out["q"]

    def ok(yv):
        if yv is None or not np.all(np.isfinite(yv)):
            return False
        grad = grad0 + A.T @ yv[:n_eq] + G.T @ yv[n_eq:]
        ymax = 1.0 + float(np.max(np.abs(yv), initial=0.0))
        return (float(np.max(np.abs(grad), initial=0.0)) <= 1e-8 * ymax
                and float(np.min(yv[n_eq:], initial=0.0)) >= -1e-10 * ymax)

    if ok(_recover_duals(out, wp, tight)):
        return True
    # Fallback (Clarabel can stall on a rank-deficient dual system): bounded least squares
    # min || A' y_eq + G_T' y_T + grad || with y_T >= 0, then the same acceptance test.
    idx = np.flatnonzero(tight)
    M = sp.hstack([A.T, G[idx].T], format="csr").toarray()
    if M.shape[1] == 0:
        return float(np.max(np.abs(grad0), initial=0.0)) <= 1e-8
    lb = np.concatenate([np.full(n_eq, -np.inf), np.zeros(idx.size)])
    try:
        sol = lsq_linear(M, -grad0, bounds=(lb, np.full(lb.size, np.inf)), method="bvls", tol=1e-14,
                         lsq_solver="exact")
    except (ValueError, np.linalg.LinAlgError):
        return False
    yv = np.zeros(n_eq + G.shape[0])
    yv[:n_eq] = sol.x[:n_eq]
    yv[n_eq + idx] = np.maximum(sol.x[n_eq:], 0.0)
    return ok(yv)
