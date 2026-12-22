"""Compute the local sensitivity of the executed action to the plan and the directions it identifies.

Setting for one executor call. Fix the instance, the current level ``s`` and the forecast ``x``. The plan
``u`` (shape (n_blocks, n_regions)) is flattened row-major into a vector of length ``d_u = n_blocks *
n_regions``: entry ``b * n_regions + r`` is block b, region r. The executor returns the block solution
``z*(u) = (a, s_pred, [xi_lo, xi_hi])``; the logged observation is the first action

    m(u) = a*_0(u)        (length n_actions)

The observable part of the plan is determined by the sensitivity of m at u.

Decision vector and constraints (used for N and r)
---------------------------------------------------------
z stacks, in order: a[0..H-1] (each n_actions), s_pred[0..H-1] (each n_nodes), and in bands mode
xi_lo[0..H-1], xi_hi[0..H-1] (each n_regions).  N = len(z).
Equality rows: the H * n_nodes dynamics rows of the executor.  Active inequality rows: every inequality whose
``res.active`` flag is True (executor keys and sign conventions).  G_bar stacks the equality-row gradients and the
active-inequality gradients with respect to z;  r = numerical rank of G_bar.

Sensitivity. On a neighbourhood where the active set is constant, z*(u) solves the equality-
constrained QP "objective of the executor, subject to the dynamics and the active inequalities held with equality".
Its derivative J_z = dz*/du (N x d_u) solves the linear KKT system of that QP. J_m = the rows of J_z for
a[0] (n_actions x d_u). In tracking mode u enters only the objective; in bands mode u enters only the
right-hand sides of the band constraints.

Status. A point is "degenerate" (and no identification claim is graded there) if any of:
  * LICQ fails: rank(G_bar) < number of rows of G_bar  (rank via SVD, threshold 1e-9 * max(1, sigma_max));
  * strict complementarity fails: some active inequality has multiplier < LAMBDA_MIN;
  * a near-active inequality: some inactive inequality has slack < SLACK_MIN.
Otherwise "ok". The executor result must be "optimal"; else raise ValueError.
At a "degenerate" point the derivative may not exist: J_m, J_z and kernel_m are None and rank_m = rank_z = -1.

Ranks and kernels are NUMERICAL
-------------------------------
One cutoff for both matrices: c = RANK_TOL * max(1, sigma_max(J_z)). rank_z and rank_m count singular values
> c. Since J_m is a row subset of J_z, its singular values never exceed those of J_z, so rank_m <= rank_z
by construction. kernel_m is an orthonormal basis (columns) of the right-singular vectors of J_m whose
singular values are <= c: a numerical null space, of dimension d_u - rank_m. Perturbing u along it changes m
by at most (largest discarded singular value) * |step|, which is zero only where J_m's null space is exact.

Precision requirements
-------------------------------
  * Tested domain: rho >= 1e-3, slack_quad >= 1e-3, instance data O(1)-O(10) from generate_instance.
  * At "ok" points J_m and J_z must match the true derivative to within 1e-6 * (1 + max|entry|),
    entrywise (checked against independent central differences of the executor at points where the difference
    quotients themselves agree to 1e-7 at two step sizes).
  * Tests check rank-dependent outputs only at points with a clear spectral gap (every singular value either
    >= 1e3 * c or <= 1e-3 * c).
The active set is taken from the executor result (which is exact up to ~1e-12 on these problems); do not
re-derive it with a looser tolerance.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from rhplan.executor import ExecResult, ExecutorConfig, _validate_config, execute, expand_plan, first_action
from rhplan.instance import Instance

LAMBDA_MIN = 1e-6
SLACK_MIN = 1e-6
RANK_TOL = 1e-6
SAME_TOL = 1e-8  # scaled by (1 + max|m|)
DIFF_TOL = 1e-5  # scaled by (1 + max|m|)


@dataclass
class IdentReport:
    status: str  # "ok" or "degenerate"
    reasons: tuple  # subset of ("licq", "strict_complementarity", "near_active"); empty iff status "ok"
    d_u: int
    N: int
    r: int  # numerical rank of G_bar
    n_active: int  # number of active inequalities
    J_m: np.ndarray | None  # (n_actions, d_u) at "ok" points; None at "degenerate" points
    J_z: np.ndarray | None  # (N, d_u) at "ok" points; None at "degenerate" points
    rank_m: int  # numerical rank of J_m with the shared cutoff; -1 at "degenerate" points
    rank_z: int  # numerical rank of J_z with the shared cutoff; -1 at "degenerate" points
    kernel_m: np.ndarray | None  # (d_u, d_u - rank_m) numerical null space of J_m; None at "degenerate" points
    min_active_multiplier: float  # +inf if no active inequality
    min_inactive_slack: float  # +inf if no inactive inequality
    result: ExecResult  # the executor result at u


def flatten_plan(u: np.ndarray) -> np.ndarray:
    """Row-major flattening of a (n_blocks, n_regions) plan to length d_u."""
    try:
        arr = np.asarray(u, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("u must be a numeric array") from exc
    if arr.ndim != 2:
        raise ValueError(f"u must have shape (n_blocks, n_regions), got {arr.shape}")
    return np.array(arr.reshape(-1), dtype=float, copy=True)


def unflatten_plan(v: np.ndarray, cfg: ExecutorConfig, n_regions: int) -> np.ndarray:
    """Inverse of flatten_plan; raise ValueError on a length mismatch."""
    if not isinstance(cfg, ExecutorConfig):
        raise ValueError(f"cfg must be an ExecutorConfig, got {type(cfg).__name__}")
    n_blocks = int(cfg.n_blocks)
    if isinstance(n_regions, (bool, np.bool_)) or not isinstance(n_regions, numbers.Integral) or n_regions < 1:
        raise ValueError(f"n_regions must be a positive integer, got {n_regions!r}")
    R = int(n_regions)
    try:
        arr = np.asarray(v, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("v must be a numeric array") from exc
    if arr.ndim != 1 or arr.shape[0] != n_blocks * R:
        raise ValueError(f"v has shape {arr.shape}, expected ({n_blocks * R},)")
    return np.array(arr.reshape(n_blocks, R), dtype=float, copy=True)


def numerical_rank(J: np.ndarray, cutoff: float) -> int:
    """Number of singular values of J strictly greater than ``cutoff`` (absolute). An empty matrix has rank 0."""
    J = np.asarray(J, dtype=float)
    if J.ndim != 2:
        raise ValueError(f"J must be a 2-D array, got shape {J.shape}")
    if J.size == 0:
        return 0
    sv = np.linalg.svd(J, compute_uv=False)
    return int(np.count_nonzero(sv > float(cutoff)))


def kernel_basis(J: np.ndarray, cutoff: float) -> np.ndarray:
    """Orthonormal basis (columns) of the numerical null space of J: right-singular vectors for singular
    values <= ``cutoff`` (absolute), including the directions beyond min(n_rows, n_cols). Shape
    (n_cols, n_cols - numerical_rank(J, cutoff))."""
    J = np.asarray(J, dtype=float)
    if J.ndim != 2:
        raise ValueError(f"J must be a 2-D array, got shape {J.shape}")
    n_cols = J.shape[1]
    if J.size == 0:
        return np.eye(n_cols)
    _, sv, Vt = np.linalg.svd(J, full_matrices=True)
    rank = int(np.count_nonzero(sv > float(cutoff)))
    # Singular values come sorted in descending order, so the kept ones are the leading rows of Vt.
    return np.array(Vt[rank:].T, copy=True)


def identify(inst: Instance, s: np.ndarray, x_forecast: np.ndarray, u: np.ndarray,
             cfg: ExecutorConfig) -> IdentReport:
    """Solve the executor at u and return the IdentReport defined in the module docstring.

    Both modes are supported. Raise ValueError if the executor result is not "optimal".
    """
    res = execute(inst, s, x_forecast, u, cfg)
    if res.status != "optimal":
        raise ValueError(f"executor result is {res.status!r}, not 'optimal'")
    p = _validate_config(cfg)
    if p["kappa"] != 0:
        raise NotImplementedError("identify: the node-buffer term (cfg.node_buffer > 0) is not supported")
    target = expand_plan(u, cfg, int(inst.n_regions))
    sys = _linear_system(inst, p, target)
    N, d_u = sys["N"], sys["d_u"]

    # Slacks, recomputed from the primal point with the same formulas as the executor (so they agree with res.active).
    slacks = _slacks(inst, p, target, res)
    act_rows, act_mult, inact_slack = [], [], []
    n_active = 0
    for key, (sl, _) in sys["offsets"].items():
        mask = np.asarray(res.active[key], dtype=bool).reshape(-1)
        lam = np.asarray(res.multipliers[key], dtype=float).reshape(-1)
        slk = slacks[key].reshape(-1)
        idx = np.arange(sl.start, sl.stop)
        act_rows.append(idx[mask])
        act_mult.append(lam[mask])
        inact_slack.append(slk[~mask])
        n_active += int(np.count_nonzero(mask))
    act_rows = np.concatenate(act_rows).astype(np.int64)
    act_mult = np.concatenate(act_mult)
    inact_slack = np.concatenate(inact_slack)
    min_mult = float(np.min(act_mult)) if act_mult.size else math.inf
    min_slack = float(np.min(inact_slack)) if inact_slack.size else math.inf

    # LICQ: G_bar = [dynamics rows; active inequality rows], gradients with respect to z.
    G_bar = np.vstack([sys["A_eq"], sys["G"][act_rows]])
    sv = np.linalg.svd(G_bar, compute_uv=False)
    smax = float(sv[0]) if sv.size else 0.0
    r = int(np.count_nonzero(sv > 1e-9 * max(1.0, smax)))

    reasons = []
    if r < G_bar.shape[0]:
        reasons.append("licq")
    if act_mult.size and min_mult < LAMBDA_MIN:
        reasons.append("strict_complementarity")
    if inact_slack.size and min_slack < SLACK_MIN:
        reasons.append("near_active")

    common = dict(d_u=d_u, N=N, r=r, n_active=n_active, min_active_multiplier=min_mult,
                  min_inactive_slack=min_slack, result=res)
    if reasons:
        return IdentReport(status="degenerate", reasons=tuple(reasons), J_m=None, J_z=None, rank_m=-1,
                           rank_z=-1, kernel_m=None, **common)

    # Fiacco sensitivity of the equality-constrained QP with the active set fixed:
    #   [[P, C'], [C, 0]] [dz; dy] = [-dq/du; dd/du],  C = G_bar, d = [b_eq; h_active].
    n_c = G_bar.shape[0]
    K = np.zeros((N + n_c, N + n_c))
    K[:N, :N] = sys["P"]
    K[:N, N:] = G_bar.T
    K[N:, :N] = G_bar
    rhs = np.zeros((N + n_c, d_u))
    rhs[:N] = -sys["dq"]
    rhs[N + sys["A_eq"].shape[0]:] = sys["dh"][act_rows]
    J_z = _solve_refined(K, rhs)[:N]
    m = int(inst.n_actions)
    J_m = np.array(J_z[:m], copy=True)

    sv_z = np.linalg.svd(J_z, compute_uv=False) if J_z.size else np.zeros(0)
    c = RANK_TOL * max(1.0, float(sv_z[0]) if sv_z.size else 0.0)
    rank_z = int(np.count_nonzero(sv_z > c))
    rank_m = numerical_rank(J_m, c)
    kernel_m = kernel_basis(J_m, c)
    return IdentReport(status="ok", reasons=(), J_m=J_m, J_z=J_z, rank_m=rank_m, rank_z=rank_z,
                       kernel_m=kernel_m, **common)


def same_active_set(a: ExecResult, b: ExecResult) -> bool:
    """True iff the two results have identical ``active`` masks for every inequality key."""
    act_a, act_b = getattr(a, "active", None), getattr(b, "active", None)
    if getattr(a, "status", None) != "optimal" or getattr(b, "status", None) != "optimal":
        return False  # no active set to compare
    if not isinstance(act_a, dict) or not isinstance(act_b, dict) or set(act_a) != set(act_b):
        return False
    for key in act_a:
        ma, mb = np.asarray(act_a[key], dtype=bool), np.asarray(act_b[key], dtype=bool)
        if ma.shape != mb.shape or not np.array_equal(ma, mb):
            return False
    return True


def compare_plans(inst: Instance, s: np.ndarray, x_forecast: np.ndarray, u1: np.ndarray, u2: np.ndarray,
                  cfg: ExecutorConfig) -> str:
    """Pairwise observational comparison: with d = max|m(u1) - m(u2)| and scale = 1 + max(|m(u1)|, |m(u2)|),
    return "same" if d <= SAME_TOL * scale, "different" if d >= DIFF_TOL * scale, else "uncertain".
    This is a numerical, pairwise test; it is not an equivalence relation and is not presented as one.
    Raise ValueError if either executor result is not "optimal"."""
    r1 = execute(inst, s, x_forecast, u1, cfg)
    if r1.status != "optimal":
        raise ValueError(f"executor result at u1 is {r1.status!r}, not 'optimal'")
    r2 = execute(inst, s, x_forecast, u2, cfg)
    if r2.status != "optimal":
        raise ValueError(f"executor result at u2 is {r2.status!r}, not 'optimal'")
    m1, m2 = first_action(r1), first_action(r2)
    d = float(np.max(np.abs(m1 - m2), initial=0.0))
    scale = 1.0 + max(float(np.max(np.abs(m1), initial=0.0)), float(np.max(np.abs(m2), initial=0.0)))
    if d <= SAME_TOL * scale:
        return "same"
    if d >= DIFF_TOL * scale:
        return "different"
    return "uncertain"


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def _linear_system(inst: Instance, p: dict, target: np.ndarray) -> dict:
    """Dense QP data in z coordinates (module docstring order) plus the u-derivatives of q and h.

    Objective 1/2 z'Pz + q(u)'z; dynamics rows A_eq z = b_eq (rows s[k] - s_prev - B a[k], gradient of the
    executor equality); inequality rows G z <= h(u), one row per inequality in the executor's key order and sign (each row
    is the gradient of g with respect to z). dq = dq/du (N x d_u), dh = dh/du (n_ineq x d_u).
    """
    H, L, rho, eps = p["H"], p["L"], p["rho"], p["eps"]
    bands = p["mode"] == "bands"
    B = np.asarray(inst.B, dtype=float)
    Phi = np.asarray(inst.Phi, dtype=float)
    n, m = B.shape
    R = Phi.shape[0]
    n_blocks = -(-H // L)
    d_u = n_blocks * R
    na, ns, nxi = H * m, H * n, (H * R if bands else 0)
    N = na + ns + 2 * nxi
    oa, os_, oxl, oxh = 0, na, na + ns, na + ns + nxi
    I_H = np.eye(H)

    # E maps the flattened plan to the flattened per-step targets: target[k, r] = u[k // L, r].
    E = np.zeros((H * R, d_u))
    for k in range(H):
        b = k // L
        E[k * R:(k + 1) * R, b * R:(b + 1) * R] = np.eye(R)

    P = np.zeros((N, N))
    P[oa:oa + na, oa:oa + na] = 2.0 * rho * np.eye(na)
    dq = np.zeros((N, d_u))
    if bands:
        P[oxl:N, oxl:N] = 2.0 * eps * np.eye(2 * nxi)
    else:
        P[os_:os_ + ns, os_:os_ + ns] = np.kron(I_H, 2.0 * Phi.T @ Phi)
        # q_s[k] = -2 Phi' target[k]
        dq[os_:os_ + ns] = -2.0 * np.kron(I_H, Phi.T) @ E

    A_eq = np.zeros((ns, N))
    A_eq[:, oa:oa + na] = np.kron(I_H, -B)
    A_eq[:, os_:os_ + ns] = np.kron(I_H - np.eye(H, k=-1), np.eye(n))

    blocks = [
        ("a_lo", [(oa, -np.eye(na))], np.zeros((na, d_u)), (H, m)),
        ("a_hi", [(oa, np.eye(na))], np.zeros((na, d_u)), (H, m)),
        ("s_lo", [(os_, -np.eye(ns))], np.zeros((ns, d_u)), (H, n)),
        ("s_hi", [(os_, np.eye(ns))], np.zeros((ns, d_u)), (H, n)),
    ]
    if bands:
        PhiH = np.kron(I_H, Phi)
        I_x = np.eye(nxi)
        blocks += [
            # target - w - xi_lo - Phi s <= 0   ->  -Phi s - xi_lo <= w - target
            ("b_lo", [(os_, -PhiH), (oxl, -I_x)], -E, (H, R)),
            # Phi s - target - w - xi_hi <= 0   ->   Phi s - xi_hi <= target + w
            ("b_hi", [(os_, PhiH), (oxh, -I_x)], E.copy(), (H, R)),
            ("xi_lo", [(oxl, -I_x)], np.zeros((nxi, d_u)), (H, R)),
            ("xi_hi", [(oxh, -I_x)], np.zeros((nxi, d_u)), (H, R)),
        ]
    n_ineq = sum(blk[2].shape[0] for blk in blocks)
    G = np.zeros((n_ineq, N))
    dh = np.zeros((n_ineq, d_u))
    offsets, start = {}, 0
    for key, parts, dhk, shape in blocks:
        rows = dhk.shape[0]
        for col, mat in parts:
            G[start:start + rows, col:col + mat.shape[1]] = mat
        dh[start:start + rows] = dhk
        offsets[key] = (slice(start, start + rows), shape)
        start += rows
    return dict(P=P, dq=dq, A_eq=A_eq, G=G, dh=dh, offsets=offsets, N=N, d_u=d_u)


def _slacks(inst: Instance, p: dict, target: np.ndarray, res: ExecResult) -> dict:
    """Slack (-g) of every inequality at the executor's primal point, keyed and shaped as ``res.active``."""
    Phi = np.asarray(inst.Phi, dtype=float)
    cap = np.asarray(inst.capacity, dtype=float)
    storage = np.asarray(inst.storage, dtype=float)
    a, s = np.asarray(res.a, dtype=float), np.asarray(res.s, dtype=float)
    out = {"a_lo": a, "a_hi": cap[None, :] - a, "s_lo": s, "s_hi": storage[None, :] - s}
    if p["mode"] == "bands":
        w = p["w"]
        xl, xh = np.asarray(res.xi_lo, dtype=float), np.asarray(res.xi_hi, dtype=float)
        Phis = s @ Phi.T
        out.update({"b_lo": Phis - target + w + xl, "b_hi": target + w + xh - Phis, "xi_lo": xl, "xi_hi": xh})
    return out


def _solve_refined(K: np.ndarray, rhs: np.ndarray, steps: int = 3) -> np.ndarray:
    """LU solve of K X = rhs with a few steps of iterative refinement."""
    lu = lu_factor(K)
    X = lu_solve(lu, rhs)
    for _ in range(steps):
        res = rhs - K @ X
        if not np.any(res):
            break
        X = X + lu_solve(lu, res)
    if not np.all(np.isfinite(X)):
        raise RuntimeError("sensitivity KKT system could not be solved")
    return X
