"""Recover a plan from multiple logged actions by solving a convex QP with the true active sets.

For a window of H' logged steps, each step j contributes the executor's KKT conditions with its TRUE active mask and the
plan expression u_j(p) (affine in the shared parameter p). With the masks fixed everything is linear, so
    min_p  sum_j ||a_0^j - a_obs_j||^2 + mu ||p - p_prior||^2      s.t. p >= 0, per-step KKT(mask_j, u_j(p))
is a convex QP. Under the true coherence model the fit is exact (residual 0); under a misspecified model the
optimal residual measures the misspecification *within the true critical regions* (a local statement).
The KKT conditions use the signs and multipliers in the executor's Lagrangian.
"""
import cvxpy as cp
import numpy as np


def step_constraints(inst, s, x, cfg, active, u_expr):
    H, L = cfg.horizon, cfg.block_len
    n, m, R = inst.n_nodes, inst.n_actions, inst.n_regions
    B, Phi = np.asarray(inst.B, float), np.asarray(inst.Phi, float)
    cap, sto = np.asarray(inst.capacity, float), np.asarray(inst.storage, float)
    bands = cfg.mode == "bands"
    a = cp.Variable((H, m)); sv = cp.Variable((H, n)); nu = cp.Variable((H, n))
    lam = {k: cp.Variable(sh) for k, sh in [("a_lo", (H, m)), ("a_hi", (H, m)), ("s_lo", (H, n)), ("s_hi", (H, n))]}
    if bands:
        xl, xh = cp.Variable((H, R)), cp.Variable((H, R))
        for k in ("b_lo", "b_hi", "xi_lo", "xi_hi"):
            lam[k] = cp.Variable((H, R))
    w, M, eps, rho = np.asarray(cfg.band_width, float), cfg.slack_lin, cfg.slack_quad, cfg.rho
    kap, sbar = cfg.node_buffer, cfg.buffer_frac * sto  # node buffer: + 2 kappa (s - sbar) in state stationarity
    con, g = [], {}
    for k in range(H):
        tk = u_expr[k // L]
        prev = s if k == 0 else sv[k - 1]
        con.append(sv[k] == prev + B @ a[k] + x[k])
        g[("a_lo", k)] = -a[k]; g[("a_hi", k)] = a[k] - cap
        g[("s_lo", k)] = -sv[k]; g[("s_hi", k)] = sv[k] - sto
        con.append(2 * rho * a[k] - B.T @ nu[k] - lam["a_lo"][k] + lam["a_hi"][k] == 0)
        nxt = nu[k + 1] if k + 1 < H else 0
        if bands:
            g[("b_lo", k)] = tk - w - xl[k] - Phi @ sv[k]; g[("b_hi", k)] = Phi @ sv[k] - tk - w - xh[k]
            g[("xi_lo", k)] = -xl[k]; g[("xi_hi", k)] = -xh[k]
            con.append(nu[k] - nxt - lam["s_lo"][k] + lam["s_hi"][k] - Phi.T @ lam["b_lo"][k] + Phi.T @ lam["b_hi"][k]
                       + 2 * kap * (sv[k] - sbar) == 0)
            con.append(M + 2 * eps * xl[k] - lam["b_lo"][k] - lam["xi_lo"][k] == 0)
            con.append(M + 2 * eps * xh[k] - lam["b_hi"][k] - lam["xi_hi"][k] == 0)
        else:
            con.append(2 * Phi.T @ (Phi @ sv[k] - tk) + 2 * kap * (sv[k] - sbar) + nu[k] - nxt - lam["s_lo"][k]
                       + lam["s_hi"][k] == 0)
    for key, lv in lam.items():
        mask = np.asarray(active[key], bool)
        for k in range(H):
            gk = g[(key, k)]
            act, ina = np.flatnonzero(mask[k]), np.flatnonzero(~mask[k])
            if act.size:
                con += [gk[act] == 0, lv[k][act] >= 0]
            if ina.size:
                con += [gk[ina] <= 0, lv[k][ina] == 0]
    return a[0], con


def window_fit(inst, cfg, steps, Es, p_prior, mu=1e-6):
    """steps: list of (s, x, a_obs, active). Es: list of selection matrices (d_u x dim p), plan_j = Es[j] @ p."""
    K, R = cfg.n_blocks, inst.n_regions
    p = cp.Variable(Es[0].shape[1])
    con, fit = [p >= 0], 0
    for (s, x, a_obs, active), E in zip(steps, Es):
        a0, c = step_constraints(inst, s, x, cfg, active, cp.reshape(E @ p, (K, R), order="C"))
        con += c
        fit = fit + cp.sum_squares(a0 - a_obs)
    prob = cp.Problem(cp.Minimize(fit + mu * cp.sum_squares(p - p_prior)), con)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return None, None, prob.status
    return np.asarray(p.value), float(np.sqrt(max(fit.value, 0.0) / (len(steps) * inst.n_actions))), prob.status
