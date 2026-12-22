"""Measure revision effects on frozen affine maps and search for adverse revisions.

Surrogate. y = b + M theta_t + h + noise, M = [C N] (current-plan and nuisance columns of arm 0's stacked map),
h = stack(G_j r_j) with arm 0's frozen maps G_j. For the unrestricted, unregularised fit with known sigma:
    e_id       = F^+ C'(I - P_N) h,       F = C'(I - P_N) C
    lambda_bias = h'(P_M - P_N) h / sigma^2
    lambda_res  = ||(I - P_M) h||^2 / sigma^2,    nu = n_obs - rank(M)
F^+ uses the grid's exact eigenbasis and rank (est_grade.setup_window). (I - P_N)C and (I - P_M) G are computed over Q
(flint) from the exact maps at the truth, then rounded; (I - P_N)C reproduces the grid's exact F (checked).
err_id_rel = ||F_basis' e_id|| / median region total, the grid's error norm.

Adverse search (counterexamples, no worst-case claim). For each eigenvector w_i of F and each sign, maximise
+-w_i' e_id(r) over r (r_0 = 0) subject to |r| <= eps ref (box) and lambda_res(r) <= lambda*, where lambda* gives 50%
power of the frozen affine omnibus test (level 0.01, statistic ||(I - P_M) y||^2 / sigma^2 ~ chi2'(nu, lambda)) at
s = 0.01. A search constraint, not B's or C's detection power. One SOCP each (linear objective, a box and one
second-order cone), 2 d_ex per window and eps. The window-eps candidate is the solution with the largest surrogate
err_id_rel; it is executed by rev_matched.py on a fresh fork.
"""
from __future__ import annotations

import os
import sys

from fractions import Fraction as Fr

import flint
import numpy as np
from scipy import optimize, stats

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

S_SEARCH = 0.01
ALPHA_TEST = 0.01
POWER = 0.5
F_CHECK_TOL = 1e-6  # relative Frobenius difference, float F vs exact F


def _q(v):
    v = Fr(v)
    return flint.fmpq(v.numerator, v.denominator)


def _pivots(Mx, ncols):
    R, rk = Mx.rref()
    return [next(j for j in range(ncols) if R[i, j] != 0) for i in range(rk)]


def _resid(Bx, Yx):
    """(I - P_col(Bx)) Yx over Q; Bx has independent columns."""
    if Bx.ncols() == 0:
        return Yx
    Bt = Bx.transpose()
    return Yx - Bx * (Bt * Bx).solve(Bt * Yx)


def _float(Mx):
    return np.array([[float(Mx[i, j]) for j in range(Mx.ncols())] for i in range(Mx.nrows())])


def operators(w, jobs):
    """Arm 0's frozen operators, exact. w: rev_fork.window's dict; jobs[j]: step j's exact first-action map at the
    truth (m rows of d_u Fractions, exact StepClass.Jobs). The projected current-plan block (I - P_N) C and the
    residual operator (I - P_M) G on the free offset coordinates (j >= 1) are computed over Q, as the grid's exact F
    (sweep_exact_strength._profiled_F_flint), then rounded: nuisance directions with tiny but non-zero singular values
    (down to ~1e-13 relative) are part of the exact definition and a float rank cutoff drops them."""
    E0 = np.asarray(w["E0"], float)
    d_u, p = E0.shape
    Hp = len(w["Es"])
    m = len(jobs[0])
    n_obs = Hp * m
    cur = [int(np.flatnonzero(E0[k])[0]) for k in range(d_u)]
    non = [c for c in range(p) if c not in set(cur)]
    Gq = [[[_q(v) for v in row] for row in J] for J in jobs]
    src = [[int(np.flatnonzero(np.asarray(E, float)[k])[0]) for k in range(d_u)] for E in w["Es"]]
    Mrows = []
    for j in range(Hp):
        for row in Gq[j]:
            full = [flint.fmpq(0)] * p
            for k, c in enumerate(src[j]):
                full[c] += row[k]
            Mrows.append(full)
    Mx = flint.fmpq_mat(Mrows)
    Mf = _float(Mx)
    assert np.allclose(Mf, np.asarray(w["M"], float), rtol=0, atol=1e-12), "exact maps differ from the grid's M"
    Cx = flint.fmpq_mat([[r[c] for c in cur] for r in Mrows])
    Nx = flint.fmpq_mat([[r[c] for c in non] for r in Mrows])
    pivN = _pivots(Nx, len(non))
    Nb = flint.fmpq_mat([[r[non[c]] for c in pivN] for r in Mrows]) if pivN else flint.fmpq_mat(n_obs, 0)
    pivM = _pivots(Mx, p)
    Mb = flint.fmpq_mat([[r[c] for c in pivM] for r in Mrows])
    rN, rM = len(pivN), len(pivM)
    assert rM - rN == w["d_ex"], f"exact rank(M) - rank(N) = {rM - rN} != d_ex {w['d_ex']}"
    Cp = _float(_resid(Nb, Cx))  # (I - P_N) C
    Ff = Cp.T @ Cp
    Fx = np.asarray(w["F"], float)
    f_dev = float(np.linalg.norm(Ff - Fx) / max(np.linalg.norm(Fx), 1e-300))
    assert f_dev <= F_CHECK_TOL, f"(I - P_N)C from exact arithmetic gives F off by {f_dev:.2e}"
    Gfx = flint.fmpq_mat(n_obs, (Hp - 1) * d_u)  # block-diagonal maps on the free offsets r_1..r_{Hp-1}
    for j in range(1, Hp):
        for i, row in enumerate(Gq[j]):
            for k, v in enumerate(row):
                if v != 0:
                    Gfx[j * m + i, (j - 1) * d_u + k] = v
    Zres = _float(_resid(Mb, Gfx))  # (I - P_M) G_free
    Gfree = _float(Gfx)
    Fb, lam = np.asarray(w["F_basis"], float), np.asarray(w["F_eig"], float)
    Fp = Fb @ np.diag(1.0 / lam) @ Fb.T
    Ke = Fp @ Cp.T  # e_id = Ke h
    nu = n_obs - rM
    return dict(rank_M=rM, rank_N=rN, nu=nu, n_obs=n_obs, Ke=Ke, Cp=Cp, Fp=Fp, Gfree=Gfree, Zres=Zres, d_u=d_u,
                Hp=Hp, m=m, F_dev=f_dev, Fb=Fb, lam_star=lambda_star(nu))


def lambda_star(nu, alpha=ALPHA_TEST, power=POWER):
    """Noncentrality at which the level-alpha chi2(nu) residual test has the given power."""
    c = stats.chi2.ppf(1 - alpha, nu)
    return float(optimize.brentq(lambda lam: stats.ncx2.sf(c, nu, lam) - power, 1e-9, 50.0 * nu + 1000.0,
                                 xtol=1e-10))


def surrogate(w, ops, r):
    """Measure A for offsets r (Hp, K, R), r_0 = 0: e_id, err_id_rel and the bias/residual energies (sigma-free;
    divide by sigma^2 for lambda). bias = h'(P_M - P_N)h = h'Cp F^+ Cp'h; residual = ||(I - P_M) h||^2."""
    r = np.asarray(r, float)
    assert np.all(r[0] == 0.0)
    z = r[1:].ravel()
    h = ops["Gfree"] @ z
    e = ops["Ke"] @ h
    g = ops["Cp"].T @ h
    res = ops["Zres"] @ z
    return dict(e_id=e, err_id_rel=float(np.linalg.norm(ops["Fb"].T @ e) / w["ref_med"]),
                bias_energy=float(max(g @ ops["Fp"] @ g, 0.0)), res_energy=float(res @ res), h_norm2=float(h @ h))


def adverse(w, ops, eps, sigma_search):
    """2 d_ex SOCPs; returns (best candidate r, list of per-SOCP summaries)."""
    import cvxpy as cp

    d_u, Hp = ops["d_u"], ops["Hp"]
    K = d_u // len(w["ref"])
    ref_t = np.tile(np.asarray(w["ref"], float), K * (Hp - 1))  # free entries j = 1..Hp-1, u order
    Gf = ops["Gfree"] * ref_t[None, :]  # h = Gf z, z = r / ref
    Ares = ops["Zres"] * ref_t[None, :]  # (I - P_M) h
    bound = float(np.sqrt(ops["lam_star"]) * sigma_search)
    z = cp.Variable(Gf.shape[1])
    c = cp.Parameter(Gf.shape[1])
    prob = cp.Problem(cp.Maximize(c @ z), [cp.abs(z) <= eps, cp.norm(Ares @ z, 2) <= bound])
    KG = ops["Ke"] @ Gf
    out, best, best_err = [], None, -1.0
    for i in range(w["d_ex"]):
        wi = ops["Fb"][:, i]
        for sign in (1.0, -1.0):
            c.value = sign * (wi @ KG)
            try:
                prob.solve(solver=cp.CLARABEL)
                status = prob.status
            except cp.error.SolverError as exc:  # noqa: PERF203
                status = f"error: {exc}"
            if status not in ("optimal", "optimal_inaccurate") or z.value is None:
                out.append(dict(i=i, sign=sign, status=status))
                continue
            zz = np.clip(np.asarray(z.value, float), -eps, eps)
            r = np.zeros((Hp, K, len(w["ref"])))
            r[1:] = (zz * ref_t).reshape(Hp - 1, K, len(w["ref"]))
            sg = surrogate(w, ops, r)
            lam_res = sg["res_energy"] / sigma_search ** 2
            rec = dict(i=i, sign=sign, status=status, objective=float(prob.value), err_id_rel=sg["err_id_rel"],
                       lam_res=lam_res, lam_res_ok=bool(lam_res <= ops["lam_star"] * (1 + 1e-6)),
                       box_active=int(np.sum(np.abs(zz) >= eps * (1 - 1e-6))))
            out.append(rec)
            if rec["lam_res_ok"] and sg["err_id_rel"] > best_err:
                best, best_err = r, sg["err_id_rel"]
    return best, out
