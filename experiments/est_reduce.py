"""Reduce one tracking executor call to a floating-point quadratic programme and fixed-mask affine maps.

One call of the executor at levels s, forecast x and plan u is, with the levels eliminated by the dynamics,

    min_y  1/2 y'Q y + (c0 + Dq u)'y      s.t.   C y <= d

with y = [a_0 .. a_{H-1}] (row-major, H x m) and u the plan flattened block-major (k * R + r). Q, c0, C and d come
from the executor's own `_build_qp` (so the node buffer kappa is in Q and c0), Dq from `_build_qp` at unit plans (the
plan enters q linearly, and only q). Rows of C are in the executor's key order a_lo, a_hi, s_lo, s_hi, each (H, m) or (H, n)
row-major, which is the order of `res.active` and of `exact.network_pqp`. Inequality multipliers are from the executor.

Tracking only: in bands mode the plan also enters the right-hand side.

`StepQP.affine(act)` is the affine extension for the specified active set: hold the rows in `act` as equalities, keep the other
multipliers at zero, drop the active multipliers' signs and the inactive rows' inequalities. With rho > 0 the action
Hessian is positive definite, so a consistent active system gives a unique primal, affine in u, also when the active
rows are linearly dependent (LICQ failure). Inconsistent systems (a row flagged active at slack up to 1e-7 that
contradicts the others) return None; the caller repairs the mask.

`region_qp` computes the exact minimum of the window loss over the closure of one piece (masks fixed, multipliers
>= 0, inactive rows feasible), as one Clarabel QP in (theta, y_j, lam_j). Its first actions equal the executor's at
the returned theta because (y_j, lam_j) is a KKT point of the strictly convex executor QP there.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import clarabel

from rhplan.executor import ACTIVE_TOL, _build_qp, _validate_config, expand_plan

KEYS = ("a_lo", "a_hi", "s_lo", "s_hi")
RANK_TOL = 1e-10  # relative singular-value cutoff for the rank of an active row set (integer data)
CONSIST_TOL = 1e-9  # scaled residual above which an active equality system is inconsistent
QP_TOL = 1e-10


class StepQP:
    """min_y 1/2 y'Qy + (c0 + Dq u)'y  s.t.  C y <= d; the observed first action is y[:m]."""

    def __init__(self, Q, c0, Dq, C, d, m):
        self.Q, self.c0, self.Dq = np.asarray(Q, float), np.asarray(c0, float), np.asarray(Dq, float)
        self.C, self.d = np.asarray(C, float), np.asarray(d, float)
        self.m, self.n, self.mc, self.d_u = int(m), self.Q.shape[0], self.C.shape[0], self.Dq.shape[1]
        self._aff = {}

    def c(self, u):
        return self.c0 + self.Dq @ np.asarray(u, float).ravel()

    def equality_basis(self, act):
        """(y_p, Z, idx_indep) for {y : C_A y = d_A}: a particular point, a null-space basis and an independent row
        subset spanning the same affine set; None if inconsistent."""
        idx = np.flatnonzero(act)
        if idx.size == 0:
            return np.zeros(self.n), np.eye(self.n), idx
        CA, dA = self.C[idx], self.d[idx]
        U, sv, Vt = np.linalg.svd(CA, full_matrices=True)
        r = int(np.sum(sv > RANK_TOL * max(1.0, sv[0])))
        y_p = Vt[:r].T @ ((U[:, :r].T @ dA) / sv[:r])
        if np.max(np.abs(CA @ y_p - dA)) > CONSIST_TOL * (1.0 + np.max(np.abs(dA))):
            return None
        # independent rows: pivoted QR on C_A'
        import scipy.linalg as sla
        _, _, piv = sla.qr(CA.T, mode="economic", pivoting=True)
        return y_p, Vt[r:].T, np.sort(idx[piv[:r]])

    def affine(self, act):
        """First action on the equality system of `act`: a0(u) = r + G u. None if the system is inconsistent."""
        key = np.packbits(np.asarray(act, bool)).tobytes()
        if key not in self._aff:
            eb = self.equality_basis(act)
            if eb is None:
                self._aff[key] = None
            else:
                y_p, Z, _ = eb
                W = Z @ np.linalg.solve(Z.T @ self.Q @ Z, Z.T) if Z.shape[1] else np.zeros((self.n, self.n))
                r = y_p - W @ (self.Q @ y_p + self.c0)
                G = -W @ self.Dq
                self._aff[key] = (r[: self.m].copy(), G[: self.m].copy(), r, G)
        out = self._aff[key]
        return None if out is None else out[:2]

    def affine_full(self, act):
        """As affine, for the whole y: y(u) = r + G u."""
        if self.affine(act) is None:
            return None
        return self._aff[np.packbits(np.asarray(act, bool)).tobytes()][2:]

    def solve(self, u):
        """Reference solve of the reduced QP at u (Clarabel): y, multipliers, slacks."""
        st = _settings(1e-12)
        s = clarabel.DefaultSolver(sp.triu(sp.csc_matrix(self.Q), format="csc"), self.c(u), sp.csc_matrix(self.C),
                                   self.d, [clarabel.NonnegativeConeT(self.mc)], st).solve()
        if not str(s.status).endswith("Solved") or str(s.status).endswith("AlmostSolved"):
            raise RuntimeError(f"reduced QP: {s.status}")
        y = np.asarray(s.x)
        return y, np.asarray(s.z), self.d - self.C @ y


def reduce_step(inst, cfg, s, x) -> StepQP:
    """The executor call at (s, x) as a StepQP (any plan)."""
    p = _validate_config(cfg)
    if p["mode"] != "tracking":
        raise ValueError("est_reduce is tracking-only")
    H, R, K = p["H"], int(inst.n_regions), cfg.n_blocks
    d_u = K * R
    s, x = np.asarray(s, float), np.asarray(x, float)

    def build(u):
        return _build_qp(inst, s, x, expand_plan(u.reshape(K, R), cfg, R), p)

    qp0 = build(np.zeros(d_u))
    Dq_full = np.zeros((qp0["q"].size, d_u))
    for i in range(d_u):
        e = np.zeros(d_u)
        e[i] = 1.0
        Dq_full[:, i] = build(e)["q"] - qp0["q"]
    n, m = qp0["n"], qp0["m"]
    na, ns = H * m, H * n
    B = np.asarray(inst.B, float)
    S = np.kron(np.tril(np.ones((H, H))), B)  # levels s_1..s_H = S a + c_s
    c_s = (s[None, :] + np.cumsum(x, axis=0)).ravel()
    T = np.vstack([np.eye(na), S])
    t = np.r_[np.zeros(na), c_s]
    A_eq = qp0["A_eq"].toarray()
    assert np.max(np.abs(A_eq @ T)) == 0 and np.max(np.abs(A_eq @ t - qp0["b_eq"])) <= 1e-12 * (1 + np.max(np.abs(c_s)))
    P = qp0["P"].toarray()
    G = qp0["G"].toarray()
    Q = T.T @ P @ T
    Q = 0.5 * (Q + Q.T)
    c0 = T.T @ (P @ t + qp0["q"])
    st = StepQP(Q, c0, T.T @ Dq_full, G @ T, qp0["h"] - G @ t, m)
    st.S, st.c_s = S, c_s  # levels s_1..s_H = S y + c_s (row-major H x n), for horizon comparisons
    return st


def active_vector(res):
    """The executor's active set as one bool vector in StepQP row order."""
    return np.concatenate([np.asarray(res.active[k], bool).ravel() for k in KEYS])


def _settings(tol=QP_TOL):
    st = clarabel.DefaultSettings()
    st.verbose = False
    st.max_iter = 500
    st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = tol
    st.tol_ktratio = min(1e-6, st.tol_ktratio)
    return st


def solved(status) -> bool:
    s = str(status)
    return s.endswith("Solved") and not s.endswith("AlmostSolved")


def piece_constraints(st: StepQP, act, E):
    """Linear description, in theta, of the closure of the piece of `act` at plan u = E theta:
        inactive rows feasible:   C_I y(u) <= d_I
        multipliers:              lam = lam_p(u) + N z >= 0 for some z  (N = null(C_A'), empty under LICQ)
    with y(u) = r + G u the equality-system solution (exact on the piece). Returns (Gy, hy, Lm, lm, N, (r, G)):
    Gy theta <= hy and Lm theta + lm + N z >= 0; None if the active system is inconsistent."""
    aff = st.affine_full(act)
    if aff is None:
        return None
    r, G = aff
    idx = np.flatnonzero(act)
    ina = np.setdiff1d(np.arange(st.mc), idx)
    GE = G @ E
    Gy = st.C[ina] @ GE
    hy = st.d[ina] - st.C[ina] @ r
    if idx.size == 0:
        return Gy, hy, np.zeros((0, E.shape[1])), np.zeros(0), np.zeros((0, 0)), (r, G)
    CAt = st.C[idx].T  # (n, nA)
    U, sv, Vt = np.linalg.svd(CAt, full_matrices=True)
    k = int(np.sum(sv > RANK_TOL * max(1.0, sv[0])))
    pinv = Vt[:k].T @ (U[:, :k].T / sv[:k, None])  # (nA, n)
    N = Vt[k:].T  # (nA, nA - k)
    g0 = st.Q @ r + st.c0
    gU = (st.Q @ G + st.Dq) @ E
    Lm, lm = -pinv @ gU, -pinv @ g0
    keep, hy = _clean(Gy, hy, np.abs(st.C[ina]) @ np.abs(GE))
    Gy, hy = Gy[keep], hy[keep]
    keep, lm = _clean(-Lm, lm, np.abs(pinv) @ np.abs(gU), N)
    return Gy, hy, Lm[keep], lm[keep], N[keep], (r, G)


def raw_piece(st: StepQP, act, E):
    """piece_constraints without cleaning or margin (membership checks)."""
    aff = st.affine_full(act)
    if aff is None:
        return None
    r, G = aff
    idx = np.flatnonzero(act)
    ina = np.setdiff1d(np.arange(st.mc), idx)
    GE = G @ E
    out = dict(Gy=st.C[ina] @ GE, hy=st.d[ina] - st.C[ina] @ r, r=r, G=G, idx=idx)
    CAt = st.C[idx].T
    if idx.size:
        U, sv, Vt = np.linalg.svd(CAt, full_matrices=True)
        k = int(np.sum(sv > RANK_TOL * max(1.0, sv[0])))
        pinv = Vt[:k].T @ (U[:, :k].T / sv[:k, None])
        out.update(Lm=-pinv @ ((st.Q @ G + st.Dq) @ E), lm=-pinv @ (st.Q @ r + st.c0), N=Vt[k:].T)
    return out


def in_piece(st: StepQP, act, E, theta, tol=1e-9):
    """True if theta lies in the closure of the piece of `act` (to tol): the equality-system solution satisfies the
    inactive rows, and some multiplier on the active rows is non-negative (an LP over the null-space freedom when the
    active rows are dependent)."""
    from scipy.optimize import linprog
    pc = raw_piece(st, act, E)
    if pc is None:
        return False
    sc = 1.0 + float(np.max(np.abs(pc["hy"]), initial=0.0))
    if pc["Gy"].size and np.max(pc["Gy"] @ theta - pc["hy"]) > tol * sc:
        return False
    if not pc["idx"].size:
        return True
    lam = pc["Lm"] @ theta + pc["lm"]
    lsc = 1.0 + float(np.max(np.abs(lam), initial=0.0))
    if np.min(lam) >= -tol * lsc:
        return True
    N = pc["N"]
    if N.shape[1] == 0:
        return False
    # max t s.t. lam + N z >= t: feasible with t >= -tol
    k = N.shape[1]
    res = linprog(np.r_[np.zeros(k), -1.0], A_ub=np.hstack([-N, np.ones((N.shape[0], 1))]), b_ub=lam,
                  bounds=[(None, None)] * k + [(None, 1.0)], method="highs")
    return bool(res.status == 0 and -res.fun >= -tol * lsc)


ZERO_ROW = 1e-12  # a region row is constant when its coefficients cancelled to this fraction of their operands
EMPTY_TOL = 1e-9  # a constant row violated by more than this makes the piece empty
MARGIN = 1e-11  # outward margin on region rows (candidates are re-executed, so this only admits round-off)


def _clean(Grow, h, bound, N=None):
    """Rows Grow x (+ N z) <= h of a piece. A row is constant only when its coefficients are round-off of a cancellation:
    max |row| <= ZERO_ROW x the same row of |A| |B| (bound), and its N row is zero. Inert weak rows give multipliers
    identically 0 this way (read as -4e-16 <= 0). A genuinely small coefficient from small data is kept. Constant rows
    that hold are dropped, and every right-hand side gets an outward margin."""
    if Grow.size:
        nrm = np.max(np.abs(Grow), axis=1)
        bnd = np.max(bound, axis=1)
        zero = nrm <= ZERO_ROW * bnd
        if N is not None and N.size:
            zero &= np.max(np.abs(N), axis=1) <= ZERO_ROW
    else:
        zero = np.zeros(len(h), bool)
    keep = ~zero | (h < -EMPTY_TOL)
    return keep, h + MARGIN * (1.0 + np.abs(h))


def region_qp(steps, Es, acts, a_obs, prior, mu, extra=None):
    """min_theta sum_j ||a0_j(theta) - a_obs_j||^2 + mu ||theta - prior||^2 over theta >= 0 and the closure of the piece
    of acts[j] at every step j (piece_constraints), in residual form:  variables [theta, z_1..z_H', r], r = A theta - y.
    This is the fixed-mask KKT problem (Q y + c + C_A' lam = 0, C_A y = d_A, C_I y <= d_I, lam >= 0) with y and lam
    eliminated exactly on the piece. extra: optional (Gx, hx), rows Gx theta <= hx.
    Returns (theta, status); theta None unless Clarabel reports Solved (AlmostSolved is a failure)."""
    p = len(prior)
    pcs = []
    for st, act, E in zip(steps, acts, Es):
        pc = piece_constraints(st, act, E)
        if pc is None:
            return None, "inconsistent_mask"
        pcs.append(pc)
    A = np.vstack([pc[5][1][: st.m] @ E for pc, st, E in zip(pcs, steps, Es)])
    b = np.concatenate([pc[5][0][: st.m] for pc, st in zip(pcs, steps)])
    y = np.concatenate([np.asarray(a, float) for a in a_obs]) - b
    nz = [pc[4].shape[1] for pc in pcs]
    nzt, n = sum(nz), A.shape[0]
    nv = p + nzt + n
    Pd = np.r_[np.full(p, 2.0 * mu), np.zeros(nzt), np.full(n, 2.0)]
    q = np.r_[-2.0 * mu * np.asarray(prior, float), np.zeros(nzt + n)]
    rows, rhs = [], []
    # residual equalities: A theta - r = y
    Aeq = sp.hstack([sp.csr_matrix(A), sp.csr_matrix((n, nzt)), -sp.identity(n)], format="csr")
    rows.append(sp.hstack([-sp.identity(p), sp.csr_matrix((p, nzt + n))], format="csr"))
    rhs.append(np.zeros(p))
    off = p
    for pc, k in zip(pcs, nz):
        Gy, hy, Lm, lm, N, _ = pc
        if Gy.shape[0]:
            rows.append(sp.hstack([sp.csr_matrix(Gy), sp.csr_matrix((Gy.shape[0], nzt + n))], format="csr"))
            rhs.append(hy)
        if Lm.shape[0]:
            Zb = sp.lil_matrix((Lm.shape[0], nzt))
            if k:
                Zb[:, off - p: off - p + k] = -N
            rows.append(sp.hstack([sp.csr_matrix(-Lm), Zb.tocsr(), sp.csr_matrix((Lm.shape[0], n))], format="csr"))
            rhs.append(lm)
        off += k
    if extra is not None:
        Gx, hx = extra
        rows.append(sp.hstack([sp.csr_matrix(Gx), sp.csr_matrix((Gx.shape[0], nzt + n))], format="csr"))
        rhs.append(np.asarray(hx, float))
    Ain = sp.vstack(rows, format="csr")
    Am = sp.vstack([Aeq, Ain], format="csc")
    bm = np.concatenate([y] + rhs)
    sol = clarabel.DefaultSolver(sp.diags(Pd, format="csc"), q, Am, bm,
                                 [clarabel.ZeroConeT(n), clarabel.NonnegativeConeT(Ain.shape[0])], _settings()).solve()
    if not solved(sol.status):
        return None, str(sol.status)
    return np.maximum(np.asarray(sol.x)[:p], 0.0), "optimal"


__all__ = ["StepQP", "reduce_step", "active_vector", "region_qp", "piece_constraints", "in_piece", "solved", "KEYS", "ACTIVE_TOL"]
