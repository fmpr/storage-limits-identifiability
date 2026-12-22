"""Classify executor solutions and certify local plan identification in windows whose steps may switch pieces.

Status decisions use rational arithmetic except for the LP implicit-equality test, with margins LP_ZERO and LP_POS.
The test requires exact certificates and raises Ambiguous when either certificate fails.

Reduced parametric QP
---------------------
The executor's states are eliminated with the dynamics, s = S a + c_s (S = kron(tril(ones(H)), B)), so one
executor call at plan u0 + dth is

    min_y  1/2 y'Q y + (c0 + Dc dth)'y      s.t.   C y <= d0 + Dd dth        (rows in the executor's key order)

with y = [a_0 .. a_{H-1}] (tracking) or [a; xi_lo; xi_hi] (bands). The objective is scaled by sigma, the smallest
integer making 2 rho sigma (and in bands 2 eps sigma) integral, so Q, C, Dc, Dd are integer matrices. Config
constants are read as the decimals they were written as (0.01 -> 1/100). The node
buffer kappa ||S y_a + c_s - sbar||^2 adds 2 kappa sigma S'S to the action block of Q and 2 kappa sigma S'(c_s - sbar)
to c0 (sigma also clears 2 kappa; Dc unchanged); per-region band widths enter only the band offsets. Every float datum (levels,
forecasts, plan, capacities, storage) is read as its exact binary value. Multipliers here are sigma times the executor's;
eliminating the dynamics leaves the inequality multipliers unchanged otherwise.

Step classification
-------------------
1. Rows: strong (executor multiplier >= 1e-6), clearly inactive (slack >= 1e-6), and the uncertainty set U (the rest).
2. Polish exactly: solve the KKT system on the strong rows over Q, add violated rows and drop negative-multiplier
   rows, changing only rows of U, until the point is an exact KKT point. Then
     strong = rows with multiplier > 0, W (truly weak) = rows with slack = 0 and multiplier = 0,
     near switch = rows of U with 0 < multiplier < 1e-6 or 0 < slack < 1e-6 (kept as they are, never snapped).
3. Certificate: with J the sensitivity of the strong-row system, check C_W J = Dd_W exactly. If it holds, z0 + t J dth
   with multipliers lam0 + t dlam is a KKT point of the strictly convex QP for every sufficiently small displacement
   t dth, so the solution is affine on a whole neighbourhood: "inert_cert". This argument needs LICQ only on the
   strong rows.
4. Otherwise enumerate T subset W (needs LICQ on strong + W, and |W| <= WMAX_ENUM). Piece T's cone is
   {dth : dlam_T dth >= 0, slack derivative of W \\ T >= 0}; it is incident iff the cone is not {0}. If some piece's
   first-action map differs, on its cone's span, from a full-dimensional piece's map: "switching" (witness kept).
   If none does: "inert_enum". Anything else: "unresolved" with a reason.
"""
from __future__ import annotations

import itertools
import math
import os
import sys
from dataclasses import dataclass, field
from fractions import Fraction as Fr

import clarabel
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from core import PRIMES, null_rational, rank_mod  # noqa: E402
from rhplan.executor import _validate_config, expand_plan  # noqa: E402
from rhplan.identify import _slacks  # noqa: E402

LAMBDA_MIN = 1e-6  # Cutoffs in executor units. They only define U; no status is decided by them.
SLACK_MIN = 1e-6
LP_ZERO, LP_POS = 1e-8, 1e-5  # LP implicit-equality margins (rows normalised, box |w| <= 1)
WMAX_ENUM = 8  # largest |W| enumerated exactly (2^8 rational KKT solves)
SMOOTH = ("smooth", "inert_cert", "inert_act", "inert_enum")


class Singular(Exception):
    """The KKT matrix of an active set is singular (LICQ fails on that set)."""


class Ambiguous(Exception):
    """An LP value fell between LP_ZERO and LP_POS, or an LP failed."""


def fr(v):
    """Exact binary value of a float."""
    return Fr(float(v))


def cfg_fr(v):
    """Decimal intent of a config constant: 0.01 -> 1/100."""
    return Fr(repr(float(v)))


# ---------------------------------------------------------------- exact linear algebra

def solve_exact(K, R):
    """Solve K X = R over Q. K: n x n integers (nested lists), R: n x d Fractions. Fraction-free Bareiss with row
    pivoting, then back-substitution. Raises Singular."""
    n = len(K)
    if n == 0:
        return []
    d = len(R[0])
    den = [math.lcm(*(R[i][j].denominator for i in range(n))) for j in range(d)]
    A = [[int(v) for v in K[i]] + [int(R[i][j] * den[j]) for j in range(d)] for i in range(n)]
    w = n + d
    prev = 1
    for k in range(n):
        p = next((i for i in range(k, n) if A[i][k]), None)
        if p is None:
            raise Singular
        if p != k:
            A[k], A[p] = A[p], A[k]
        Ak, akk = A[k], A[k][k]
        for i in range(k + 1, n):
            Ai, z = A[i], A[i][k]
            if z:
                for j in range(k + 1, w):
                    Ai[j] = (akk * Ai[j] - z * Ak[j]) // prev
            else:
                for j in range(k + 1, w):
                    Ai[j] = akk * Ai[j] // prev
            Ai[k] = 0
        prev = akk
    X = [[None] * d for _ in range(n)]
    for i in range(n - 1, -1, -1):
        Ai = A[i]
        nzk = [k for k in range(i + 1, n) if Ai[k]]
        for j in range(d):
            s = Fr(Ai[n + j])
            for k in nzk:
                s -= Ai[k] * X[k][j]
            X[i][j] = s / Ai[i]
    return [[X[i][j] / den[j] for j in range(d)] for i in range(n)]


def rank_q(rows, ncols):
    """Rank over Q of a list of rows (entries converted to Fraction: null_rational would divide ints in floats)."""
    return ncols - len(null_rational([[Fr(v) for v in r] for r in rows], ncols)) if len(rows) else 0


def certified_kernel(rows, ncols):
    """Exact kernel of a rational matrix, cheaply: rows independent mod a prime are independent over Q, so the
    kernel K of those rows contains the true kernel; K is then checked against every other row over Q (integer
    dot products). If a check fails, the full rational null space is computed. Returns (K, certified_by_selection)."""
    if not len(rows):
        return [[Fr(int(i == j)) for j in range(ncols)] for i in range(ncols)], True
    idx = independent_rows(rows, ncols)
    K = null_rational([[Fr(v) for v in rows[i]] for i in idx], ncols)
    if not K:
        return K, True

    def ints(v):
        v = [Fr(x) for x in v]
        den = math.lcm(*(x.denominator for x in v))
        return [int(x * den) for x in v]

    Ki = [ints(k) for k in K]
    chosen = set(idx)
    for i, row in enumerate(rows):
        if i in chosen:
            continue
        ri = ints(row)
        nz = [j for j in range(ncols) if ri[j]]
        if any(sum(ri[j] * k[j] for j in nz) for k in Ki):
            return null_rational([[Fr(v) for v in r] for r in rows], ncols), False
    return K, True


def mod_p(rows, ncols, p):
    """A rational matrix (list of rows) reduced mod p, as an int64 array."""
    out = np.zeros((len(rows), ncols), dtype=np.int64)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            v = Fr(v)
            if v.denominator % p == 0:
                raise ZeroDivisionError(f"denominator divisible by {p}")
            out[i, j] = (v.numerator % p) * pow(v.denominator % p, p - 2, p) % p
    return out


def pivots_mod(A, p):
    """Pivot columns of the row echelon form of the integer matrix A mod p."""
    A = np.array(A, dtype=np.int64) % p
    m, n = A.shape
    r, piv = 0, []
    for c in range(n):
        if r == m:
            break
        nz = np.flatnonzero(A[r:, c])
        if nz.size == 0:
            continue
        i = r + int(nz[0])
        if i != r:
            A[[r, i]] = A[[i, r]]
        A[r] = (A[r] * pow(int(A[r, c]), p - 2, p)) % p
        f = A[:, c].copy()
        f[r] = 0
        rows = np.flatnonzero(f)
        if rows.size:
            A[rows] = (A[rows] - (f[rows, None] * A[r][None, :]) % p) % p
        piv.append(c)
        r += 1
    return piv


def independent_rows(rows, ncols):
    """Indices of rows that are linearly independent over Q (independent mod some prime, the prime giving the
    largest rank). If no prime reaches the rational rank, the kernel computed from them is a superset of the true
    one, which only under-reports identification."""
    if not len(rows):
        return []
    best = []
    for p in PRIMES:
        piv = pivots_mod(mod_p(rows, ncols, p).T, p)
        if len(piv) > len(best):
            best = piv
    return best


def matvec(A, v):
    """Integer matrix (numpy) times a vector of Fractions."""
    out = []
    for i in range(A.shape[0]):
        nz = np.flatnonzero(A[i])
        out.append(sum((int(A[i, j]) * v[j] for j in nz), Fr(0)))
    return out


# ---------------------------------------------------------------- the reduced parametric QP

@dataclass
class PQP:
    Q: np.ndarray  # (n, n) int64, positive definite
    c0: list  # n Fractions
    Dc: np.ndarray  # (n, d) int64
    C: np.ndarray  # (mc, n) int64
    d0: list  # mc Fractions
    Dd: np.ndarray  # (mc, d) int64
    obs: np.ndarray  # observed variables (the first-stage actions)
    sigma: Fr = Fr(1)
    offsets: dict = field(default_factory=dict)  # Executor row key -> (row slice, shape); empty for hand-built fixtures
    rowmap: dict = field(default_factory=dict)  # Executor row key -> original flat row index of each KEPT row of that block (only for a
    # block with released rows, which are physically deleted: the slice is then shorter than prod(shape))

    def __post_init__(self):
        self.Q, self.C = np.asarray(self.Q, np.int64), np.asarray(self.C, np.int64)
        self.Dc, self.Dd = np.asarray(self.Dc, np.int64), np.asarray(self.Dd, np.int64)
        self.n, self.mc, self.d = self.Q.shape[0], self.C.shape[0], self.Dc.shape[1]
        self.c0 = [Fr(v) for v in self.c0]
        self.d0 = [Fr(v) for v in self.d0]
        self.nz = [np.flatnonzero(self.C[i]) for i in range(self.mc)]
        # Rows that fix one variable (bound rows a_lo, a_hi, xi_lo, xi_hi): eliminated before the KKT solve.
        self.single = [int(z[0]) if z.size == 1 and abs(self.C[i, z[0]]) == 1 else -1 for i, z in enumerate(self.nz)]

    def slacks(self, y, Jy=None):
        """Exact slacks d0 - C y of every row, and (with Jy) their derivatives Dd - C Jy."""
        sl = [self.d0[i] - sum((int(self.C[i, v]) * y[v] for v in self.nz[i]), Fr(0)) for i in range(self.mc)]
        if Jy is None:
            return sl, None
        dsl = [[int(self.Dd[i, j]) - sum((int(self.C[i, v]) * Jy[v][j] for v in self.nz[i]), Fr(0))
                for j in range(self.d)] for i in range(self.mc)]
        return sl, dsl

    def row_slack_deriv(self, i, Jy):
        return [int(self.Dd[i, j]) - sum((int(self.C[i, v]) * Jy[v][j] for v in self.nz[i]), Fr(0))
                for j in range(self.d)]


@dataclass
class KKT:
    y: list  # n Fractions
    lam: dict  # row -> multiplier (this problem's units)
    Jy: list | None  # n x d Fractions
    dlam: dict | None  # row -> d Fractions


def kkt(P: PQP, A, deriv=True) -> KKT:
    """Exact KKT solve with the rows A held as equalities. Raises Singular if LICQ fails on A."""
    A = sorted(set(A))
    fixed, gen = {}, []
    for i in A:
        v = P.single[i]
        if v >= 0:
            if v in fixed:
                raise Singular  # two bound rows on one variable
            fixed[v] = i
        else:
            gen.append(i)
    free = [v for v in range(P.n) if v not in fixed]
    fx = sorted(fixed)
    d = P.d if deriv else 0
    yfix = {v: P.d0[fixed[v]] / int(P.C[fixed[v], v]) for v in fx}
    dyfix = {v: [Fr(int(P.Dd[fixed[v], j]), int(P.C[fixed[v], v])) for j in range(d)] for v in fx}
    nf, ng = len(free), len(gen)
    K = np.zeros((nf + ng, nf + ng), dtype=np.int64)
    if nf:
        K[:nf, :nf] = P.Q[np.ix_(free, free)]
    if nf and ng:
        Cg = P.C[np.ix_(gen, free)]
        K[:nf, nf:] = Cg.T
        K[nf:, :nf] = Cg
    R = []
    for v in free:
        qn = [u for u in fx if P.Q[v, u]]
        R.append([-(P.c0[v] + sum((int(P.Q[v, u]) * yfix[u] for u in qn), Fr(0)))]
                 + [-(int(P.Dc[v, j]) + sum((int(P.Q[v, u]) * dyfix[u][j] for u in qn), Fr(0))) for j in range(d)])
    for g in gen:
        cn = [u for u in fx if P.C[g, u]]
        R.append([P.d0[g] - sum((int(P.C[g, u]) * yfix[u] for u in cn), Fr(0))]
                 + [int(P.Dd[g, j]) - sum((int(P.C[g, u]) * dyfix[u][j] for u in cn), Fr(0)) for j in range(d)])
    X = solve_exact(K.tolist(), R) if nf + ng else []
    y = [None] * P.n
    Jy = [None] * P.n if deriv else None
    for v in fx:
        y[v] = yfix[v]
        if deriv:
            Jy[v] = dyfix[v]
    for a, v in enumerate(free):
        y[v] = X[a][0]
        if deriv:
            Jy[v] = X[a][1:]
    lam = {g: X[nf + b][0] for b, g in enumerate(gen)}
    dlam = {g: X[nf + b][1:] for b, g in enumerate(gen)} if deriv else None
    # Bound-row multipliers from stationarity of the fixed variable: (Qy + c)_v + sum_g C_gv lam_g + C_iv lam_i = 0.
    for v in fx:
        i = fixed[v]
        k = int(P.C[i, v])
        qn = np.flatnonzero(P.Q[v])
        gn = [g for g in gen if P.C[g, v]]
        grad = P.c0[v] + sum((int(P.Q[v, u]) * y[u] for u in qn), Fr(0)) + sum((int(P.C[g, v]) * lam[g] for g in gn), Fr(0))
        lam[i] = -grad / k
        if deriv:
            dlam[i] = [-(int(P.Dc[v, j]) + sum((int(P.Q[v, u]) * Jy[u][j] for u in qn), Fr(0))
                         + sum((int(P.C[g, v]) * dlam[g][j] for g in gn), Fr(0))) / k for j in range(d)]
    return KKT(y=y, lam=lam, Jy=Jy, dlam=dlam)


# ---------------------------------------------------------------- the executor as a reduced PQP


def network_pqp(inst, cfg, s, x, u, drop=(), release=None) -> PQP:
    """Express the executor at (s, x_forecast, u) as a reduced PQP with rows ordered as in res.active.
    drop: row keys to leave out (the bound-relaxation control drops "s_lo", "s_hi").
    release: {key: nodes} (key "s_lo" or "s_hi"): the rows of those nodes, at every horizon day, are physically deleted from
    the system because a finite right-hand side can change exact certification. The block keeps its key and shape.
    P.rowmap[key] lists the original flat row index of each kept row. The outlet-reserve controls release interior
    rows, outlet ceilings or outlet floors one type at a time."""
    p = _validate_config(cfg)
    H, L = p["H"], p["L"]
    bands = p["mode"] == "bands"
    Bf, Phif = np.asarray(inst.B, float), np.asarray(inst.Phi, float)
    B, Phi = np.rint(Bf).astype(np.int64), np.rint(Phif).astype(np.int64)
    assert np.array_equal(B, Bf) and np.array_equal(Phi, Phif)
    n, m = B.shape
    R = Phi.shape[0]
    nb = -(-H // L)
    d_u = nb * R
    rho, eps, Mlin, kap = (cfg_fr(p[k]) for k in ("rho", "eps", "M", "kappa"))
    # Band width per expanded plan row (k, r): a scalar is read as its decimal (0.1 -> 1/10); per-region
    # widths (regime sweep, band_rel x region reference total) are computed floats, read as their exact binary value.
    wr = [cfg_fr(p["w"])] * R if np.ndim(p["w"]) == 0 else [fr(v) for v in p["w"]]
    if len(wr) != R:
        raise ValueError(f"cfg.band_width has {len(wr)} entries, expected one per region ({R})")
    w = [wr[i % R] for i in range(H * R)]
    sigma = Fr(math.lcm((2 * rho).denominator, (2 * eps).denominator if bands else 1, (2 * kap).denominator))
    S = np.kron(np.tril(np.ones((H, H), dtype=np.int64)), B)  # (H n, H m)
    Pt = np.kron(np.eye(H, dtype=np.int64), Phi)  # (H R, H n)
    E = np.zeros((H * R, d_u), dtype=np.int64)
    for k in range(H):
        E[k * R:(k + 1) * R, (k // L) * R:(k // L + 1) * R] = np.eye(R, dtype=np.int64)
    s0 = [fr(v) for v in np.asarray(s, float)]
    xf = np.asarray(x, float)
    c_s, cum = [], [Fr(0)] * n
    for k in range(H):
        cum = [cum[i] + fr(xf[k, i]) for i in range(n)]
        c_s += [s0[i] + cum[i] for i in range(n)]
    t0 = [fr(v) for v in expand_plan(u, cfg, R).ravel()]
    na, nxi = H * m, H * R
    ny = na + (2 * nxi if bands else 0)
    twoS = 2 * sigma
    assert twoS.denominator == 1 and (twoS * rho).denominator == 1 and (not bands or (twoS * eps).denominator == 1)
    assert (twoS * kap).denominator == 1
    if not bands:
        PS = Pt @ S
        Q = int(twoS) * (PS.T @ PS) + int(twoS * rho) * np.eye(na, dtype=np.int64)
        v = [a - b for a, b in zip(matvec(Pt, c_s), t0)]
        c0 = [twoS * val for val in matvec(PS.T, v)]
        Dc = -int(twoS) * (PS.T @ E)
    else:
        Q = np.diag(np.r_[np.full(na, int(twoS * rho)), np.full(2 * nxi, int(twoS * eps))]).astype(np.int64)
        c0 = [Fr(0)] * na + [sigma * Mlin] * (2 * nxi)
        Dc = np.zeros((ny, d_u), dtype=np.int64)
    if kap:
        # Node buffer kappa ||S a + c_s - sbar||^2: Hessian 2 kappa S'S on the actions, linear term
        # 2 kappa S'(c_s - sbar); no plan dependence, so Dc is unchanged. sbar is the executor's float fbuf * storage.
        sbar = [fr(v) for v in np.tile(float(p["fbuf"]) * np.asarray(inst.storage, float), H)]
        Q = Q.copy()
        Q[:na, :na] += int(twoS * kap) * (S.T @ S)
        lin = matvec(S.T, [a - b for a, b in zip(c_s, sbar)])
        c0 = [c + twoS * kap * l for c, l in zip(c0[:na], lin)] + list(c0[na:])

    def blk(*parts):
        out = np.zeros((parts[0][1].shape[0], ny), dtype=np.int64)
        for col, mat in parts:
            out[:, col:col + mat.shape[1]] = mat
        return out

    Ia, Ix = np.eye(na, dtype=np.int64), np.eye(nxi, dtype=np.int64)
    cap = [fr(v) for v in np.tile(np.asarray(inst.capacity, float), H)]
    sto = [fr(v) for v in np.tile(np.asarray(inst.storage, float), H)]
    zr = lambda k: np.zeros((k, d_u), dtype=np.int64)  # noqa: E731
    blocks = [
        ("a_lo", blk((0, -Ia)), [Fr(0)] * na, zr(na), (H, m)),
        ("a_hi", blk((0, Ia)), cap, zr(na), (H, m)),
        ("s_lo", blk((0, -S)), list(c_s), zr(H * n), (H, n)),
        ("s_hi", blk((0, S)), [a - b for a, b in zip(sto, c_s)], zr(H * n), (H, n)),
    ]
    if bands:
        PS = Pt @ S
        Pcs = matvec(Pt, c_s)
        blocks += [
            ("b_lo", blk((0, -PS), (na, -Ix)), [wi - t + pc for wi, t, pc in zip(w, t0, Pcs)], -E, (H, R)),
            ("b_hi", blk((0, PS), (na + nxi, -Ix)), [t + wi - pc for wi, t, pc in zip(w, t0, Pcs)], E.copy(), (H, R)),
            ("xi_lo", blk((na, -Ix)), [Fr(0)] * nxi, zr(nxi), (H, R)),
            ("xi_hi", blk((na + nxi, -Ix)), [Fr(0)] * nxi, zr(nxi), (H, R)),
        ]
    blocks = [blk_ for blk_ in blocks if blk_[0] not in drop]
    rowmap = {}
    for rk, nodes in (release or {}).items():
        if rk not in ("s_lo", "s_hi") or rk in drop:
            raise ValueError(f"release is defined for the node rows s_lo / s_hi that are present, got {rk!r}")
        nodes = {int(v) for v in nodes}
        for i, blk_ in enumerate(blocks):
            if blk_[0] == rk:
                keep = np.array([r_ for r_ in range(blk_[1].shape[0]) if r_ % n not in nodes], dtype=np.int64)
                rowmap[rk] = keep
                blocks[i] = (blk_[0], blk_[1][keep], [blk_[2][r_] for r_ in keep], blk_[3][keep], blk_[4])
    offsets, start = {}, 0
    for key, Cb, _, _, shape in blocks:
        offsets[key] = (slice(start, start + Cb.shape[0]), shape)
        start += Cb.shape[0]
    return PQP(Q=Q, c0=c0, Dc=Dc, C=np.vstack([b[1] for b in blocks]), d0=sum((b[2] for b in blocks), []),
               Dd=np.vstack([b[3] for b in blocks]), obs=np.arange(m), sigma=sigma, offsets=offsets, rowmap=rowmap)


def initial_sets(P: PQP, inst, cfg, u, res):
    """Find strong rows and the uncertainty set U from the executor result."""
    p = _validate_config(cfg)
    sl = _slacks(inst, p, expand_plan(u, cfg, inst.n_regions), res)
    strong, U = [], []
    for key, (slc, _) in P.offsets.items():
        idx = np.arange(slc.start, slc.stop)
        act = np.asarray(res.active[key], bool).ravel()
        lam = np.asarray(res.multipliers[key], float).ravel()
        s = np.asarray(sl[key], float).ravel()
        if key in P.rowmap:  # released rows were deleted: keep only the rows that are still in the system
            kp = P.rowmap[key]
            act, lam, s = act[kp], lam[kp], s[kp]
            idx = idx[:len(kp)]
        strong += idx[act & (lam >= LAMBDA_MIN)].tolist()
        U += idx[(act & (lam < LAMBDA_MIN)) | (~act & (s < SLACK_MIN))].tolist()
    return strong, U


def masks(P: PQP, rows):
    """Row set -> {key: bool array of the shape used by the executor}."""
    rows = set(rows)
    out = {}
    for key, (sl, shape) in P.offsets.items():
        flat = np.zeros(int(np.prod(shape)), bool)
        pos = np.arange(sl.start, sl.stop)
        orig = P.rowmap[key] if key in P.rowmap else np.arange(len(pos))  # deleted rows stay False
        flat[orig] = [int(i) in rows for i in pos]
        out[key] = flat.reshape(shape)
    return out


def row_key(P: PQP, i):
    for key, (sl, shape) in P.offsets.items():
        if sl.start <= i < sl.stop:
            o = int(P.rowmap[key][i - sl.start]) if key in P.rowmap else i - sl.start
            k, j = divmod(o, shape[1])
            return key, int(k), int(j)
    return "row", 0, int(i)


# ---------------------------------------------------------------- cones

def _round_into(basis, target):
    """A rational point of span(basis) close to the float vector target (least-squares coefficients, read exactly)."""
    Bf = np.array([[float(v) for v in b] for b in basis]).T
    c = np.linalg.lstsq(Bf, np.asarray(target, float), rcond=None)[0]
    return [sum((Fr(float(ck)) * b[l] for ck, b in zip(c, basis) if ck), Fr(0)) for l in range(len(basis[0]))]


def certify_split(A, implicit, Wn, pt):
    """Exact certificates for the LP's split of the rows of the cone {w : A w >= 0} (A rational, k x r).

    * Farkas: y >= 0 with y'A = 0 and y_i > 0 on every row declared implicit, so each of them is an implicit equality.
    * Interior: w in null(A_implicit) with A_i w > 0 on every other row, so none of them is.
    Both are found from float LPs, rounded into the exact subspaces, and checked over Q. Raises Ambiguous when either
    check fails. An LP value below LP_ZERO does not establish an implicit equality."""
    k, r = len(A), len(A[0]) if A else 0
    imp = set(implicit)
    live_imp = [i for i in imp if any(A[i])]
    if live_imp:
        Af = np.array([[float(v) for v in row] for row in A])
        nrm = np.linalg.norm(Af, axis=1)
        nrm[nrm == 0] = 1.0
        res = linprog(np.zeros(k), A_eq=(Af / nrm[:, None]).T, b_eq=np.zeros(r),
                      bounds=[(1, None) if i in imp else (0, None) for i in range(k)], method="highs")
        if res.status != 0:
            raise Ambiguous("no Farkas certificate for the implicit equalities")
        y = res.x / nrm
        sp = [i for i in range(k) if y[i] > 1e-12 * max(1.0, float(np.max(y)))]
        Z = null_rational([[A[i][l] for i in sp] for l in range(r)], len(sp))
        z = _round_into(Z, y[sp]) if Z else None
        zz = dict(zip(sp, z)) if z else {}
        if z is None or any(v < 0 for v in z) or any(zz.get(i, 0) <= 0 for i in live_imp):
            raise Ambiguous("Farkas certificate failed the exact check")
    others = [i for i in range(k) if i not in imp]
    if others:
        if not Wn:
            raise Ambiguous("non-implicit rows but the implicit rows leave only {0}")
        w = _round_into(Wn, pt)
        if any(sum((A[i][m] * w[m] for m in range(r) if A[i][m]), Fr(0)) <= 0 for i in others):
            raise Ambiguous("interior witness failed the exact check")
        return w
    return None


def cone_span(rows, d, K=None, interior=False):
    """Span of the cone {v = K w : rows . v >= 0} (K a basis, list of d-vectors; None = the whole space).

    Implicit equalities are detected on the cone restricted to span K (one LP per row, maximising the row over the
    cone with |w| <= 1), so implicit equalities created by the intersection are found (for example, the positive orthant
    meets ker[1, 1] only at 0). The LP split is then certified exactly (certify_split); an uncertified split raises
    Ambiguous. Returns a rational basis (list of d-vectors; [] means the cone is {0}) and, with interior=True, a float
    point in the cone's relative interior."""
    if K is None:
        K = [[Fr(int(i == j)) for j in range(d)] for i in range(d)]
    r = len(K)
    if r == 0:
        return ([], None) if interior else []
    RK = [[sum((row[l] * K[mm][l] for l in range(d) if row[l] and K[mm][l]), Fr(0)) for mm in range(r)]
          for row in rows]
    implicit, pt = [], np.zeros(r)
    if RK:
        A = np.array([[float(v) for v in row] for row in RK])
        nrm = np.linalg.norm(A, axis=1)
        live = nrm > 0
        An = A[live] / nrm[live, None]
        for i, row in enumerate(RK):
            if not live[i]:
                implicit.append(i)
                continue
            res = linprog(-A[i] / nrm[i], A_ub=-An, b_ub=np.zeros(An.shape[0]), bounds=[(-1, 1)] * r, method="highs")
            if res.status != 0:
                raise Ambiguous(f"LP status {res.status}")
            val = -res.fun
            if val <= LP_ZERO:
                implicit.append(i)
            elif val < LP_POS:
                raise Ambiguous(f"LP value {val:.2e}")
            else:
                pt += res.x
    Wn = null_rational([RK[i] for i in implicit], r)
    w_ex = certify_split(RK, implicit, Wn, pt) if RK else None
    basis = [[sum((wv[mm] * K[mm][l] for mm in range(r) if wv[mm]), Fr(0)) for l in range(d)] for wv in Wn]
    if not interior:
        return basis
    if not basis:
        return basis, None
    if w_ex is not None:  # every non-implicit row is strictly positive on the certified witness
        Kf = np.array([[float(v) for v in k] for k in K]).T  # d x r
        return basis, Kf @ np.array([float(v) for v in w_ex])
    # Every row is an implicit equality: the cone is the subspace itself; any point of it is interior.
    Bf = np.array([[float(v) for v in b] for b in basis]).T
    return basis, Bf @ np.random.default_rng(0).standard_normal(len(basis))


# ---------------------------------------------------------------- step classification

@dataclass
class Piece:
    T: tuple  # weak rows held active
    Jobs: list  # first-action Jacobian on this piece (n_obs x d, Fractions)
    rows: list  # cone rows (k x d, Fractions): {dth : rows . dth >= 0}
    span: list  # rational basis of the cone's span
    full: bool
    Jy: list | None = None  # full sensitivity on this piece (validation uses it for safe radii)
    dlam: dict | None = None


@dataclass
class StepClass:
    status: str  # smooth | inert_cert | inert_enum | switching | unresolved
    reasons: tuple = ()
    strong: list = field(default_factory=list)
    weak: list = field(default_factory=list)
    U: list = field(default_factory=list)
    near: list = field(default_factory=list)  # (row, "multiplier" | "slack", value in executor units)
    licq_weak: bool | None = None  # LICQ on strong + W (mod-p full row rank certifies it)
    y: list | None = None
    Jy: list | None = None  # sensitivity of the strong-row system (the common one when inert)
    Jobs: list | None = None  # first-action rows of Jy
    lam: dict | None = None
    dlam: dict | None = None  # multiplier sensitivities of the strong-row system
    slack: list | None = None
    pieces: list | None = None
    witness: tuple | None = None
    basic_reduced: bool = False  # the strong set was reduced to a basic multiplier's support
    n_polish: int = 0
    n_enum: int = 0


def licq_certified(P: PQP, rows):
    """True if C[rows] has full row rank mod some prime (which certifies full rank over Q)."""
    rows = sorted(rows)
    if not rows:
        return True
    Cr = P.C[rows]
    return any(rank_mod(Cr, p) == len(rows) for p in PRIMES)


def classify(P: PQP, strong0, U, wmax=WMAX_ENUM, enumerate_inert=False) -> StepClass:
    U = sorted(set(U))
    Us = set(U)
    A = set(strong0)
    sc = StepClass(status="unresolved", U=U)
    sol = None
    for it in range(2 * len(U) + 3):
        try:
            sol = kkt(P, A, deriv=False)
        except Singular:
            # Dependent active rows: keep the point, move to a multiplier with independent support.
            B = basic_multiplier(P, A)
            if B is None:
                sc.reasons, sc.n_polish = (("licq_strong" if it == 0 else "licq_active"),), it + 1
                return sc
            A = set(B)
            sc.basic_reduced = True
            sol = kkt(P, A, deriv=False)
        sl, _ = P.slacks(sol.y)
        add = {i for i in range(P.mc) if i not in A and sl[i] < 0}
        drop = {i for i in A if sol.lam[i] < 0}
        if not add and not drop:
            break
        if (add | drop) - Us:
            sc.reasons, sc.n_polish = ("active_set",), it + 1
            return sc
        A = (A | add) - drop
    else:
        sc.reasons, sc.n_polish = ("polish",), 2 * len(U) + 3
        return sc
    sc.n_polish = it + 1
    strong = sorted(i for i in A if sol.lam[i] > 0)
    weak = sorted([i for i in A if sol.lam[i] == 0] + [i for i in range(P.mc) if i not in A and sl[i] == 0])
    sigma = P.sigma
    for i in U:
        if i in strong and sol.lam[i] < LAMBDA_MIN * sigma:
            sc.near.append((i, "multiplier", float(sol.lam[i] / sigma)))
        elif i not in A and 0 < sl[i] < SLACK_MIN:
            sc.near.append((i, "slack", float(sl[i])))
    final = kkt(P, strong, deriv=True)  # same point: rows dropped from A carry zero multipliers
    sc.strong, sc.weak, sc.y, sc.Jy, sc.lam, sc.slack = strong, weak, final.y, final.Jy, final.lam, sl
    sc.dlam = final.dlam
    sc.Jobs = [final.Jy[v] for v in P.obs]
    sc.licq_weak = licq_certified(P, strong + weak)
    if not weak:
        sc.status = "smooth"
        return sc
    cert = all(all(v == 0 for v in P.row_slack_deriv(i, final.Jy)) for i in weak)
    if cert and not enumerate_inert:
        sc.status = "inert_cert"
        return sc
    act = (not cert) and action_certificate(P, strong, weak, final.Jy)  # needs LICQ on S + W2 only
    if act and (not enumerate_inert or not sc.licq_weak or len(weak) > wmax):
        sc.status = "inert_act"
        return sc
    if not sc.licq_weak:
        if cert:
            sc.status = "inert_cert"
            return sc
        sc.reasons = ("licq_weak",)
        return sc
    if len(weak) > wmax:
        if cert:
            sc.status = "inert_cert"
            return sc
        sc.reasons = ("enum_cap",)
        return sc
    try:
        pieces, witness, ref, n = enumerate_pieces(P, strong, weak)
    except Ambiguous as e:
        if cert:
            sc.status = "inert_cert"
            return sc
        sc.reasons = ("lp_ambiguous", str(e))
        return sc
    sc.pieces, sc.witness, sc.n_enum = pieces, witness, n
    if cert:
        sc.status = "inert_cert"
        if witness is not None:  # cannot happen: the certificate proves one affine piece
            raise AssertionError("certificate holds but enumeration found a switching witness")
    elif pieces is None:
        sc.reasons = ("no_full_piece",)
    elif witness is not None:
        if act:  # cannot happen: the action certificate proves one action map
            raise AssertionError("action certificate holds but enumeration found a switching witness")
        sc.status = "switching"
    elif act:
        sc.status = "inert_act"  # enumerated for validation; the certificate and the enumeration agree
    else:
        # One affine action map on every piece, but the strong-row system need not be one of the pieces:
        # report the full-dimensional piece's map.
        sc.status, sc.Jobs = "inert_enum", ref.Jobs
    return sc


def basic_multiplier(P: PQP, A):
    """Strong rows A are linearly dependent (singular KKT). Rows of A independent mod a prime fix the same point if
    every row of A is then exactly active; a vertex of {lam >= 0 on A : Q y + c + C_A' lam = 0} (float simplex) has
    independent support B, re-solved and checked over Q (same y, lam_B >= 0). Returns B, or None if any step fails.
    Rows of A outside B stay exactly active with zero multiplier, so classify() treats them as weak."""
    A = sorted(A)
    idx = independent_rows([P.C[i].tolist() for i in A], P.n)
    try:
        sol = kkt(P, [A[k] for k in idx], deriv=False)
    except Singular:
        return None
    sl, _ = P.slacks(sol.y)
    if any(sl[i] != 0 for i in A):
        return None
    g = [-(P.c0[v] + sum((int(P.Q[v, u]) * sol.y[u] for u in np.flatnonzero(P.Q[v])), Fr(0))) for v in range(P.n)]
    res = linprog(np.zeros(len(A)), A_eq=P.C[A].T.astype(float), b_eq=np.array([float(v) for v in g]),
                  bounds=[(0, None)] * len(A), method="highs-ds")
    if res.status != 0:
        return None
    lam = res.x
    B = [A[k] for k in range(len(A)) if lam[k] > 1e-12 * max(1.0, float(np.max(lam)))]
    try:
        solB = kkt(P, B, deriv=False)
    except Singular:
        return None
    if solB.y != sol.y or any(solB.lam[i] < 0 for i in B):
        return None
    return B


def _responses(P: PQP, strong, rows):
    """M_S C_rows': displacement of every variable when each row is forced (strong-row system), over Q."""
    aux = PQP(Q=P.Q, c0=P.c0, Dc=-P.C[rows].T, C=P.C, d0=P.d0, Dd=np.zeros((P.mc, len(rows)), dtype=np.int64),
              obs=P.obs, sigma=P.sigma, offsets=P.offsets, rowmap=P.rowmap)
    return kkt(aux, strong, deriv=True).Jy


def action_certificate(P: PQP, strong, weak, Jy):
    """Certify that the observed (first-action) map is one linear map, O J_S, on every piece.

    Split W: W1 = rows that stay exactly active under the strong-row sensitivity (C_i J_S = Dd_i), W2 = the rest,
    and let R = M_S C_W2' (variables moved by forcing W2). Require, over Q:
      (b) C_W1 R = 0   (forcing W2 moves no W1 slack; offending W1 rows are moved to W2 and R recomputed),
      (a) O R = 0      (forcing W2 moves no observed variable),
      (c) LICQ on S + W2 (certified mod p), so {C_S dz = Dd_S dth, C_W2 dz <= Dd_W2 dth} is feasible for every dth.
    Proof: the QP over S + W2 for the direction has a KKT solution dz = J_S dth - R mu, mu >= 0. By (b) every W1 row
    satisfies C_i dz = Dd_i dth, so it is active with multiplier 0, and dz with these multipliers is a KKT point of the
    full directional QP; hence z0 + t dz solves the perturbed QP for small t, and O dz = O J_S dth by (a). W2 empty is
    the full certificate; LICQ is needed on S + W2 only. The full solution may still switch."""
    W1 = [i for i in weak if all(v == 0 for v in P.row_slack_deriv(i, Jy))]
    W2 = [i for i in weak if i not in W1]
    while W2:
        R = _responses(P, strong, W2)
        coupled = [i for i in W1 if any(sum((int(P.C[i, v]) * R[v][j] for v in P.nz[i]), Fr(0)) != 0
                                         for j in range(len(W2)))]
        if not coupled:
            break
        W1 = [i for i in W1 if i not in coupled]
        W2 = sorted(W2 + coupled)
    if not W2:
        return True
    if not licq_certified(P, list(strong) + W2):
        return False
    return all(v == 0 for o in P.obs for v in R[o])


def enumerate_pieces(P: PQP, strong, weak):
    """All incident pieces T subset W (LICQ on strong + W assumed, so every KKT matrix here is nonsingular and
    the pieces cover a neighbourhood). Returns (pieces, witness, reference full piece, n_solved)."""
    pieces = []
    n = 0
    for r in range(len(weak) + 1):
        for T in itertools.combinations(weak, r):
            sol = kkt(P, list(strong) + list(T), deriv=True)
            n += 1
            rows = [sol.dlam[i] for i in T] + [P.row_slack_deriv(i, sol.Jy) for i in weak if i not in T]
            span = cone_span(rows, P.d)
            if not span:
                continue
            pieces.append(Piece(T=T, Jobs=[sol.Jy[v] for v in P.obs], rows=rows, span=span, full=len(span) == P.d,
                                Jy=sol.Jy, dlam=sol.dlam))
    full = [pc for pc in pieces if pc.full]
    if not full:
        return None, None, None, n
    ref = full[0]
    for pc in pieces:
        diff = [[sum(((a - b) * v[j] for j, (a, b) in enumerate(zip(ra, rb))), Fr(0)) for v in pc.span]
                for ra, rb in zip(pc.Jobs, ref.Jobs)]
        if any(x != 0 for row in diff for x in row):
            return pieces, (ref.T, pc.T), ref, n
    return pieces, None, ref, n


def common_rows(pieces):
    """First-action rows whose Jacobian row is identical on every piece: what the step reveals whatever piece the
    neighbourhood point falls in (the conservative fallback for a switching step)."""
    keep = [i for i in range(len(pieces[0].Jobs)) if all(pc.Jobs[i] == pieces[0].Jobs[i] for pc in pieces)]
    return [pieces[0].Jobs[i] for i in keep], keep


# ---------------------------------------------------------------- windows

def sources(E):
    """For each column of a selection matrix E (d_u x dim), the plan entry it feeds, or -1."""
    return [int(np.flatnonzero(E[:, c])[0]) if E[:, c].any() else -1 for c in range(E.shape[1])]


def lift(rows, src):
    """rows (k x d_u) composed with a selection: (k x dim), column c = row[src[c]]."""
    return [[row[s] if s >= 0 else Fr(0) for s in src] for row in rows]


def window_identification(models, Es, interior=False):
    """Exact identification of the current plan at the given observation.

    models[j]: list of pieces (Jobs, rows) for step j; a step affine near its point is one piece with no rows, a
    dropped step is one piece with no Jobs rows. Es[j]: (d_u x dim) selections, Es[0] the current plan.
      N      = union over sigma of ker M_sigma intersect C_sigma
      d_cur  = d_u - rank(E0 span N)     (identified current-plan functionals)
      d_lb   = d_u - rank(E0 span union ker M_sigma)   (cone-free lower bound; valid with complete pieces)
    Returns a dict with d_cur, d_lb, the basis of identified functionals I_cur, the number of combinations and,
    with interior=True, one relative-interior ray per nonzero sigma-cone (for one-sided finite differences)."""
    d_u, dim = Es[0].shape
    srcs = [sources(E) for E in Es]
    src0 = [int(np.flatnonzero(Es[0][k])[0]) for k in range(d_u)]
    lifted = [[(lift(J, s), lift(rw, s)) for J, rw in pcs] for pcs, s in zip(models, srcs)]
    spans, kers, rays = [], [], []
    ncomb = 0
    for sigma in itertools.product(*[range(len(m)) for m in lifted]):
        ncomb += 1
        M = [row for j, k in enumerate(sigma) for row in lifted[j][k][0]]
        rows = [row for j, k in enumerate(sigma) for row in lifted[j][k][1]]
        K, _ = certified_kernel(M, dim)  # rational kernel, checked against every row
        if not K:
            continue
        kers += K
        if interior:
            sp, ray = cone_span(rows, dim, K, interior=True)
            if sp:
                rays.append((sigma, ray, sp, rows))
        else:
            sp = cone_span(rows, dim, K)
        spans += sp
    proj = lambda vs: [[v[c] for c in src0] for v in vs]  # noqa: E731
    r_cur = rank_q(proj(spans), d_u)
    r_lb = rank_q(proj(kers), d_u)
    Icur = null_rational(proj(spans), d_u) if spans else [[Fr(int(i == j)) for j in range(d_u)] for i in range(d_u)]
    return dict(d_cur=d_u - r_cur, d_lb=d_u - r_lb, I_cur=Icur, n_combos=ncomb, rays=rays)


# ---------------------------------------------------------------- independent point solves (controls, validation)

def float_solve(P: PQP):
    """Interior-point solve of a reduced PQP at its base point: y, multipliers (problem units), slacks."""
    st = clarabel.DefaultSettings()
    st.verbose = False
    st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = 1e-11
    Q = sp.triu(sp.csc_matrix(P.Q.astype(float)), format="csc")
    solver = clarabel.DefaultSolver(Q, np.array([float(v) for v in P.c0]), sp.csc_matrix(P.C.astype(float)),
                                    np.array([float(v) for v in P.d0]), [clarabel.NonnegativeConeT(P.mc)], st)
    sol = solver.solve()
    y, lam = np.asarray(sol.x), np.asarray(sol.z)
    return y, lam, np.array([float(v) for v in P.d0]) - P.C.astype(float) @ y


def exact_point(P: PQP) -> StepClass:
    """Classify a PQP from scratch (float IPM start, exact polish): the exact optimum and its active structure,
    independent of the executor's numerical solution."""
    y, lam, sl = float_solve(P)
    thr = LAMBDA_MIN * float(P.sigma)
    strong = [i for i in range(P.mc) if lam[i] >= thr and sl[i] < SLACK_MIN]
    U = [i for i in range(P.mc) if i not in strong and (sl[i] < SLACK_MIN or lam[i] >= thr)]
    return classify(P, strong, U)
