"""Stress-test the paper's formal results in exact arithmetic on random active sets.

The executor QP is rebuilt independently from the paper's equations (eq:exec, eq:qp), and every
check is in exact rational arithmetic (python-flint). Held sets are drawn at random, not taken from simulated episodes,
so cases that episodes rarely reach (rank drops, one condition failing alone) are exercised.

Checks
  T1  Lemma 3 (adding one held row) and Proposition 2 (step-rank change, its if-and-only-ifs and the -1 condition),
      Remark 3 (limits on the first predicted level never raise the step rank). Also h a capacity row (extension).
  T2  Corollary 1 (window): under (i), ker M_A = ker M cap ker(q E_j); d_ex change in {0,1}; +1 iff (ii') and (iii).
  T3  Lemma 2 (one call without storage limits) and the structure used in its proof, Supplement C (held edges zero,
      free edges in col(B_free' Phi')).
  T4  Supplement Lemma C1 (two-step horizon): J1 = rho J0 (rho I + G G')^-1; plus the eigenvector chain in floating point.
  T5  Remark 4 (outlets): Supplement Lemma B1 (a), (b), the coefficient vectors, and d_ex <= 3R - 2 over windows.
  T6  Remark 1 (log alone): the one-node example's numbers.
Usage: python experiments/check_statements.py SEED N_TRIALS OUT_DIR [NMAX nodes, default 5]
"""
from __future__ import annotations

import itertools
import json
import os
import random
import sys
import time
from fractions import Fraction as Fr

import numpy as np
from flint import fmpq, fmpq_mat

# ---------------------------------------------------------------- exact linear algebra


def mat(rows, nr=None, nc=None):
    if nr is not None and nr == 0:
        return fmpq_mat(0, nc)
    return fmpq_mat([[fmpq(Fr(v).numerator, Fr(v).denominator) for v in r] for r in rows])


def zeros(r, c):
    return fmpq_mat(r, c)


def eye(n):
    M = fmpq_mat(n, n)
    for i in range(n):
        M[i, i] = 1
    return M


def hstack(A, B):
    r = A.nrows()
    M = fmpq_mat(r, A.ncols() + B.ncols())
    for i in range(r):
        for j in range(A.ncols()):
            M[i, j] = A[i, j]
        for j in range(B.ncols()):
            M[i, A.ncols() + j] = B[i, j]
    return M


def vstack(A, B):
    c = A.ncols() if A.nrows() else B.ncols()
    M = fmpq_mat(A.nrows() + B.nrows(), c)
    for i in range(A.nrows()):
        for j in range(c):
            M[i, j] = A[i, j]
    for i in range(B.nrows()):
        for j in range(c):
            M[A.nrows() + i, j] = B[i, j]
    return M


def rows_of(A, idx):
    M = fmpq_mat(len(idx), A.ncols())
    for a, i in enumerate(idx):
        for j in range(A.ncols()):
            M[a, j] = A[i, j]
    return M


def cols_of(A, idx):
    M = fmpq_mat(A.nrows(), len(idx))
    for i in range(A.nrows()):
        for b, j in enumerate(idx):
            M[i, b] = A[i, j]
    return M


def rank(A):
    if A.nrows() == 0 or A.ncols() == 0:
        return 0
    return A.rank()


def nullspace(A, n):
    """Basis of ker A (n columns), as an n x k matrix."""
    if A.nrows() == 0:
        return eye(n)
    R, r = A.rref()
    piv = []
    row = 0
    for j in range(n):
        if row < r and R[row, j] != 0:
            piv.append(j)
            row += 1
    free = [j for j in range(n) if j not in piv]
    Z = fmpq_mat(n, len(free))
    for b, f in enumerate(free):
        Z[f, b] = 1
        for i, pj in enumerate(piv):
            Z[pj, b] = -R[i, f]
    return Z


def is_zero(A):
    return all(A[i, j] == 0 for i in range(A.nrows()) for j in range(A.ncols()))


def eq(A, B):
    return A.nrows() == B.nrows() and A.ncols() == B.ncols() and is_zero(A - B)


def in_col(A, v):
    return rank(hstack(A, v)) == rank(A)


def in_row(A, w):
    return rank(vstack(A, w)) == rank(A)


def solve_any(A, b):
    """Some x with A x = b (assumes consistency), via rref of [A b]."""
    n = A.ncols()
    R, r = hstack(A, b).rref()
    x = fmpq_mat(n, 1)
    row = 0
    for j in range(n):
        if row < r and R[row, j] != 0:
            x[j, 0] = R[row, n]
            row += 1
    assert eq(A * x, b)
    return x


def subspace_dim(B):
    return rank(B) if B.ncols() else 0


# ---------------------------------------------------------------- the executor QP from the paper


class Net:
    def __init__(self, n, R, region, edges, H, rho, kappa):
        self.n, self.R, self.H, self.rho, self.kappa = n, R, H, Fr(rho), Fr(kappa)
        self.edges = edges  # list of (tail, head or None)
        self.m = len(edges)
        B = [[0] * self.m for _ in range(n)]
        for e, (t, h) in enumerate(edges):
            B[t][e] -= 1
            if h is not None:
                B[h][e] += 1
        self.Bl = B
        self.B = mat(B)
        self.region = region
        self.Phi = mat([[1 if region[v] == r else 0 for v in range(n)] for r in range(R)])
        m, N = self.m, self.m * H
        self.N = N
        # S_k: n x N, blocks j <= k equal B
        self.S = []
        for k in range(H):
            S = fmpq_mat(n, N)
            for j in range(k + 1):
                for v in range(n):
                    for e in range(m):
                        S[v, j * m + e] = B[v][e]
            self.S.append(S)
        Q = eye(N) * fmpq(2 * self.rho.numerator, self.rho.denominator)
        PhiTPhi = self.Phi.transpose() * self.Phi
        kap = fmpq(self.kappa.numerator, self.kappa.denominator)
        for k in range(H):
            St = self.S[k].transpose()
            Q = Q + (St * PhiTPhi * self.S[k]) * 2 + (St * self.S[k]) * (2 * kap)
        self.Q = Q
        D = fmpq_mat(N, H * R)
        for k in range(H):
            blk = (self.S[k].transpose() * self.Phi.transpose()) * (-2)
            for i in range(N):
                for r in range(R):
                    D[i, k * R + r] = blk[i, r]
        self.D = D
        # constraint rows with keys
        self.keys, rows = [], []
        for k in range(H):
            for e in range(m):
                v = [0] * N
                v[k * m + e] = -1
                self.keys.append(("a_lo", k, e)); rows.append(v)
                v = [0] * N
                v[k * m + e] = 1
                self.keys.append(("a_hi", k, e)); rows.append(v)
        for k in range(H):
            for v_ in range(n):
                srow = [self.S[k][v_, j] for j in range(N)]
                self.keys.append(("s_lo", k, v_)); rows.append([-x for x in srow])
                self.keys.append(("s_hi", k, v_)); rows.append(list(srow))
        self.C = fmpq_mat([[fmpq(x) if not isinstance(x, fmpq) else x for x in r] for r in rows])
        self.O = fmpq_mat(m, N)
        for e in range(m):
            self.O[e, e] = 1

    def T(self, A):
        if not A:
            return self.Q.inv()
        Z = nullspace(rows_of(self.C, A), self.N)
        if Z.ncols() == 0:
            return zeros(self.N, self.N)
        return Z * (Z.transpose() * self.Q * Z).inv() * Z.transpose()

    def J(self, A):
        return -(self.T(A) * self.D)

    def full_row_rank(self, A):
        return rank(rows_of(self.C, A)) == len(A) if A else True


NMAX = 5


def random_net(rng, n=None, R=None, H=None, kappa_zero=None, outlets_per_region=False):
    n = n or rng.randint(2, NMAX)
    R = R or rng.randint(1, min(3, n))
    n = max(n, R)
    region = list(range(R)) + [rng.randrange(R) for _ in range(n - R)]
    rng.shuffle(region)
    edges = set()
    for _ in range(rng.randint(1, 2 * n)):
        a, b = rng.sample(range(n), 2)
        edges.add((a, b))
    edges = sorted(edges)
    if outlets_per_region:
        for r in range(R):
            v = rng.choice([u for u in range(n) if region[u] == r])
            edges.append((v, None))
    else:
        for v in range(n):
            if rng.random() < 0.35:
                edges.append((v, None))
    H = H or rng.randint(1, 3)
    rho = rng.choice([Fr(1, 100), Fr(1, 10), Fr(1, 2), Fr(1), Fr(3)])
    if kappa_zero is None:
        kappa_zero = rng.random() < 0.5
    kappa = Fr(0) if kappa_zero else rng.choice([Fr(1, 1000), Fr(1, 10), Fr(1)])
    return Net(n, R, region, edges, H, rho, kappa)


def random_held(rng, net, p, allow=lambda key: True, tries=30):
    """Random held set, at most one bound per quantity, C_A of full row rank."""
    for _ in range(tries):
        A, seen = [], set()
        idx = list(range(len(net.keys)))
        rng.shuffle(idx)
        for i in idx:
            kind, k, x = net.keys[i]
            q = (kind[0], k, x)
            if q in seen or not allow(net.keys[i]) or rng.random() >= p:
                continue
            if net.full_row_rank(A + [i]):
                A.append(i)
                seen.add(q)
        return sorted(A)
    return []


# ---------------------------------------------------------------- T1: Lemma 3, Proposition 2, Remark 3


def t1(rng, stats, fails, h_kinds=("s_lo", "s_hi")):
    net = random_net(rng)
    Am = random_held(rng, net, rng.choice([0.05, 0.15, 0.3, 0.5]))
    cand = [i for i, key in enumerate(net.keys) if key[0] in h_kinds and i not in Am]
    rng.shuffle(cand)
    CAm = rows_of(net.C, Am)
    h_i = next((i for i in cand if rank(vstack(CAm, rows_of(net.C, [i]))) == len(Am) + 1), None)
    if h_i is None:
        stats["skip"] += 1
        return
    A = sorted(Am + [h_i])
    h = rows_of(net.C, [h_i]).transpose()  # N x 1
    T, TA = net.T(Am), net.T(A)
    hTh = (h.transpose() * T * h)[0, 0]
    Th = T * h
    J, JA = -(T * net.D), -(TA * net.D)
    ok_upd = hTh > 0 and eq(TA, T - Th * Th.transpose() * (1 / hTh)) and eq(JA, J - Th * (h.transpose() * J) * (1 / hTh))
    OJ, OJA = net.O * J, net.O * JA
    p, q = net.O * Th, h.transpose() * J
    c1, c2 = not in_col(OJ, p), not in_row(OJ, q)
    d = rank(OJA) - rank(OJ)
    cls = None
    if d == 1:
        ok = c1 and c2
    elif d == -1:
        ok = (not c1) and (not c2)
    else:
        ok = not (c1 and c2)
    minus_pred = None
    if not c1 and not c2:
        x = solve_any(OJ, p)
        minus_pred = (q * x)[0, 0] == hTh
        K = nullspace(OJ, OJ.ncols())
        if K.ncols():  # independence of the choice of x
            x2 = x + K * fmpq_mat([[rng.randint(-3, 3)] for _ in range(K.ncols())])
            ok = ok and ((q * x2)[0, 0] == hTh) == minus_pred
        ok = ok and (minus_pred == (d == -1))
    # eq:rankone
    ok_r1 = eq(OJA, OJ - p * q * (1 / hTh))
    # Remark 3: limit on the first predicted level
    key = net.keys[h_i]
    today = key[0] in ("s_lo", "s_hi") and key[1] == 0
    ok_today = True
    if today:
        ok_today = d <= 0 and rank(vstack(OJ, OJA)) == rank(OJ)
        stats["today"] += 1
    cls = ("+1" if d == 1 else "-1" if d == -1 else "0") + ("" if not today else "_today")
    stats["cls_" + "".join(h_kinds[0][0]) + "_" + cls] += 1
    stats["cond_" + ("i" if c1 else "-") + ("ii" if c2 else "--")] += 1
    allok = ok_upd and ok and ok_r1 and ok_today
    stats["n"] += 1
    if not allok:
        fails.append(dict(test="T1", h_kinds=list(h_kinds), n=net.n, R=net.R, H=net.H, rho=str(net.rho),
                          kappa=str(net.kappa), edges=net.edges, region=net.region, Am=[net.keys[i] for i in Am],
                          h=key, ok_upd=ok_upd, ok_prop=ok, ok_r1=ok_r1, ok_today=ok_today, d=d, c1=c1, c2=c2,
                          minus_pred=minus_pred))


# ---------------------------------------------------------------- windows


def window_M(net, blocks, Hp):
    """blocks[j] = O J_j (m x HR). Window entries: Hp + H - 1 targets of R each."""
    R, H = net.R, net.H
    W = (Hp + H - 1) * R
    rows = []
    M = fmpq_mat(0, W)
    for j, Bj in enumerate(blocks):
        Mj = fmpq_mat(Bj.nrows(), W)
        for i in range(Bj.nrows()):
            for c in range(Bj.ncols()):
                Mj[i, j * R + c] = Bj[i, c]
        M = vstack(M, Mj) if M.nrows() else Mj
    return M


def E_sel(net, j, Hp):
    R, H = net.R, net.H
    W = (Hp + H - 1) * R
    E = fmpq_mat(H * R, W)
    for c in range(H * R):
        E[c, j * R + c] = 1
    return E


def dex(net, M, Hp):
    du = net.H * net.R
    K = nullspace(M, M.ncols())
    return du - subspace_dim(E_sel(net, 0, Hp) * K), K


def t2(rng, stats, fails):
    net = random_net(rng, H=rng.randint(2, 3))
    Hp = rng.randint(2, 4)
    sets = [random_held(rng, net, rng.choice([0.05, 0.15, 0.3])) for _ in range(Hp)]
    j = rng.randrange(Hp)
    Am = sets[j]
    cand = [i for i, key in enumerate(net.keys) if key[0] in ("s_lo", "s_hi") and i not in Am]
    rng.shuffle(cand)
    CAm = rows_of(net.C, Am)
    h_i = next((i for i in cand if rank(vstack(CAm, rows_of(net.C, [i]))) == len(Am) + 1), None)
    if h_i is None:
        stats["skip"] += 1
        return
    blocks = [net.O * net.J(s) for s in sets]
    T = net.T(Am)
    h = rows_of(net.C, [h_i]).transpose()
    J = -(T * net.D)
    p, q = net.O * T * h, h.transpose() * J
    OJ = blocks[j]
    blocksA = list(blocks)
    blocksA[j] = net.O * net.J(sorted(Am + [h_i]))
    M, MA = window_M(net, blocks, Hp), window_M(net, blocksA, Hp)
    d0, K = dex(net, M, Hp)
    d1, KA = dex(net, MA, Hp)
    c1 = not in_col(OJ, p)
    stats["n"] += 1
    if not c1:
        stats["no_i_change_%+d" % (d1 - d0)] += 1
        return
    Ej = E_sel(net, j, Hp)
    ell = q * Ej  # 1 x W
    # ker M_A == ker M cap ker ell
    Kcap = K * nullspace(ell * K, K.ncols()) if K.ncols() else K
    same = subspace_dim(KA) == subspace_dim(Kcap) and (KA.ncols() == 0 or rank(hstack(Kcap, KA)) == subspace_dim(Kcap))
    ii_p = K.ncols() > 0 and not is_zero(ell * K)
    K0 = K * nullspace(E_sel(net, 0, Hp) * K, K.ncols()) if K.ncols() else K
    iii = K0.ncols() == 0 or is_zero(ell * K0)
    pred = 1 if (ii_p and iii) else 0
    ok = same and (d1 - d0) == pred
    stats["i_change_%+d" % (d1 - d0)] += 1
    if not ok:
        fails.append(dict(test="T2", n=net.n, R=net.R, H=net.H, Hp=Hp, j=j, rho=str(net.rho), kappa=str(net.kappa),
                          edges=net.edges, region=net.region, sets=[[net.keys[i] for i in s] for s in sets],
                          h=net.keys[h_i], same=same, d0=d0, d1=d1, ii_p=ii_p, iii=iii))


# ---------------------------------------------------------------- T3 Lemma 2, T4 Supplement Lemma C1


def t3(rng, stats, fails):
    net = random_net(rng, kappa_zero=True)
    A = random_held(rng, net, rng.choice([0.05, 0.2, 0.4]), allow=lambda key: key[0] in ("a_lo", "a_hi"))
    held0 = {net.keys[i][2] for i in A if net.keys[i][1] == 0}
    free = [e for e in range(net.m) if e not in held0]
    OJ = net.O * net.J(A)
    PBf = net.Phi * cols_of(net.B, free) if free else fmpq_mat(net.R, 0)
    rb = rank(PBf)
    ok = rank(OJ) <= rb <= net.R
    # held edges respond zero; free-edge rows in col(B_free' Phi')
    ok2 = all(OJ[e, c] == 0 for e in held0 for c in range(OJ.ncols()))
    if free:
        Of = rows_of(OJ, free)
        basis = PBf.transpose()
        ok2 = ok2 and rank(hstack(basis, Of)) == rank(basis)
    stats["n"] += 1
    stats["slack_%d" % (rb - rank(OJ))] += 1
    if not (ok and ok2):
        fails.append(dict(test="T3", n=net.n, R=net.R, H=net.H, rho=str(net.rho), edges=net.edges,
                          region=net.region, A=[net.keys[i] for i in A], rankOJ=rank(OJ), rb=rb, ok2=ok2))


def t4(rng, stats, fails):
    net = random_net(rng, H=2, kappa_zero=True)
    A = random_held(rng, net, rng.choice([0.05, 0.2, 0.4]), allow=lambda key: key[0] in ("a_lo", "a_hi"))
    held1 = {net.keys[i][2] for i in A if net.keys[i][1] == 1}
    free1 = [e for e in range(net.m) if e not in held1]
    OJ = net.O * net.J(A)
    R = net.R
    J0, J1 = cols_of(OJ, list(range(R))), cols_of(OJ, list(range(R, 2 * R)))
    G = net.Phi * cols_of(net.B, free1) if free1 else fmpq_mat(R, 0)
    rho = fmpq(net.rho.numerator, net.rho.denominator)
    GG = G * G.transpose() if G.ncols() else fmpq_mat(R, R)
    pred = J0 * (eye(R) * rho + GG).inv() * rho
    ok = eq(J1, pred)
    # float chain check: delta theta_j = z^j v lies in ker M for a window of Hp calls on the same piece
    Hp = 3
    M = np.array(window_M(net, [OJ] * Hp, Hp).tolist(), dtype=float)
    lam, V = np.linalg.eigh(np.array(GG.tolist(), dtype=float))
    rho_f = float(net.rho)
    worst = 0.0
    for li, v in zip(lam, V.T):
        z = -(1 + li / rho_f)
        dth = np.concatenate([z ** j * v for j in range(Hp + 1)])
        worst = max(worst, np.linalg.norm(M @ dth) / max(1.0, np.linalg.norm(dth)))
    ok_chain = worst < 1e-8
    stats["n"] += 1
    if not (ok and ok_chain):
        fails.append(dict(test="T4", n=net.n, R=R, rho=str(net.rho), edges=net.edges, region=net.region,
                          A=[net.keys[i] for i in A], ok_formula=ok, chain_resid=worst))


# ---------------------------------------------------------------- T5 outlets


def pi_vec(rho, K):
    stages = [k for k in range(3) if k not in K]
    if 0 in K:
        return [fmpq(0)] * 3
    G = fmpq_mat(3, len(stages))
    for b, s in enumerate(stages):
        for k in range(3):
            if k >= s:
                G[k, b] = 1
    P = (G.transpose() * G + eye(len(stages)) * rho).inv() * G.transpose()
    return [-P[0, k] for k in range(3)]


def outlet_held(rng, net, outlet_edges, outlet_nodes):
    K = {k for k in range(3) if rng.random() < 0.3}

    def allow(key):
        kind, k, x = key
        if kind in ("a_lo", "a_hi") and x in outlet_edges:
            return False
        if kind in ("s_lo", "s_hi") and x in outlet_nodes:
            return False
        return True
    for _ in range(30):
        A = []
        for k in sorted(K):
            for e in outlet_edges:
                kind = rng.choice(["a_lo", "a_hi"])
                A.append(net.keys.index((kind, k, e)))
        if not net.full_row_rank(A):
            continue
        extra = random_held(rng, net, rng.choice([0.05, 0.15, 0.3]), allow=allow)
        cand = sorted(set(A) | set(extra))
        if net.full_row_rank(cand):
            return cand, K
        # greedy
        A2 = list(A)
        for i in extra:
            if net.full_row_rank(A2 + [i]):
                A2.append(i)
        return sorted(A2), K
    return None, K


def t5(rng, stats, fails):
    net = random_net(rng, R=rng.randint(1, 3), H=3, kappa_zero=True, outlets_per_region=True)
    net.n  # noqa
    outlet_edges = [e for e, (t, h) in enumerate(net.edges) if h is None]
    outlet_nodes = {net.edges[e][0] for e in outlet_edges}
    R, m = net.R, net.m
    rho = fmpq(net.rho.numerator, net.rho.denominator)
    Hp = rng.randint(2, 4)
    blocks, pis, ok = [], [], True
    detail = []
    for j in range(Hp):
        A, K = outlet_held(rng, net, outlet_edges, outlet_nodes)
        if A is None:
            stats["skip"] += 1
            return
        J = net.J(A)
        OJ = net.O * J
        blocks.append(OJ)
        pi = pi_vec(rho, K)
        pis.append(pi)
        # (a) equal change in every region: beta random
        beta = [rng.randint(-3, 3) for _ in range(3)]
        dth = fmpq_mat([[beta[k]] for k in range(3) for _ in range(R)])
        dy = J * dth
        # scalar solution phi
        stages = [k for k in range(3) if k not in K]
        phi = [fmpq(0)] * 3
        if stages:
            G = fmpq_mat(3, len(stages))
            for b, s in enumerate(stages):
                for k in range(3):
                    if k >= s:
                        G[k, b] = 1
            sol = -((G.transpose() * G + eye(len(stages)) * rho).inv() * G.transpose() * fmpq_mat([[b] for b in beta]))
            for b, s in enumerate(stages):
                phi[s] = sol[b, 0]
        oka = all(dy[k * m + e, 0] == (phi[k] if e in outlet_edges else 0) for k in range(3) for e in range(m))
        # (b) mean first-action outlet flow row = pi kron 1'/R
        row = fmpq_mat(1, m)
        for e in outlet_edges:
            row[0, e] = fmpq(1, R)
        r = row * OJ
        okb = all(r[0, k * R + c] == pi[k] / R for k in range(3) for c in range(R))
        okc = (pi == [0, 0, 0]) if 0 in K else (pi[2] != 0)
        ok = ok and oka and okb and okc
        detail.append(dict(K=sorted(K), A=[net.keys[i] for i in A], oka=oka, okb=okb, okc=okc))
    M = window_M(net, blocks, Hp)
    d, Ker = dex(net, M, Hp)
    okd = d <= 3 * R - 2
    stats["n"] += 1
    stats["dex_slack_%d" % (3 * R - 2 - d)] += 1
    if not (ok and okd):
        fails.append(dict(test="T5", n=net.n, R=R, rho=str(net.rho), Hp=Hp, edges=net.edges, region=net.region,
                          dex=d, bound=3 * R - 2, calls=detail))


# ---------------------------------------------------------------- T6 Remark 1 example


def qp_exact(net, c_lin, d, theta):
    """Solve min 1/2 y'Qy + (c_lin + D theta)'y s.t. C y <= d by active-set enumeration (tiny problems)."""
    g = c_lin + net.D * theta
    nr = net.C.nrows()
    for size in range(0, net.N + 1):
        for A in itertools.combinations(range(nr), size):
            A = list(A)
            if not net.full_row_rank(A):
                continue
            CA = rows_of(net.C, A)
            KKT = vstack(hstack(net.Q, CA.transpose()), hstack(CA, fmpq_mat(len(A), len(A)))) if A else net.Q
            rhs = vstack(-g, rows_of(d, A)) if A else -g
            sol = KKT.solve(rhs)
            y = rows_of(sol, list(range(net.N)))
            lam = [sol[net.N + i, 0] for i in range(len(A))]
            slack = d - net.C * y
            if all(l >= 0 for l in lam) and all(slack[i, 0] >= 0 for i in range(nr)):
                return y, A, lam
    raise RuntimeError("no KKT point")


def t6(out):
    net = Net(1, 1, [0], [(0, None)], 2, Fr(1), Fr(0))
    s0, xh, sbar, abar = 5, [0, 7], 10, 5
    # c_lin and d from the paper's QP: tracking term ||s_k+1 - theta_k||^2, s_k+1 = s0 + sum B a + sum xhat
    c_s = [s0 + xh[0], s0 + xh[0] + xh[1]]
    c_lin = fmpq_mat(net.N, 1)
    for k in range(2):
        St = net.S[k].transpose()
        for i in range(net.N):
            c_lin[i, 0] += 2 * St[i, 0] * c_s[k]
    d = []
    for key in net.keys:
        kind, k, x = key
        if kind == "a_lo":
            d.append(0)
        elif kind == "a_hi":
            d.append(abar)
        elif kind == "s_lo":
            d.append(c_s[k])
        else:
            d.append(sbar - c_s[k])
    d = fmpq_mat([[v] for v in d])
    res = {}
    for plan in [(Fr(5), Fr(7)), (Fr(4), Fr(19, 2))]:
        th = fmpq_mat([[fmpq(p.numerator, p.denominator)] for p in plan])
        y, A, lam = qp_exact(net, c_lin, d, th)
        OJ = net.O * net.J([i for i, l in zip(A, lam) if l > 0])
        res[str(plan)] = dict(a0=str(y[0, 0]), s1=str(s0 + xh[0] - y[0, 0]), active=[net.keys[i] for i in A],
                              mult=[str(l) for l in lam], response=[str(OJ[0, c]) for c in range(2)])
    out["T6"] = res
    want = {"(Fraction(5, 1), Fraction(7, 1))": ("1", "4", ["-2/5", "-1/5"]),
            "(Fraction(4, 1), Fraction(19, 2))": ("1", "4", ["-1/3", "0"])}
    out["T6_ok"] = all((res[k]["a0"], res[k]["s1"], res[k]["response"]) == (w[0], w[1], w[2]) for k, w in want.items())


# ---------------------------------------------------------------- main


def main():
    global NMAX
    seed, n_trials, out_dir = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    if len(sys.argv) > 4:
        NMAX = int(sys.argv[4])
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    from collections import Counter
    out = {"seed": seed, "n_trials": n_trials}
    fails = []
    t6(out)
    tests = [("T1_storage", lambda s: t1(rng, s, fails)),
             ("T1_capacity", lambda s: t1(rng, s, fails, h_kinds=("a_lo", "a_hi"))),
             ("T2", lambda s: t2(rng, s, fails)), ("T3", lambda s: t3(rng, s, fails)),
             ("T4", lambda s: t4(rng, s, fails)), ("T5", lambda s: t5(rng, s, fails))]
    for name, fn in tests:
        st = Counter()
        t0 = time.time()
        for _ in range(n_trials):
            fn(st)
        out[name] = dict(st)
        out[name + "_sec"] = round(time.time() - t0, 1)
        print(name, dict(st), "fails so far", len(fails), flush=True)
    out["n_fail"] = len(fails)
    with open(os.path.join(out_dir, f"summary-{seed}.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    with open(os.path.join(out_dir, f"fails-{seed}.json"), "w") as f:
        json.dump(fails[:200], f, indent=1, default=str)
    print("T6", out["T6_ok"], json.dumps(out["T6"], default=str))
    print("TOTAL FAILS", len(fails))


if __name__ == "__main__":
    main()
