"""Compare geometric decay of unidentified plan components with pencil zeros for a fixed active set.

Hypothesis. With the active set fixed, every step has the same first-action Jacobian J = [J_0 .. J_{K-1}]
(J_k: n_actions x R, the response to plan block k), and plan block k at step t+j reads theta_{j+k b}. The
window is a block-Toeplitz (FIR) system

    y_j = sum_k J_k theta_{j + k b},      j = 0 .. H'-1,      P(z) = sum_k J_k z^{k b}.

Its null sequences are spanned by the modes theta_j = z^j v at the finite zeros of P (rank P(z) drops), plus
the polynomial kernel of P (sequences unconstrained at every z). A mode with |z| > 1, normalised where the
free tail sits (j ~ H'), has a front component ~ |z|^{-H'}: the current plan is pinned at rate 1/|z| per step.
Modes with |z| <= 1 and the polynomial kernel leave components that do not decay.

Test. Freeze J at one logged step, build the time-invariant window for H' = 1..HMAX, take the sines of the
principal angles between rowspace(E0) and rowspace(M) (as in core), and compare their decay with the
finite zeros of P, computed as the generalised eigenvalues of the companion pencil E xi_{j+1} = A xi_j
(rectangular: compressed by two independent random square projections, keeping only eigenvalues that both
reproduce; the singular part and spurious eigenvalues move with the projection).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import exact_rank, make_episode, ExactJ, PRIMES  # noqa: E402

from rhplan.identify import identify  # noqa: E402
from rhplan.rollout import forecast  # noqa: E402


def toeplitz_window(J, K, b, R, Hp):
    W = Hp + (K - 1) * b
    M = np.zeros((Hp * J.shape[0], W * R))
    for j in range(Hp):
        for k in range(K):
            M[j * J.shape[0]:(j + 1) * J.shape[0], (j + k * b) * R:(j + k * b + 1) * R] = J[:, k * R:(k + 1) * R]
    E0 = np.zeros((K * R, W * R))
    for k in range(K):
        E0[k * R:(k + 1) * R, k * b * R:(k * b + 1) * R] = np.eye(R)
    return M, E0


def sines(M, E0, rM):
    _, sv, Vt = np.linalg.svd(M)
    V = Vt[:rM].T
    return np.sort(np.linalg.svd(E0 - (E0 @ V) @ V.T, compute_uv=False))


def pencil_zeros(J, K, b, R, trials=3, tol=1e-6, seed=0):
    """Finite zeros of P(z) = sum_k J_k z^{k b}: points where rank P(z) < normal rank r. P is m x R and may have a
    polynomial kernel, so compress to Q(z) = W' P(z) V (r x r, random W, V; det Q is not identically zero), find
    its zeros from the block-companion pencil, and keep those that every independent compression reproduces."""
    d = (K - 1) * b
    m = J.shape[0]
    C = [np.zeros((m, R)) for _ in range(d + 1)]
    for k in range(K):
        C[k * b] = J[:, k * R:(k + 1) * R]
    rng = np.random.default_rng(seed)
    z0 = rng.standard_normal() + 1j * rng.standard_normal()
    r = np.linalg.matrix_rank(sum(Ci * z0 ** i for i, Ci in enumerate(C)), tol=1e-9 * np.abs(J).max())
    sets = []
    for _ in range(trials):
        W, V = rng.standard_normal((m, r)), rng.standard_normal((R, r))
        Q = [W.T @ Ci @ V for Ci in C]
        n = d * r
        A = np.zeros((n, n))
        E = np.eye(n)
        A[:(d - 1) * r, r:] = np.eye((d - 1) * r)
        A[(d - 1) * r:, :] = -np.hstack(Q[:d])
        E[(d - 1) * r:, (d - 1) * r:] = Q[d]
        ev = sla.eigvals(A, E)
        sets.append(ev[np.isfinite(ev)])
    keep = [z for z in sets[0] if all(np.min(np.abs(s - z)) < tol * max(1, abs(z)) for s in sets[1:])]
    return np.array(sorted(keep, key=abs)), r


def probe(seed, family, cfg_name, t0, HMAX=16):
    inst, cfg, sched, rcfg, ep = make_episode(seed, family, cfg_name)
    rep = identify(inst, ep.states[t0], forecast(inst, t0, cfg.horizon, rcfg.events), sched.plan_at(t0, cfg), cfg)
    assert rep.status == "ok"
    R, K, b = inst.n_regions, cfg.n_blocks, cfg.block_len
    J = rep.J_m
    exJ = ExactJ(inst, cfg)
    Jx = exJ(rep.result)
    zs, nrank = pencil_zeros(J, K, b, R)
    print(f"== seed {seed} {family} {cfg_name} t0={t0}: n_actions={J.shape[0]}, rank J = {rep.rank_m}, normal rank of P = {nrank}")
    print("   finite zeros of P (|z|):", np.round(np.abs(zs), 4).tolist())
    rows = []
    for Hp in range(1, HMAX + 1):
        M, E0 = toeplitz_window(J, K, b, R, Hp)
        # exact rank of the time-invariant window (same exact J at every step)
        Mm = {}
        for p in PRIMES:
            Mi = np.zeros(M.shape, dtype=np.int64)
            for j in range(Hp):
                for k in range(K):
                    Mi[j * J.shape[0]:(j + 1) * J.shape[0], (j + k * b) * R:(j + k * b + 1) * R] = \
                        Jx[p][:, k * R:(k + 1) * R]
            Mm[p] = Mi
        rM, _ = exact_rank(Mm)
        rU, _ = exact_rank({p: np.vstack([Mm[p], E0.astype(np.int64)]) for p in PRIMES})
        s = sines(M, E0, rM)
        rows.append((Hp, rM + K * R - rU, s))
        live = s[(s > 1e-14) & (s < 0.999)]
        print(f"   H'={Hp:2d} d_exact={rM + K * R - rU}  n(sine>=0.999)={int(np.sum(s >= 0.999))}  "
              f"decaying sines: {np.array2string(live, precision=2, separator=',')}")
    return zs, rows


def decay_vs_zeros(configs=("H2b1", "H4b2"), seeds=range(8), families=("constant", "step"), t0=3, HMAX=14):
    """K = 2 configs: each observed per-step decay rate of a sine, matched to the nearest 1/|z| (within 15%)."""
    from core import make_episode
    for c in configs:
        nm = nd = 0
        for seed in seeds:
            for fam in families:
                inst, cfg, sched, rcfg, ep = make_episode(seed, fam, c)
                if ep.terminated_at is not None:
                    continue
                rep = identify(inst, ep.states[t0], forecast(inst, t0, cfg.horizon, rcfg.events),
                               sched.plan_at(t0, cfg), cfg)
                if rep.status != "ok":
                    continue
                K, b, R = cfg.n_blocks, cfg.block_len, inst.n_regions
                zs, _ = pencil_zeros(rep.J_m, K, b, R)
                pred = np.sort(1 / np.abs(zs[np.abs(zs) > 1]))
                S = []
                for Hp in range(1, HMAX + 1):
                    M, E0 = toeplitz_window(rep.J_m, K, b, R, Hp)
                    sv = np.linalg.svd(M, compute_uv=False)
                    S.append(sines(M, E0, int(np.sum(sv > 1e-11 * sv[0]))))
                S = np.array(S)
                obs = []
                for i in range(S.shape[1]):
                    col = S[:, i]
                    for h in range(len(col) - b - 1, -1, -1):
                        if 1e-12 < col[h + b] < 0.5 and 1e-12 < col[h] < 0.5 and col[h + b] < 0.9 * col[h]:
                            obs.append((col[h + b] / col[h]) ** (1 / b))
                            break
                hit = [pred.size > 0 and np.min(np.abs(np.log(o / pred))) < np.log(1.15) for o in obs]
                nm += sum(hit)
                nd += len(obs)
                print(f"  {c} seed {seed} {fam}: 1/|z| {np.round(pred, 4).tolist()}  observed {np.round(np.sort(obs), 4).tolist()}")
        print(f"== {c}: observed decay rates within 15% of some 1/|z|: {nm} of {nd}")


def rho_scaling(seeds=(0, 1, 2, 4), rhos=(0.02, 0.01, 0.005, 0.0025, 0.0005), t0=3):
    """H = 2: J_1 = J_0 rho (rho I + G_1 G_1')^{-1}, G_k = Phi B_free(k), free(k) = edges with no
    capacity bound active at predicted stage k. So |z_i| = 1 + lambda_i/rho, lambda_i the nonzero eigenvalues of
    the SECOND-stage Gram G_1 G_1' (on the row space of J_0). Prints both stages' predictions."""
    import dataclasses
    from core import make_episode
    for seed in seeds:
        inst, cfg, sched, rcfg, ep = make_episode(seed, "step", "H2b1")
        B, Phi = np.asarray(inst.B, float), np.asarray(inst.Phi, float)
        for rho in rhos:
            c2 = dataclasses.replace(cfg, rho=rho)
            rep = identify(inst, ep.states[t0], forecast(inst, t0, c2.horizon, rcfg.events), sched.plan_at(t0, c2), c2)
            if rep.status != "ok":
                print(f"  seed {seed} rho {rho}: degenerate")
                continue
            zs, _ = pencil_zeros(rep.J_m, c2.n_blocks, c2.block_len, inst.n_regions)
            act = rep.result.active
            pred = []
            for k in (0, 1):
                free = ~(np.asarray(act["a_lo"])[k] | np.asarray(act["a_hi"])[k])
                G = Phi @ B[:, free]
                lam = np.linalg.eigvalsh(G @ G.T)
                pred.append(np.round(1 + np.sort(lam[lam > 1e-9]) / rho, 2).tolist())
            print(f"  seed {seed} rho {rho:<7}: |z| {np.round(np.sort(np.abs(zs)), 2).tolist()}  "
                  f"1 + lambda/rho, stage 1: {pred[1]}  (stage 0: {pred[0]})")


def single_step_rank_law(seeds=range(4), stride=2):
    """rank J_m (first action) = rank(Phi B_free) when no state bound is active."""
    import collections
    from core import CONFIGS, make_episode, T
    from rhplan.plans import FAMILIES
    for c in CONFIGS:
        tab = collections.Counter()
        for seed in seeds:
            for fam in FAMILIES:
                inst, cfg, sched, rcfg, ep = make_episode(seed, fam, c)
                if ep.terminated_at is not None:
                    continue
                B, Phi = np.asarray(inst.B, float), np.asarray(inst.Phi, float)
                for t in range(0, T, stride):
                    rep = identify(inst, ep.states[t], forecast(inst, t, cfg.horizon, rcfg.events),
                                   sched.plan_at(t, cfg), cfg)
                    if rep.status != "ok":
                        continue
                    act = rep.result.active
                    free = ~(np.asarray(act["a_lo"])[0] | np.asarray(act["a_hi"])[0])
                    rf = int(np.linalg.matrix_rank(Phi @ B[:, free])) if free.any() else 0
                    sb = int(np.asarray(act["s_lo"]).sum() + np.asarray(act["s_hi"]).sum()) > 0
                    tab[("state bound active" if sb else "no state bound", "equal" if rep.rank_m == rf else "differ")] += 1
        print(f"  {c}: {dict(tab)}")


if __name__ == "__main__":
    print("# 1. Time-invariant windows: sine spectra vs H' and the zeros of P")
    for args in [(0, "constant", "H3b1", 5), (1, "constant", "H3b1", 5), (0, "constant", "H3b2", 5),
                 (2, "step", "H2b1", 3)]:
        probe(*args)
    print("# 2. K = 2: decay rates vs 1/|z|")
    decay_vs_zeros()
    print("# 3. rho scaling of the zeros")
    rho_scaling()
    print("# 4. Single-step rank law")
    single_step_rank_law()
