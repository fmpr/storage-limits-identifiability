"""Compute strengths using exact arithmetic when the float spectrum is unreliable (sv(M) below ~1e-14 relative).

Profiled information of the current plan, F = A'A - A'N (N'N)^-1 N'A, with A = M's current-plan columns and N a
maximal independent set of its nuisance columns, computed over Q from the exact first-action maps. Its range is the
identified subspace (ker F = E0 ker M), so strengths = sqrt of its d_ex nonzero eigenvalues. Float eigenvalues of
the exact F are accurate to ~eps ||F||, so strong directions are exact to float precision; directions below the
floor (lambda < 1e-13 lambda_max) are reported as below floor (unidentified at any practical noise level).

Usage: python experiments/sweep_exact_strength.py results/sweep/k0.0/12-4 [n_ok_sample_per_episode] [procs]
Writes strength_exact.jsonl in the cell directory. The backend is python-flint when importable, otherwise pure-Python
Fractions. Each row records the backend. RHPLAN_EXACT=python forces the Fractions backend.
"""
import json
import math
import time
import os
import sys
from fractions import Fraction as Fr
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]
from core import selections  # noqa: E402
from exact import SMOOTH, independent_rows, lift, rank_q, solve_exact, sources  # noqa: E402
from episodes import analyse_step, check_fingerprint, make_episode, partition_of, reserve_of  # noqa: E402
from rhplan.executor import execute  # noqa: E402
from rhplan.rollout import forecast  # noqa: E402

FLOOR = 1e-13

try:
    import flint
except ImportError:
    flint = None
BACKEND = "flint" if flint is not None and os.environ.get("RHPLAN_EXACT") != "python" else "python"


def _strengths(lam, d_ex):
    lam = np.sort(lam)[::-1][:d_ex]
    lmax = lam[0] if lam.size else 0.0
    return [float(np.sqrt(v)) if v > FLOOR * lmax else 0.0 for v in lam]


def _profiled_F_flint(Mq, src0):
    """F over Q (FLINT fmpq_mat, rows and columns in src0 order) and its exact rank."""
    dim = len(Mq[0])
    cur = set(src0)
    nuis = [c for c in range(dim) if c not in cur]
    q = lambda v: flint.fmpq(Fr(v).numerator, Fr(v).denominator)  # noqa: E731
    Mf = [[q(v) for v in row] for row in Mq]
    A = flint.fmpq_mat([[r[c] for c in src0] for r in Mf])
    AA = A.transpose() * A
    rN = 0
    if nuis:
        N = flint.fmpq_mat([[r[c] for c in nuis] for r in Mf])
        R, rN = N.rref()
        piv = [next(j for j in range(len(nuis)) if R[i, j] != 0) for i in range(rN)]
    if rN:
        Ns = flint.fmpq_mat([[r[nuis[j]] for j in piv] for r in Mf])
        Nt = Ns.transpose()
        NA = Nt * A
        F = AA - NA.transpose() * (Nt * Ns).solve(NA)
    else:
        F = AA
    return F, F.rref()[1]


def profiled_information(Mq, src0):
    """Exact profiled information of the current plan: F as a float (d_u, d_u) array
    whose rows and columns follow src0, i.e. the current-plan coordinates in block-major order (k * R + r), its exact
    rank, and an orthonormal eigenbasis of its range (eigenvalues descending; the rank comes from exact arithmetic,
    never from a float cutoff). ker F = E0 ker M, so z^2 = e'Fe / sigma^2 ignores unidentified directions.
    Needs python-flint."""
    if flint is None:
        raise RuntimeError("profiled_information needs python-flint")
    F, rF = _profiled_F_flint(Mq, src0)
    k = len(src0)
    Ff = np.array([[float(F[i, j]) for j in range(k)] for i in range(k)])
    Ff = 0.5 * (Ff + Ff.T)
    lam, V = np.linalg.eigh(Ff)
    order = np.argsort(lam)[::-1][:rF]
    return dict(F=Ff, rank=int(rF), eigvals=lam[order], basis=V[:, order])


def exact_strengths_flint(Mq, src0, d_ex):
    """Same F as exact_strengths, over Q with FLINT matrices; nuisance columns kept are the rref pivots of N."""
    F, rF = _profiled_F_flint(Mq, src0)
    k = len(src0)
    lam = np.linalg.eigvalsh(np.array([[float(F[i, j]) for j in range(k)] for i in range(k)]))
    g = _strengths(lam, d_ex)
    return g, dict(rank_F=rF, d_ex=d_ex, n_below_floor=int(sum(v == 0.0 for v in g)), backend="flint")


def exact_strengths(Mq, src0, d_ex):
    if BACKEND == "flint":
        return exact_strengths_flint(Mq, src0, d_ex)
    dim = len(Mq[0])
    cur = set(src0)
    nuis = [c for c in range(dim) if c not in cur]
    L = 1
    for row in Mq:
        for v in row:
            L = math.lcm(L, Fr(v).denominator)
    Mi = [[int(Fr(v) * L) for v in row] for row in Mq]
    A = np.array([[r[c] for c in src0] for r in Mi], dtype=object)
    Ncols = [[r[c] for r in Mi] for c in nuis]
    idx = independent_rows(Ncols, len(Mi)) if Ncols else []
    rN = rank_q([[r[c] for c in nuis] for r in Mi], len(nuis)) if nuis else 0
    assert len(idx) == rN, f"independent nuisance columns {len(idx)} != rank {rN}"
    AA = A.T.dot(A)
    if idx:
        N = np.array([Ncols[i] for i in idx], dtype=object).T
        NA = N.T.dot(A)
        X = np.array(solve_exact(N.T.dot(N).tolist(), [[Fr(v) for v in row] for row in NA.tolist()]), dtype=object)
        F = AA - NA.T.dot(X)
    else:
        F = AA
    L2 = L * L
    Fq = [[Fr(v) / L2 for v in row] for row in F.tolist()]
    rF = rank_q(Fq, len(src0))
    lam = np.sort(np.linalg.eigvalsh(np.array([[float(v) for v in row] for row in Fq])))[::-1][:d_ex]
    lmax = lam[0] if lam.size else 0.0
    g = [float(np.sqrt(v)) if v > FLOOR * lmax else 0.0 for v in lam]
    return g, dict(rank_F=rF, d_ex=d_ex, n_below_floor=int(sum(v == 0.0 for v in g)), backend="python")


def work(task):
    t0 = time.time()
    E, wins = task
    inst, cfg, sched, rcfg, ep = make_episode(E["seed"], E["family"], E["config"], E["mode"], E["nodes"], E["regions"],
                                              E.get("nested", False), E.get("regime"))
    fp_ok = check_fingerprint(E, inst, sched, ep)  # refuses a rebuild that differs from the first pass
    R, d_u, H = inst.n_regions, cfg.n_blocks * inst.n_regions, cfg.horizon
    need = sorted({w["t"] + j for w in wins for j in range(w["Hp"])})
    scs = {}
    for t in need:
        x, u = forecast(inst, t, H, rcfg.events), sched.plan_at(t, cfg)
        res = execute(inst, ep.states[t], x, u, cfg)
        scs[t] = analyse_step(inst, cfg, ep.states[t], x, u, res)[1]
    out = []
    for w in wins:
        t, Hp = w["t"], w["Hp"]
        Es, cols, cur = selections(cfg, t, Hp, R)
        assert all(scs[t + j].status in SMOOTH for j in range(Hp))
        Mq = [row for j in range(Hp) for row in lift(scs[t + j].Jobs, sources(Es[j]))]
        src0 = [int(np.flatnonzero(Es[0][k])[0]) for k in range(d_u)]
        g, diag = exact_strengths(Mq, src0, w["d_exact"])
        out.append(dict(episode={**{k: E[k] for k in ("seed", "family", "mode", "config", "nodes", "regions")},
                                 "partition": partition_of(E), "fingerprint_ok": fp_ok, "outlet_reserve": reserve_of(E),
                                 "source_fingerprint": E.get("fingerprint")},
                        t=t, Hp=Hp, d_exact=w["d_exact"], strength_exact=g, strength_float=w["strength"], **diag))
    return out, E, time.time() - t0


def plan_tasks(eps, rows, n_ok):
    """Tasks still to run. An episode is done only if its rows are complete (exactly the planned (t, Hp) windows) and were computed
    from the same first-pass episode (fingerprint); partial or stale rows are refused, never silently skipped or
    duplicated: delete them by hand if the rerun is intended."""
    by = {}
    for r in rows:
        by.setdefault(key(r["episode"]), []).append(r)
    tasks = []
    for e in eps:
        if e["episode"].get("excluded"):
            continue
        sm = [w for w in e["windows"] if w.get("method") == "smooth" and "strength" in w and w["d_exact"] > 0]
        bad = [w for w in sm if w["strength"] is None]
        ok = [w for w in sm if w["strength"] is not None and w["Hp"] >= 3][:n_ok]
        wins = bad + ok
        have = by.pop(key(e["episode"]), [])
        if have:
            fp = lambda v: json.dumps(v, sort_keys=True)  # noqa: E731  (fingerprints are dicts)
            fps = {fp(r["episode"].get("source_fingerprint")) for r in have}
            if any(r["episode"].get("fingerprint_ok") is False or (reserve_of(r["episode"]) is not None and r["episode"].get("fingerprint_ok") is not True)
                   for r in have):
                raise SystemExit(f"episode {key(e['episode'])}: existing strength rows carry fingerprint_ok False: refusing to skip them")
            planned = sorted((w["t"], w["Hp"]) for w in wins)
            got = sorted((r["t"], r["Hp"]) for r in have)  # the (t, Hp) set, not the row count: a duplicate cannot stand in for a gap
            if got != planned or fps != {fp(e["episode"].get("fingerprint"))}:
                raise SystemExit(f"episode {key(e['episode'])}: {len(have)} existing strength rows for {len(wins)} planned "
                                 f"windows, fingerprints {fps}: partial or stale, refusing to skip or duplicate")
            continue
        if wins:
            tasks.append((e["episode"], wins))
    if by:
        raise SystemExit(f"strength rows for episodes not in episodes.jsonl: {sorted(by)[:3]}")
    return tasks


# The partition arm is part of the resume key: a finished random-partition episode never stands in for a connected one.
key = lambda E: (E["seed"], E["family"], E["mode"], E["config"], partition_of(E), reserve_of(E))  # noqa: E731


if __name__ == "__main__":
    d = os.path.expanduser(sys.argv[1])
    n_ok = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    out_path = os.path.join(d, "strength_exact.jsonl")
    # Resume: an episode's windows are written together, so a finished episode is skipped on restart.
    rows = [json.loads(l) for l in open(out_path)] if os.path.exists(out_path) else []
    eps = [json.loads(line) for line in open(os.path.join(d, "episodes.jsonl"))]
    arms = {partition_of(e["episode"]) for e in eps}
    assert len(arms) <= 1, f"{d} mixes partition arms {arms}: one arm per cell directory"
    from episodes import assert_one_reserve
    assert_one_reserve(eps, d)
    assert_one_reserve(rows, out_path)
    assert not rows or {reserve_of(r["episode"]) for r in rows} <= {reserve_of(e["episode"]) for e in eps}, \
        f"{out_path} holds rows of another outlet reserve than the episodes"
    assert all(partition_of(r["episode"]) in arms for r in rows), f"{out_path} holds rows of another partition arm than {arms}"
    tasks = plan_tasks(eps, rows, n_ok)
    done = {key(r["episode"]) for r in rows}
    print(f"{len(done)} episodes already done, {len(tasks)} to go", flush=True)
    with Pool(procs) as p, open(out_path, "a") as f:
        for i, (rs, E, dt) in enumerate(p.imap_unordered(work, tasks)):
            for r in rs:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(tasks)}] {key(E)} {len(rs)} windows {dt / 60:.0f} min", flush=True)
