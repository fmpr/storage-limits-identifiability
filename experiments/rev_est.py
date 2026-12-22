"""Fit and grade the truth-free plan estimator on windows with revised plans (measure C).

Random arms: 48 windows sampled from the 144 (2 cells x 8 seeds x 3 families, one anchor per cell-seed-family,
rotated over {0, 8, 16} from a recorded selection seed), both shapes at eps = 1%, s = 0.01.
Adverse arms: at most 24 executed adverse candidates from rev_matched.py, the 24 window-eps units with the
largest noiseless surrogate error (measure A), at most 3 per seed, at s = 0 and 0.01. A candidate whose fork
terminated cannot be run and is skipped (the next is taken).
Arm 0 is the grid's run (est_grade records in results/estimator/grid): its misfit L_hat - mu||theta_hat -
p||^2 is recomputed from the records and written here as source "grid", so the report reads one file.

The estimator uses
est_grade's truth-free arm's prior and 8 starts (est_grade.arm_priors, streams 4 and 5), est_fit.fit from each start, lowest L.
The fork hook is only in the data: NetStep at the fork's states, the fork's actions plus the grid's noise draw.
Grading uses arm 0's projector and c_true = E0 theta_t (est_grade.grade). SSE = L_hat - mu ||theta_hat - p||^2.

Usage (with OPENBLAS_NUM_THREADS=1):
    python experiments/rev_est.py --out results/revisions --plan
    python experiments/rev_est.py --out results/revisions --procs 12 [--limit N]
The first command validates b.jsonl (all 144 windows, one source fingerprint, no failures) and freezes plan.json.
The second runs the frozen plan and supports resuming. Each row carries the plan id.
The plan is frozen once written: a later --plan with a different result refuses, and a run refuses if b.jsonl has
changed since the plan was frozen.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

import est_grade as G  # noqa: E402
import rev_fork as F  # noqa: E402
from est_fit import NetStep, Window, fit  # noqa: E402
from rhplan.plans import FAMILIES  # noqa: E402
from paths import results  # noqa: E402

SELECTION_SEED = 20261112
N_ADVERSE = 24
PER_SEED = 3
EPS_C = 0.01
S_RANDOM = (0.01,)
S_ADVERSE = (0.0, 0.01)
GRID = results("estimator/grid")
FINGERPRINT = F.rev_fingerprint()


def sample48():
    rng = np.random.default_rng(SELECTION_SEED)
    out, offs = [], {}
    pre = set(F.preselected())
    for cell in F.CELLS_P1:
        off = int(rng.integers(3))
        offs[cell] = off
        for seed in range(8):
            for fi, fam in enumerate(FAMILIES):
                for k in range(3):  # rotation; the next anchor only if the rotated one were not eligible
                    t = F.ANCHORS_P1[(seed + fi + off + k) % 3]
                    if (cell, seed, fam, t) in pre:
                        out.append((cell, seed, fam, t))
                        break
    return out, offs


def validated_b(b_path):
    """The matched comparison must be complete: every preselected window once, one build, no failure records."""
    import hashlib
    done, failed = F.read_records(b_path, lambda r: (r["cell"], r["seed"], r["family"], r["t"]), FINGERPRINT)
    want = set(F.preselected())
    missing, extra = want - set(done), set(done) - want
    if missing or extra or failed:
        sys.exit(f"{b_path}: stage 1 incomplete or out of scope ({len(missing)} missing, {len(extra)} extra, "
                 f"{len(failed)} failed): rerun rev_matched.py first")
    import rev_matched
    arms = {n for n, _, _ in rev_matched.arm_list()}
    short = [k for k, r in done.items() if set(r.get("arms", {})) != arms
             or set(r.get("adverse_search", {})) != {f"{e:g}" for e in F.EPS_ADVERSE}]
    if short:
        sys.exit(f"{b_path}: {len(short)} windows lack arms or adverse-search records (e.g. {short[0]})")
    return done, hashlib.sha256(open(b_path, "rb").read()).hexdigest()


def offsets_sha(offsets):
    import hashlib
    return hashlib.sha256(json.dumps(offsets).encode()).hexdigest()[:16]


def adverse_pool(rows):
    units = []
    for k in sorted(rows):
        r = rows[k]
        for e in F.EPS_ADVERSE:
            a = r["arms"].get(f"adverse@{e:g}", {})
            if "A" not in a or str(a.get("unresolved", "")).startswith(("fork_terminated", "no_adverse")):
                continue
            units.append((-a["A"]["err_id_rel"], r["cell"], r["seed"], r["family"], r["t"], e, a["offsets"]))
    units.sort(key=lambda u: u[:6])
    chosen, per = [], {}
    for u in units:
        if per.get(u[2], 0) >= PER_SEED:
            continue
        per[u[2]] = per.get(u[2], 0) + 1
        chosen.append(dict(cell=u[1], seed=u[2], family=u[3], t=u[4], eps=u[5], A_err=-u[0], offsets=u[6],
                           offsets_sha=offsets_sha(u[6])))
        if len(chosen) == N_ADVERSE:
            break
    return chosen, len(units)


def grid_row(cell, seed, family, t, s):
    for line in open(os.path.join(GRID, cell.replace("/", "_"), "fits.jsonl")):
        r = json.loads(line)
        if (r["seed"], r["family"], r["t"], r["s"]) == (seed, family, t, s):
            return r
    raise KeyError((cell, seed, family, t, s))


def run_task(task):
    kind, cell, seed, family, t, shape, eps, s, offsets, plan_id = task
    T0 = time.perf_counter()
    inst, cfg, sched, ep, xs, noise, w = F.window(cell, seed, family, t)
    K, R = cfg.n_blocks, int(inst.n_regions)
    sigma = s * w["cap_med"]
    base = dict(kind=kind, cell=cell, seed=seed, family=family, t=t, shape=shape, eps=eps, s=s, sigma=sigma,
                d_ex=w["d_ex"], d_u=w["d_u"], n_obs=int(w["M"].shape[0]), dim_theta=int(len(w["cols"])), ref_med=w["ref_med"],
                cap_med=w["cap_med"], fingerprint=FINGERPRINT,
                plan_id=plan_id, offsets_sha=offsets_sha(offsets) if offsets is not None else None)
    base["nu_f"] = base["n_obs"] - base["dim_theta"]
    p = w["persistence"]
    if kind == "arm0":
        g = grid_row(cell, seed, family, t, s)
        assert g["fingerprint"] == G.FINGERPRINT, "grid rows of another build"
        A = g["arms"]["truth_free"]
        th = np.asarray(A["starts"][A["best"]]["theta"], float)
        return dict(base, source="grid", L_hat=A["L_hat"], sse=float(A["L_hat"] - G.MU * np.sum((th - p) ** 2)),
                    est=A["est"], label=A["label"], gap_flag=A["gap_flag"])
    r = np.asarray(offsets, float) if offsets is not None else F.random_offsets(seed, family, t, shape, eps, w["ref"],
                                                                                 K, R, cfg.block_len)
    base["departure"] = F.check_offsets(r, w["ref"], eps, exact=shape != "adverse")
    fk = F.fork(inst, cfg, ep, xs, t, w["theta_true"], w["Es"], r)
    if fk["terminated_at"] is not None:
        return dict(base, unresolved=f"fork_terminated_at_{fk['terminated_at']}")
    steps = [NetStep(inst, cfg, fk["states"][j], xs[t + j]) for j in range(G.HP)]
    a_obs = [fk["a"][j] + sigma * noise[t + j] for j in range(G.HP)]
    prior, starts = G.arm_priors(seed, family, t, G.HP, w["cols"], R, w["theta_true"], p)["truth_free"]
    win = Window(steps, w["Es"], a_obs, prior, G.MU)
    fits = [fit(win, th0) for th0 in starts]
    best = int(np.argmin([f.L for f in fits]))
    fb = fits[best]
    out = dict(base, source="fork", L_hat=fb.L, sse=float(fb.L - G.MU * np.sum((fb.theta - prior) ** 2)),
               est=G.grade(w, fb.theta, sigma, w["ref_med"]), label=fb.label, best=best,
               L_anchor=win.evaluate(w["theta_true"]).L, n_exec=win.n_exec,
               starts=[dict(L=f.L, label=f.label, n_iter=f.n_iter, seconds=round(f.seconds, 2),
                            err_id_rel=G.grade(w, f.theta, sigma, w["ref_med"])["err_id_rel"],
                            theta=[float(v) for v in f.theta]) for f in fits])
    out["seconds"] = round(time.perf_counter() - T0, 2)
    return out


def key(r):
    return (r["kind"], r["cell"], r["seed"], r["family"], r["t"], r["shape"], r["eps"], r["s"])


KEYFIELDS = ("kind", "cell", "seed", "family", "t", "shape", "eps", "s")


def plan(b_path):
    import hashlib
    rows, b_sha = validated_b(b_path)
    s48, offs = sample48()
    adv, n_units = adverse_pool(rows)
    tasks = []
    for (c, sd, f, t) in s48:
        tasks += [("arm0", c, sd, f, t, None, 0.0, s, None) for s in S_RANDOM]
        tasks += [("random", c, sd, f, t, sh, EPS_C, s, None) for sh in F.SHAPES for s in S_RANDOM]
    seen0 = {(tk[1], tk[2], tk[3], tk[4], tk[7]) for tk in tasks if tk[0] == "arm0"}
    for u in adv:
        for s in S_ADVERSE:
            if (u["cell"], u["seed"], u["family"], u["t"], s) not in seen0:
                tasks.append(("arm0", u["cell"], u["seed"], u["family"], u["t"], None, 0.0, s, None))
                seen0.add((u["cell"], u["seed"], u["family"], u["t"], s))
            tasks.append(("adverse", u["cell"], u["seed"], u["family"], u["t"], "adverse", u["eps"], s, u["offsets"]))
    keys = [list(tk[:8]) + [offsets_sha(tk[8]) if tk[8] is not None else None] for tk in tasks]
    info = dict(fingerprint=FINGERPRINT, b_sha256=b_sha, selection_seed=SELECTION_SEED, rotation_offsets=offs,
                sample=[list(x) for x in s48], adverse=[{k: v for k, v in u.items() if k != "offsets"} for u in adv],
                adverse_units=n_units, task_keys=keys, n_tasks=len(tasks),
                n_fits=sum(1 for tk in tasks if tk[0] != "arm0"))
    info["plan_id"] = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
    return tasks, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(F.OUT, "part1"))
    a = ap.parse_args()
    b_path, p_path = os.path.join(a.out, "b.jsonl"), os.path.join(a.out, "plan.json")
    tasks, info = plan(b_path)
    frozen = json.load(open(p_path)) if os.path.exists(p_path) else None
    if a.plan:
        if frozen and frozen["plan_id"] != info["plan_id"]:
            sys.exit(f"{p_path} is frozen (plan {frozen['plan_id']}); this would give {info['plan_id']}")
        json.dump(info, open(p_path, "w"), indent=1)
        print(json.dumps({k: v for k, v in info.items() if k not in ("sample", "task_keys")}, indent=1))
        return
    if not frozen:
        sys.exit(f"no frozen plan: run --plan first")
    if frozen["plan_id"] != info["plan_id"]:
        sys.exit(f"b.jsonl or the code changed since the plan was frozen ({frozen['plan_id']} != {info['plan_id']})")
    F.require_threads()
    pid = frozen["plan_id"]
    path = os.path.join(a.out, "c.jsonl")
    lk = F.lock(path)  # noqa: F841
    F.repair_tail(path)
    done, failed = F.read_records(path, key, FINGERPRINT)
    bad = [k for k, r in done.items() if r.get("plan_id") != pid]
    if bad:
        sys.exit(f"{path} holds {len(bad)} rows of another plan: new --out")
    tasks = [tk + (pid,) for tk in tasks if tuple(tk[:8]) not in done][: a.limit]
    tasks.sort(key=lambda tk: tk[0] == "arm0")  # fits first, grid reads last
    print(f"{len(tasks)} tasks -> {path} (build {FINGERPRINT}, plan {pid}; {len(done)} done, {len(failed)} failed "
          f"before and retried)", flush=True)
    t0 = time.time()
    with Pool(a.procs) as pool, open(path, "a") as f:
        for i, row in enumerate(pool.imap_unordered(F.Guarded(run_task, KEYFIELDS), tasks)):
            if "failed" in row:
                row["plan_id"] = pid
            F.append(f, row)
            tag = "FAILED " + row["failed"].splitlines()[-1] if "failed" in row else f"{row.get('seconds', 0)} s"
            print(f"[{i + 1}/{len(tasks)}] {key(row)} {tag} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
