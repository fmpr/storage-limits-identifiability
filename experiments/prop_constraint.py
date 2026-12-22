"""Check the rank-one constraint update exactly on a two-node fixture and on logged windows.

Tracking mode only: the reduced executor QP has constant Hessian Q, the plan enters only the linear term (Dc), and every
constraint is plan-independent (Dd = 0). On an active set A (LICQ), dy/du = J_A = -T_A Dc with
T_A = Z (Z'QZ)^-1 Z', Z a basis of ker C_A. J_A depends on A only, not on the point. For an active row h of A, with
A- = A minus h, T = T_{A-}, J = J_{A-}, O = first-action rows:
    J_A = J - T h (h'T h)^-1 h'J                                  (update identity)
    rank(O J_A) = rank(O J) + 1  iff  p = O T h not in col(O J)  and  q = h'J not in row(O J)   (proposition)
    rank(O J_A) = rank(O J) - 1  iff  p in col(O J), q in row(O J) and the rank-one update cancels a direction.
Per active row: the identity (exact), both conditions, the step rank change, and (windows) the change in d_ex, the
number of identified current-plan directions, when that one row is removed at that one step. Also, per window, d_ex with
every node-level row (s_lo, s_hi) removed at every step.
Usage: python experiments/prop_constraint.py fixture | window [--partition ARM] [--grid CELLDIR] <cell> <seed> <family> <t> [...]  (prints markdown)
ARM: random (default) | connected | connected_outlet. With --grid the rebuilt episode must match the logged
fingerprint.
       python experiments/prop_constraint.py attribution CELL ARM GRIDDIR SEEDS OUT.jsonl [PROCS]   (the fixed subsample: every anchor
of the seeds, all families, tracking H3b1 H' = 10; skips recorded with reasons, never dropped)
"""
from __future__ import annotations

import os
import sys
from fractions import Fraction as Fr

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from exact import PQP, Singular, kkt, lift, null_rational, rank_q, row_key, sources  # noqa: E402

NODE_KEYS = ("s_lo", "s_hi")


def T_times(P, A, h):
    """Exact T_A h: the KKT response of y to a linear-term change of -h with the rows A held (Dd = 0)."""
    P2 = PQP(Q=P.Q, c0=[0] * P.n, Dc=-np.asarray(h, np.int64).reshape(-1, 1), C=P.C, d0=[0] * P.mc,
             Dd=np.zeros((P.mc, 1), np.int64), obs=P.obs)
    return [r[0] for r in kkt(P2, A).Jy]


def row_analysis(P, A, i):
    """Remove row i from A; return the exact quantities of the proposition, or None if A minus i fails LICQ."""
    Am = sorted(set(A) - {i})
    try:
        Jm = kkt(P, Am).Jy
    except Singular:
        return None
    Jp = kkt(P, A).Jy
    h = [int(v) for v in P.C[i]]
    Th = T_times(P, Am, h)
    hTh = sum((hv * t for hv, t in zip(h, Th) if hv), Fr(0))
    q = [sum((h[v] * Jm[v][j] for v in range(P.n) if h[v]), Fr(0)) for j in range(P.d)]
    upd = [[Jm[v][j] - Th[v] * q[j] / hTh for j in range(P.d)] for v in range(P.n)] if hTh else None
    OJm, OJp = [Jm[v] for v in P.obs], [Jp[v] for v in P.obs]
    p = [Th[v] for v in P.obs]
    rm, rp = rank_q(OJm, P.d), rank_q(OJp, P.d)
    c1 = rank_q([row + [pv] for row, pv in zip(OJm, p)], P.d + 1) > rm  # p not in col(OJ)
    c2 = rank_q(OJm + [q], P.d) > rm  # q not in row(OJ)
    cancel = None
    if not c1 and not c2:
        # O J_A = O J - p r' with r' = q / h'Th drops rank iff r'x = 1 for any x with O J x = p
        # (r'x does not depend on the choice of x, because q is in row(O J)).
        K = null_rational([[Fr(v) for v in row] + [-Fr(pv)] for row, pv in zip(OJm, p)], P.d + 1)
        v = next(k for k in K if k[P.d] != 0)
        cancel = sum((q[j] * v[j] / v[P.d] for j in range(P.d)), Fr(0)) / hTh
    pred = 1 if (c1 and c2) else (-1 if cancel == 1 else 0)
    return dict(row=row_key(P, i), hTh=hTh, identity=upd == Jp, rank_minus=rm, rank_plus=rp, c1=c1, c2=c2,
                cancel=cancel, pred=pred, OJm=OJm, q_zero=all(v == 0 for v in q))


def fmt_row(k):
    key, t, j = k
    return f"{key}[{t},{j}]"


def fixture():
    from fixtures_core import classify_at, instance
    from rhplan.executor import ExecutorConfig
    inst = instance([[-1, 0], [1, -1]], [[1, 1]], [2, 0])
    cfg = ExecutorConfig(horizon=2, block_len=1, mode="tracking")
    P, sc, res = classify_at(inst, cfg, np.array([[2.], [.5]]))
    print("## Two-node fixture (P1)\n")
    print(f"status {sc.status}; actions a_0 = {np.round(res.a[0], 6).tolist()}, levels s_1, s_2 = "
          f"{np.round(res.s, 6).tolist()}; strong rows {[fmt_row(row_key(P, i)) for i in sc.strong]}\n")
    print("J_obs (first action x plan):", [[str(v) for v in r] for r in sc.Jobs], "\n")
    report_rows(P, sc.strong)


def report_rows(P, A, keys=None):
    out = []
    print("| row | h'Th | identity | rank O J(A-) | rank O J(A) | p notin col | q notin row | q = 0 | predicted change |")
    print("|---|---|---|---|---|---|---|---|---|")
    for i in A:
        k = row_key(P, i)
        if keys and k[0] not in keys:
            continue
        r = row_analysis(P, A, i)
        if r is None:
            print(f"| {fmt_row(k)} | LICQ fails without it | | | | | | | |")
            continue
        ok = r["rank_plus"] - r["rank_minus"] == r["pred"]
        print(f"| {fmt_row(k)} | {float(r['hTh']):.3g} | {r['identity']} | {r['rank_minus']} | {r['rank_plus']} | "
              f"{r['c1']} | {r['c2']} | {r['q_zero']} | {r['pred']}{'' if ok else ' MISMATCH'} |")
        out.append((i, r))
    print()
    return out


def window(cell, seed, family, t, partition="random", logged=None):
    """One window's floor attribution. ``logged``: the first-pass episode record (episodes.jsonl) of this episode; the
    rebuilt episode must match its fingerprint, or the replay is refused. Returns a dict in every case: a skipped window
    (excluded network, anchor beyond the terminated prefix, a step not smooth) has ``skipped`` = the reason and no rows (``rows`` = 0).
    ``detail``: one entry per active (strong) node-level floor, with node, horizon day, outlet or not, the (i)/(ii)
    conditions, the classification and the change in d_ex when that one row is removed; ``weak_node_rows`` counts
    degenerate weak node rows, which are not in the strong set and so not attributed (stated, not hidden)."""
    from est_grade import HP, episode
    from episodes import check_fingerprint, episode_fingerprint
    from core import selections
    from episodes import analyse_step
    from sweep_exact_strength import profiled_information
    from rhplan.executor import execute
    from rhplan.instance import NoAdmissiblePartition
    head = dict(cell=cell, partition=partition, seed=seed, family=family, t=t,
                outlet_reserve=((logged or {}).get("regime") or {}).get("outlet_reserve"))

    def skip(reason):
        print(f"## {cell} [{partition}] seed {seed} {family} t {t}: skipped, {reason}\n")
        return dict(head, skipped=reason, detail=[], rows=0, weak_node_rows=0)

    try:
        reserve = ((logged or {}).get("regime") or {}).get("outlet_reserve")  # rebuilt from the logged regime
        inst, cfg, sched, ep, xs, _ = episode(seed, family, cell, partition, reserve)
    except NoAdmissiblePartition as e:
        return skip(f"excluded network: {e}")
    if logged is not None:  # the whole logged regime must be what est_grade.episode rebuilt from (not only the reserve)
        from episodes import regime_of
        from est_grade import CELLS, regime as est_regime
        want = regime_of(logged.get("regime"))
        got = regime_of(est_regime(CELLS[cell][1], partition, reserve))
        assert want == got, f"logged regime {want} is not the attribution rebuild's {got} (seed {seed} {family})"
        for k, v in (("config", "H3b1"), ("mode", "tracking"), ("nodes", 12), ("regions", CELLS[cell][0]), ("nested", False)):
            assert logged.get(k, v) == v, f"logged {k} {logged.get(k)!r}, the attribution rebuild uses {v!r}"
    fp_ok = check_fingerprint(logged, inst, sched, ep) if logged is not None else None
    fp = episode_fingerprint(inst, sched, ep)
    assert (inst.partition_info or {}).get("arm", "random") == partition, "instance partition differs from the request"
    head.update(partition_info=inst.partition_info, fingerprint=fp, fingerprint_ok=fp_ok,
                source_fingerprint=(logged or {}).get("fingerprint"))
    if t + HP > int(ep.actions.shape[0]):
        return dict(skip(f"window t..t+{HP - 1} beyond the executed prefix ({int(ep.actions.shape[0])} steps)"), **{
            k: head[k] for k in ("partition_info", "fingerprint", "fingerprint_ok")})
    R = int(inst.n_regions)
    outlets = set(int(o) for o in inst.outlet_nodes)
    Es, cols, cur = selections(cfg, t, HP, R)
    d_u = cfg.n_blocks * R
    src0 = [int(np.flatnonzero(Es[0][k])[0]) for k in range(d_u)]
    steps = []
    for j in range(HP):
        u = sched.plan_at(t + j, cfg)
        res = execute(inst, ep.states[t + j], xs[t + j], u, cfg)
        P, sc = analyse_step(inst, cfg, ep.states[t + j], xs[t + j], u, res)
        if sc.status not in ("smooth", "inert_cert", "inert_act"):
            # inert_enum reports a full-dimensional piece's map, which need not be the strong-row KKT map used below
            # (exact.classify), so the counterfactual Jacobians would not be comparable.
            return dict(skip(f"step {j} status {sc.status}"), **{k: head[k] for k in ("partition_info", "fingerprint", "fingerprint_ok")})
        steps.append((P, sc))

    def d_ex(Jobs_list):
        Mq = [row for j in range(HP) for row in lift(Jobs_list[j], sources(Es[j]))]
        return profiled_information(Mq, src0)["rank"]

    base = [sc.Jobs for _, sc in steps]
    d0 = d_ex(base)
    nodeless = []
    for P, sc in steps:
        A = [i for i in sc.strong if row_key(P, i)[0] not in NODE_KEYS]
        try:
            nodeless.append([kkt(P, A).Jy[v] for v in P.obs])
        except Singular:
            nodeless.append(None)
    d_nl = d_ex(nodeless) if all(x is not None for x in nodeless) else None
    n_node = sum(row_key(P, i)[0] in NODE_KEYS for P, sc in steps for i in sc.strong)
    n_weak = sum(row_key(P, i)[0] in NODE_KEYS for P, sc in steps for i in sc.weak)
    print(f"## {cell} [{partition}] seed {seed} {family} t {t}: d_u {d_u}, d_ex {d0}; {n_node} active node rows over {HP} steps "
          f"({n_weak} weak node rows not attributed); d_ex with every node row removed: {d_nl}\n")
    print("| step | node row | node | outlet | step rank O J(A-) -> O J(A) | predicted | p notin col | q notin row | identity | d_ex without it |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    tally = dict(rows=0, plus=0, zero=0, minus=0, mism=0, pred_mism=0, ident_fail=0, informative=0, c1_fail=0, c2_fail=0, licq=0, minus_viol=0)
    rows = []
    for j, (P, sc) in enumerate(steps):
        for i in sc.strong:
            k = row_key(P, i)
            if k[0] not in NODE_KEYS:
                continue
            tally["rows"] += 1
            node, is_out = k[2], k[2] in outlets
            r = row_analysis(P, sc.strong, i)
            if r is None:
                tally["licq"] += 1
                rows.append(dict(step=j, key=k[0], horizon_day=k[1], node=node, outlet=is_out, skipped="LICQ fails without the row"))
                print(f"| {j} | {fmt_row(k)} | {node} | {is_out} | LICQ fails without it | | | | | |")
                continue
            dr = r["rank_plus"] - r["rank_minus"]
            tally[{1: "plus", 0: "zero", -1: "minus"}[dr]] += 1
            tally["mism"] += (dr == 1) != (r["c1"] and r["c2"])
            tally["pred_mism"] += dr != r["pred"]  # full classification: +1 iff (i)+(ii); -1 iff cancellation scalar = 1
            tally["ident_fail"] += not r["identity"]
            tally["c1_fail"] += not r["c1"]
            tally["c2_fail"] += not r["c2"]
            tally["minus_viol"] += dr == -1 and (r["c1"] or r["c2"])  # a drop needs p in col and q in row
            alt = list(base)
            alt[j] = r["OJm"]
            dm = d_ex(alt)
            tally["informative"] += dm < d0
            rows.append(dict(step=j, key=k[0], horizon_day=k[1], node=node, outlet=is_out, c1=bool(r["c1"]), c2=bool(r["c2"]),
                             pred=r["pred"], rank_change=dr, identity=bool(r["identity"]), d_ex_without=dm))
            print(f"| {j} | {fmt_row(k)} | {node} | {is_out} | {r['rank_minus']} -> {r['rank_plus']} | {r['pred']:+d} | {r['c1']} | {r['c2']} | "
                  f"{r['identity']} | {dm} |")
    print(f"\nTally: {tally}\n")
    return dict(head, d_u=d_u, d_ex=d0, d_nodeless=d_nl, detail=rows, weak_node_rows=n_weak, skipped=None, **tally)


def attribution_tasks(seeds, families, hp=10):
    """The fixed attribution subsample: every anchor of the given seeds, all families."""
    from core import ANCHORS
    return [(s, f, t) for s in seeds for f in families for t in ANCHORS]


def _attr_worker(task):
    import contextlib
    import io
    cell, s, f, t, part, logged = task
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = window(cell, s, f, t, part, logged)
    out["md"] = buf.getvalue()
    return out


def attribution(cell, part, grid, seeds, procs, out_path):
    """Run the attribution subsample for one arm and cell; one JSON line per window (skips included, with reasons)."""
    import json
    from multiprocessing import Pool
    from episodes import parse_seed_list, partition_of
    from rhplan.plans import FAMILIES
    recs = {}
    for line in open(os.path.join(grid, "episodes.jsonl")):
        e = json.loads(line)["episode"]
        if e["mode"] == "tracking" and e["config"] == "H3b1" and not e.get("excluded"):
            assert partition_of(e) == part, f"{grid} holds partition {partition_of(e)}, asked for {part}"
            assert (e["seed"], e["family"]) not in recs, f"{grid}: duplicate episode record for seed {e['seed']} {e['family']}"
            recs[(e["seed"], e["family"])] = e
    from episodes import assert_one_reserve
    assert_one_reserve(list(recs.values()), grid)
    excluded = set()
    if os.path.exists(os.path.join(grid, "excluded.jsonl")):
        excluded = {(json.loads(l)["episode"]["seed"]) for l in open(os.path.join(grid, "excluded.jsonl"))}
    tasks = []
    for s, f, t in attribution_tasks(parse_seed_list(seeds), FAMILIES):
        if (s, f) in recs:
            tasks.append((cell, s, f, t, part, recs[(s, f)]))
        elif s in excluded:
            tasks.append((cell, s, f, t, part, None))  # window() records the exclusion as a skip
        else:
            raise SystemExit(f"no first-pass record for seed {s} {f} in {grid}: refusing to replay without its fingerprint")
    with Pool(procs) as pool, open(out_path, "w") as fh:
        for i, r in enumerate(pool.imap_unordered(_attr_worker, tasks)):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"[{i + 1}/{len(tasks)}] seed {r['seed']} {r['family']} t {r['t']} "
                  f"{'skipped: ' + r['skipped'] if r.get('skipped') else str(r['rows']) + ' rows'}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "fixture":
        fixture()
    elif sys.argv[1] == "attribution":  # attribution CELL ARM GRIDDIR SEEDS OUT [PROCS]  (e.g. k0.0/12-4 connected DIR 100-103 out.jsonl 12)
        _, _, cell, arm, gdir, seeds, outp, *pr = sys.argv
        attribution(cell, arm, os.path.expanduser(gdir), seeds, int(pr[0]) if pr else 2, os.path.expanduser(outp))
    else:
        import json
        a = sys.argv[2:]
        part, grid = "random", None
        for flag in ("--partition", "--grid"):  # --grid DIR: the cell directory whose episodes.jsonl holds the first pass
            if flag in a:
                i = a.index(flag)
                val = a[i + 1]
                del a[i:i + 2]
                part, grid = (val, grid) if flag == "--partition" else (part, os.path.expanduser(val))
        recs = {}
        if grid:
            from episodes import partition_of
            for line in open(os.path.join(grid, "episodes.jsonl")):
                e = json.loads(line)["episode"]
                if e["mode"] == "tracking" and e["config"] == "H3b1" and not e.get("excluded"):
                    assert partition_of(e) == part, f"{grid} holds partition {partition_of(e)}, asked for {part}"
                    assert (e["seed"], e["family"]) not in recs, f"{grid}: duplicate episode record for seed {e['seed']} {e['family']}"
                    recs[(e["seed"], e["family"])] = e
            from episodes import assert_one_reserve
            assert_one_reserve(list(recs.values()), grid)
        for c, s, f, t in zip(a[0::4], a[1::4], a[2::4], a[3::4]):
            window(c, int(s), f, int(t), part, recs[(int(s), f)] if grid else None)  # KeyError: no first-pass record, refused
