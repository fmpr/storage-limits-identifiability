"""Recompute the outlet probe, paired recount and map checks in Supplement G.5.

Usage: python reproduce/supplement/g5_outlets.py
Reads connected and outlets episode records and the saved first-action maps
and identified bases from outlets. Replays the baseline contact probe.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations

import numpy as np

from common import finish, of, pct, records, results, show, span
from episodes import make_episode
from rhplan.executor import execute
from rhplan.rollout import forecast

HORIZON, WINDOW = 3, 10
ARMS = ("connected", "random", "connected_outlet")
FAMILIES = ("constant", "step", "event_response")


def baseline_probe():
    shares = []
    for regions in (6, 4):
        calls = contact = 0
        for seed in range(100, 104):
            for family in FAMILIES:
                inst, cfg, sched, rcfg, ep = make_episode(
                    seed, family, "H3b1", "tracking", 12, regions,
                    regime=dict(kappa=0.0, partition="connected", recovery=False))
                outlets = np.asarray(inst.outlet_nodes)
                for t in range(len(ep.actions)):
                    x = forecast(inst, t, cfg.horizon, rcfg.events)
                    res = execute(inst, ep.states[t], x, sched.plan_at(t, cfg), cfg)
                    contact += bool(np.asarray(res.active["s_lo"])[:, outlets].any())
                    calls += 1
        shares.append(contact / calls)
    show("baseline calls with an active outlet floor somewhere in the horizon (%)",
         span(shares, pct), "58--64")


def episode_table(study, arm):
    return {(r["episode"]["seed"], r["episode"]["family"]): r
            for r in records(study, arm, "k0.0", "12-4", "episodes.jsonl")
            if r["episode"]["mode"] == "tracking" and not r["episode"].get("excluded")}


def windows(row):
    return (w for w in row["windows"] if w["Hp"] == WINDOW and w["exact_kind"] == "exact" and w["d_exact"] is not None)


def paired_recount():
    count = 0
    for arm in ARMS:
        base, reserve = (episode_table(study, arm) for study in ("connected", "outlets"))
        before, after = ({(*key, w["t"]): w for key, row in table.items() for w in windows(row)}
                         for table in (base, reserve))
        matched = before.keys() & after.keys()
        for (seed, family), row in reserve.items():
            if family != "constant" or all(row["episode"]["partition"]["outlets_per_region"]):
                continue
            keys = [k for k in matched if k[0] == seed]
            assert keys
            baseline_share = F(sum(before[k]["d_exact"] == 12 for k in keys), len(keys))
            count += baseline_share > 0
    show("four-region cases with an outlet-free region and positive paired baseline share", count, 24)


def transpose(matrix):
    return [list(row) for row in zip(*matrix)]


def multiply(left, right):
    return [[sum(a * b for a, b in zip(row, col)) for col in zip(*right)] for row in left]


def rref(matrix):
    reduced = [row[:] for row in matrix]
    pivots = []
    for col in range(len(reduced[0])):
        row = len(pivots)
        pivot = next((i for i in range(row, len(reduced)) if reduced[i][col]), None)
        if pivot is None:
            continue
        reduced[row], reduced[pivot] = reduced[pivot], reduced[row]
        scale = reduced[row][col]
        reduced[row] = [x / scale for x in reduced[row]]
        for i, other in enumerate(reduced):
            if i != row and other[col]:
                reduced[i] = [a - other[col] * b for a, b in zip(other, reduced[row])]
        pivots.append(col)
        if len(pivots) == len(reduced):
            break
    return reduced[:len(pivots)], pivots


def rank(matrix):
    return len(rref(matrix)[1]) if matrix and matrix[0] else 0


def nullspace(matrix):
    reduced, pivots = rref(matrix)
    width = len(matrix[0])
    basis = []
    for free in sorted(set(range(width)) - set(pivots)):
        vector = [F(int(i == free)) for i in range(width)]
        for row, col in enumerate(pivots):
            vector[col] = -reduced[row][free]
        basis.append(vector)
    return basis


def pattern_coefficients(fixed):
    free = [j for j in range(HORIZON) if j not in fixed]
    if 0 in fixed:
        return [F(0)] * HORIZON
    levels = [[F(int(j <= i)) for j in free] for i in range(HORIZON)]
    transposed = transpose(levels)
    gram = multiply(transposed, levels)
    for i, row in enumerate(gram):
        row[i] += F(1, 100)
    size = len(free)
    augmented = [row + [F(int(i == j)) for j in range(size)] for i, row in enumerate(gram)]
    inverse = [row[size:] for row in rref(augmented)[0]]
    return [-x for x in multiply(inverse, transposed)[free.index(0)]]


def outlet_patterns(jobs, n_edges, regions, numeric_patterns):
    directions = [np.kron(np.eye(HORIZON)[k], np.ones(regions)) for k in range(HORIZON)]
    geometric, matched = [], []
    for action_map in jobs:
        if np.isnan(action_map).any():
            geometric.append(None)
            matched.append(None)
            continue
        response = np.asarray([action_map @ d for d in directions])
        outlet = response[:, n_edges:]
        confined = np.abs(response[:, :n_edges]).max() < 1e-9 and np.ptp(outlet, axis=1).max() < 1e-9
        geometric.append(bool(confined))
        pattern = False
        if confined:
            mean = outlet.mean(axis=1)
            pattern = next((key for key, v in numeric_patterns.items() if np.abs(mean - v).max() < 1e-7), False)
        matched.append(pattern)
    return geometric, matched


def confined_window(patterns, scalar, basis, regions):
    equations = [[F(0)] * (WINDOW + HORIZON - 1) for _ in range(WINDOW)]
    for j, fixed in enumerate(patterns):
        equations[j][j:j + HORIZON] = scalar[fixed]
    future = [row[HORIZON:] for row in equations]
    q = rank(equations) - rank(future)

    # Combinations that cancel all future schedule entries give the uniform
    # functionals on the current plan. Their kernel must be invisible.
    functionals = multiply(nullspace(transpose(future)), [row[:HORIZON] for row in equations])
    missing = (nullspace(functionals) if rank(functionals) else
               [[F(int(i == j)) for i in range(HORIZON)] for j in range(HORIZON)])
    repeated = np.repeat(np.asarray(missing, dtype=float), regions, axis=1)
    if basis.shape[0]:
        dots = np.abs(basis @ repeated.T)
        norms = np.linalg.norm(basis, axis=1)[:, None] * np.linalg.norm(repeated, axis=1)[None, :]
        assert np.max(dots / norms) <= 1e-9
    return q


def map_checks():
    scalar = {fixed: pattern_coefficients(fixed)
              for count in range(HORIZON + 1) for fixed in combinations(range(HORIZON), count)}
    numeric = {key: np.asarray(value, dtype=float) for key, value in scalar.items()}
    totals = Counter()
    regions = 4
    width = HORIZON * regions
    for arm in ARMS:
        for (seed, family), row in episode_table("outlets", arm).items():
            e = row["episode"]
            outlets = e["partition"]["outlets_per_region"]
            covered = all(outlets)
            parts = ("outlets", arm, "k0.0", "12-4", "maps", f"{seed}_{family}_tracking_H3b1.npz")
            with np.load(results(*parts)) as saved:
                jobs = saved["Jobs"]
                if covered:
                    assert jobs.shape[1] - e["n_edges"] == regions and all(x == 1 for x in outlets)
                geometric, matched = outlet_patterns(jobs, e["n_edges"], regions, numeric)
                for w in windows(row):
                    t, d = w["t"], w["d_exact"]
                    basis = saved[f"basis_t{t}_h{WINDOW}"]
                    t_end = t + WINDOW
                    if not covered:
                        if d == width:
                            totals["outlet-free full"] += 1
                            orthogonal, _ = np.linalg.qr(basis.T)
                            identified = []
                            for h in (1, 2):
                                direction = np.zeros(width)
                                direction[h * regions:(h + 1) * regions] = 1 / np.sqrt(regions)
                                error = direction - orthogonal @ (orthogonal.T @ direction)
                                identified.append(np.linalg.norm(error) < 1e-6)
                            totals["both totals"] += all(identified)
                        continue

                    totals["covered"] += 1
                    segment = matched[t:t_end]
                    if d == width - 1:
                        totals["rank 11"] += 1
                        if None not in geometric[t:t_end] and False in geometric[t:t_end]:
                            totals["rank 11 with non-confined step"] += 1
                    if any(s is None for s in segment):
                        continue
                    if all(s is not False for s in segment):
                        q = confined_window(segment, scalar, basis, regions)
                        assert d <= width - (HORIZON - q)
                        totals["confined"] += 1
                        totals["no total"] += q == 0

    show("complete full-plan windows with an outlet-free region", totals["outlet-free full"], 587)
    show("those windows with both network totals identified", of(totals["both totals"], totals["outlet-free full"]), "587 of 587")
    show("outlet-covered windows confined at every call", of(totals["confined"], totals["covered"]), "974 of 1,333")
    show("confined windows with no identified network total", totals["no total"], 130)
    show("outlet-covered rank-11 windows with a non-confined call",
         of(totals["rank 11 with non-confined step"], totals["rank 11"]), "33 of 33")


def main():
    baseline_probe()
    paired_recount()
    map_checks()
    finish()


if __name__ == "__main__":
    main()
