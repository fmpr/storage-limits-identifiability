"""Recompute the connected-region comparisons in Supplement G.4.

Usage: python reproduce/supplement/g4_connected.py
Reads connected episode, exact-strength and attribution records. Replays two
connected networks for the profiled kernel and the independent rational check.
"""

from collections import Counter, defaultdict
from math import lcm
from pathlib import Path

from flint import fmpq_mat
import numpy as np

from common import finish, of, pct, records, results, rnd, show, span
from core import selections
from episodes import analyse_step, check_fingerprint
from est_grade import HP, episode
from exact import lift, sources
from rhplan.executor import execute
from sweep_exact_strength import profiled_information

ARMS = ("random", "connected")
FAMILIES = ("constant", "step", "event_response")


def episode_table(arm, kappa, regions):
    parts = ("connected", arm, f"k{kappa}", f"12-{regions}", "episodes.jsonl")
    return {(r["episode"]["seed"], r["episode"]["family"]): r
            for r in records(*parts) if r["episode"]["mode"] == "tracking"}


def complete_windows(row):
    return {w["t"]: w for w in row["windows"]
            if w["Hp"] == HP and w["method"] == "smooth" and w["exact_kind"] == "exact"}


def strength_table(arm, regions, episodes):
    parts = ("connected", arm, "k0.0", f"12-{regions}", "strength_exact.jsonl")
    exact = {}
    if Path(results(*parts)).is_file():
        for r in records(*parts):
            e = r["episode"]
            if e["mode"] == "tracking" and r["Hp"] == HP:
                assert e["fingerprint_ok"] and e["partition"] == arm
                assert e["source_fingerprint"] == episodes[e["seed"], e["family"]]["episode"]["fingerprint"]
                exact[e["seed"], e["family"], r["t"]] = r

    table = {}
    for (seed, family), row in episodes.items():
        e = row["episode"]
        threshold = e["cap_median"] / e["ref_median"]
        for t, w in complete_windows(row).items():
            key = seed, family, t
            strength = w["strength"]
            if strength is None:
                saved = exact[key]
                assert saved["d_exact"] == saved["rank_F"] == saved["d_ex"] == w["d_exact"]
                strength = saved["strength_exact"]
            assert len(strength) == w["d_exact"]
            table[key] = (w["d_exact"] == 3 * regions, np.count_nonzero(np.asarray(strength) >= threshold) == 3 * regions)
    return table


def matched_differences(base, changed):
    by_seed_family = defaultdict(list)
    for k in sorted(base.keys() & changed.keys()):
        by_seed_family[k[:2]].append(np.asarray(changed[k], dtype=int) - np.asarray(base[k], dtype=int))
    return by_seed_family


def per_network(rows, family=None, seeds=None):
    by_seed = defaultdict(list)
    for (seed, plan_type), values in rows.items():
        if (family is None or family == plan_type) and (seeds is None or seed in seeds):
            by_seed[seed].extend(values)
    return {seed: np.mean(values, axis=0) for seed, values in by_seed.items()}


def signed(value, places):
    return ("+" if value >= 0 else "") + rnd(value, places)


def strength_comparisons():
    for regions, arm, printed in ((6, "connected", "-0.076"), (4, "connected", "-0.049"),
                                  (4, "connected_outlet", "+0.004")):
        base, changed = (episode_table(a, "0.0", regions) for a in ("random", arm))
        diffs = matched_differences(strength_table("random", regions, base), strength_table(arm, regions, changed))
        _, noise = np.mean(list(per_network(diffs).values()), axis=0)
        show(f"{regions} regions, {arm} minus random, noise-aware share", signed(noise, 3), printed)
        if regions != 6:
            continue

        families = {family: per_network(diffs, family) for family in FAMILIES}
        for family, expected in zip(FAMILIES, (("-0.033", "-0.021"), ("-0.065", "-0.071"), ("-0.124", "-0.139"))):
            values = np.mean(list(families[family].values()), axis=0)
            for name, value, paper in zip(("exact", "noise-aware"), values, expected):
                show(f"six regions, {family}, {name} full-plan share difference", signed(value, 3), paper)

        transitions = defaultdict(set)
        for seed, family in base:
            if family != "event_response":
                continue
            partitions = [table[seed, family]["episode"]["partition"] for table in (base, changed)]
            assert partitions[0]["event_nodes"] == partitions[1]["event_nodes"]
            transitions[tuple(len(p["event_regions"]) for p in partitions)].add(seed)
        moved, other = transitions[1, 2], transitions[2, 2]
        show("inflow event moves from one region to two", of(len(moved), sum(map(len, transitions.values()))), "7 of 16")
        show("networks whose event still covers two regions", len(other), 9)
        for family, printed_moved in zip(FAMILIES, ("-0.11", "-0.18", "-0.31")):
            average = np.mean([families[family][seed][0] for seed in sorted(moved)])
            show(f"{family}, exact share difference where event moved", signed(average, 2), printed_moved)
        positive = [families["event_response"][seed][0] for seed in sorted(moved)
                    if families["event_response"][seed][0] > 0]
        show("networks with a gain in event-response share where event moved", len(positive), 1)
        show("event-response gain (percentage points)", signed(100 * max(positive), 0), "+5")
        gains = [np.mean([families[f][seed][0] for seed in sorted(other)]) for f in FAMILIES]
        show("average gain range where event still covers two regions", span(gains, lambda x: signed(x, 2)), "+0.02--+0.03")


def attribution():
    pooled = defaultdict(Counter)
    ceilings, outlet_floors = [], []
    at_first_level = full_after_release = 0
    for regions in (6, 4):
        for arm in ARMS:
            gains = Counter()
            logged = episode_table(arm, "0.0", regions)
            for row in records("connected", arm, "k0.0", f"12-{regions}", "attribution.jsonl"):
                if row.get("skipped"):
                    continue
                assert row["fingerprint_ok"]
                t = row["t"]
                exact = complete_windows(logged[row["seed"], row["family"]]).get(t)
                if exact is not None:
                    assert exact["d_exact"] == row["d_ex"]
                full_after_release += row["d_nodeless"] == 3 * regions
                for d in row["detail"]:
                    if d.get("skipped"):
                        continue
                    kind = "ceiling" if d["key"] == "s_hi" else "floor"
                    step_gain = d["rank_change"] == 1
                    if step_gain:
                        gains[kind] += 1
                        gains["outlet floor"] += kind == "floor" and d["outlet"]
                        at_first_level += d["horizon_day"] == 0
                    lower = d["d_ex_without"] < row["d_ex"]
                    for counter in (pooled["all"], pooled[kind]):
                        counter["total"] += 1
                        counter["lower"] += lower
                        counter["higher"] += d["d_ex_without"] > row["d_ex"]
                        counter["lower with step gain"] += lower and step_gain
                        counter["lower without step gain"] += lower and not step_gain
                        assert not lower or d["rank_change"] in (0, 1)
            ceilings.append(gains["ceiling"] / (gains["ceiling"] + gains["floor"]))
            outlet_floors.append(gains["outlet floor"] / gains["floor"])
    show("ceiling share of step-rank gains by cell (%)", span(ceilings, pct), "28--48")
    show("outlet share of floor step-rank gains by cell (%)", span(outlet_floors, pct), "62--90")
    show("first predicted level step-rank gains", at_first_level, 0)
    show("full-plan windows after formal removal of all storage limits", full_after_release, 0)
    for kind, count, share in (("all", "2,261 of 29,796", "7.6"), ("ceiling", "953 of 8,848", "10.8"),
                               ("floor", "1,308 of 20,948", "6.2")):
        c = pooled[kind]
        show(f"{kind} releases decreasing identification", of(c["lower"], c["total"]), count)
        show(f"{kind} releases decreasing identification (%)", rnd(100 * c["lower"] / c["total"], 1), share)
    all_rows = pooled["all"]
    show("releases increasing identification", all_rows["higher"], 484)
    show("identification decreases with a step-rank gain",
         of(all_rows["lower with step gain"], all_rows["lower"]), "2,146 of 2,261")
    still = all_rows["lower without step gain"]
    show("identification decreases at unchanged step rank", still, 115)
    show("share of identification decreases at unchanged step rank (%)", rnd(100 * still / all_rows["lower"], 1), "5.1")


def integer_row(row):
    scale = lcm(*(x.denominator for x in row))
    return [x.numerator * (scale // x.denominator) for x in row]


def rational_kernel(jobs, regions):
    """Project the stacked action-map kernel onto the current plan."""
    width = (len(jobs) + 2) * regions
    rows = []
    for j, job in enumerate(jobs):
        rows.extend([0] * (j * regions) + row + [0] * (width - (j + 3) * regions)
                    for row in job if any(row))
    reduced, rank = fmpq_mat(rows).rref()
    pivots = [next(p for p in range(width) if reduced[i, p]) for i in range(rank)]
    current = 3 * regions
    projected = []
    for col in sorted(set(range(width)) - set(pivots)):
        vector = [int(p == col) for p in range(current)]
        for i, p in enumerate(pivots):
            if p >= current:
                break
            vector[p] = -reduced[i, col]
        if any(vector):
            projected.append(vector)
    if not projected:
        return current, 0
    basis, dim = fmpq_mat(projected).rref()
    outside_region = [p for p in range(current) if p % regions]
    outside = [[basis[i, p] for p in outside_region] for i in range(dim)]
    return current - dim, dim - fmpq_mat(outside).rref()[1]


def kernel_comparisons():
    for regions, seed in ((4, 109), (6, 113)):
        selected = episode_table("connected", "0.0", regions)
        rounded_invisible = exact_invisible = total = 0
        region_zero_weights, supports = [], []
        for family in FAMILIES:
            cell = f"k0.0/12-{regions}"
            inst, cfg, sched, ep, xs, _ = episode(seed, family, cell, "connected")
            logged = selected[seed, family]
            assert check_fingerprint(logged["episode"], inst, sched, ep)
            maps = []
            for t in range(len(ep.actions)):
                target = sched.plan_at(t, cfg)
                res = execute(inst, ep.states[t], xs[t], target, cfg)
                _, sc = analyse_step(inst, cfg, ep.states[t], xs[t], target, res)
                assert sc.status in ("smooth", "inert_cert", "inert_act")
                maps.append(sc.Jobs)
            integer_maps = [[integer_row(row) for row in job] for job in maps] if regions == 4 else []
            current = cfg.n_blocks * regions
            assert cfg.block_len == 1 and cfg.n_blocks == 3
            for t, w in complete_windows(logged).items():
                Es, _, _ = selections(cfg, t, HP, regions)
                src0 = [int(np.flatnonzero(e)[0]) for e in Es[0]]
                matrix = [row for j, E in enumerate(Es) for row in lift(maps[t + j], sources(E))]
                profiled = profiled_information(matrix, src0)
                assert profiled["rank"] == w["d_exact"]
                basis = profiled["basis"]
                diagonal = np.diag(np.eye(current) - basis @ basis.T)
                weights = [round(sum(diagonal[r::regions]), 3) for r in range(regions)]
                rounded_invisible += weights[0] == cfg.n_blocks
                region_zero_weights.append(weights[0])
                supports.append(sum(w > 0 for w in weights))
                total += 1
                if regions == 4:
                    rank, region_only = rational_kernel(integer_maps[t:t + HP], regions)
                    assert rank == w["d_exact"]
                    exact_invisible += region_only == cfg.n_blocks
        if regions == 4:
            show("four-region outlier, maximum unidentified weight in the outlet-free region",
                 rnd(max(region_zero_weights), 0), "3")
            show("four-region outlier, windows with all three entries invisible (exact)", of(exact_invisible, total), "53 of 63")
        else:
            show("six-region outlier, regions with kernel support in every complete window", min(supports), 6)


def main():
    strength_comparisons()
    attribution()
    kernel_comparisons()
    finish()


if __name__ == "__main__":
    main()
