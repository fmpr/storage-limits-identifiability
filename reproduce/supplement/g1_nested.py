"""Recount the nested-target comparison in Supplement G.1 (target construction).

Usage: python reproduce/supplement/g1_nested.py
Reads sweep/k0.0/12-R/episodes.jsonl (targets drawn separately for each partition) and
sweep-nested/12-R/episodes.jsonl (targets for larger regions summed from targets drawn per node),
R = 4 and 6. Counts tracking windows of ten days that identify the full plan (3R directions). The nested records
also hold a second executor configuration; only the sweep's configuration (H3b1) is compared. The nested records come from an earlier build than the sweep;
that build's own separate-target windows equal the sweep's window by window (checked when the records were staged).
"""

from collections import Counter

from common import finish, of, records, show

HP = 10
CONFIG = "H3b1"


def full_plan_windows(*parts, nested):
    per_network, total = Counter(), 0
    for row in records(*parts):
        episode = row["episode"]
        if (episode["mode"] != "tracking" or episode["config"] != CONFIG
                or bool(episode.get("nested")) != nested):
            continue
        full = 3 * episode["regions"]
        for window in row["windows"]:
            if window["Hp"] != HP:
                continue
            total += 1
            per_network[episode["seed"]] += window["d_exact"] == full
            per_network.setdefault(episode["seed"], 0)
    return per_network, total


def main():
    for regions, printed in ((4, ("321", "411")), (6, ("277", "295"))):
        cell = f"12-{regions}"
        base, n_base = full_plan_windows("sweep", "k0.0", cell, "episodes.jsonl", nested=False)
        summed, n_summed = full_plan_windows("sweep-nested", cell, "episodes.jsonl", nested=True)
        show(f"{regions} regions, separate targets: full-plan windows", of(sum(base.values()), n_base), f"{printed[0]} of 504")
        show(f"{regions} regions, summed targets: full-plan windows", of(sum(summed.values()), n_summed), f"{printed[1]} of 504")
        if regions == 4:
            assert set(base) == set(summed)
            higher = sum(summed[k] > base[k] for k in base)
            show("networks with more full-plan windows under summed targets (4 regions)", of(higher, len(base)), "8 of 8")
    finish()


if __name__ == "__main__":
    main()
