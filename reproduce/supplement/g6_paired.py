"""Recompute paired estimator ratios and the search recount in Supplement G.6.

Usage: python reproduce/supplement/g6_paired.py
Reads estimator/grid fits and estimator/better-point search records.
"""

import numpy as np

from common import finish, grid_fits, of, rnd, show
from d_better_point import found_count, power


def main():
    fits = []
    for row in grid_fits():
        if row["s"] > 0 and "arms" in row:
            arm = row["arms"]["truth_free"]
            if arm.get("matched") and "z2" in arm["est"]:
                fits.append((row["s"], arm["est"]["z2"], arm["matched"]["z2"]))

    for noise, median, interval in ((0.01, "1.01", "1.00--1.12"), (0.1, "1.07", "0.96--1.35")):
        ratios = [np.sqrt(est / matched) for s, est, matched in fits if s == noise and matched > 0]
        lo, hi = np.percentile(ratios, [25, 75])
        show(f"median paired z ratio at noise {noise:.0%}", rnd(np.median(ratios)), median)
        show(f"interquartile range at noise {noise:.0%}", f"{rnd(lo)}--{rnd(hi)}", interval)

    _, known, _ = power()
    show("better points found among known cases", of(found_count(known), len(known)), "0 of 16")
    finish()


if __name__ == "__main__":
    main()
