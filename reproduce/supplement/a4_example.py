"""Solve the two KKT systems in Supplement A.4 with exact rational arithmetic.

Usage: python reproduce/supplement/a4_example.py
Uses the two-node, two-day fixture in the supplement. Reads no records.
"""

from fractions import Fraction as Fr
from math import lcm

from common import finish, show
from exact import rank_q, solve_exact

# The action order is transfer, drain, transfer, drain. The rows below
# give the action coefficients of the predicted levels at each node.
LEVELS = (
    ((-1, 0, 0, 0), (1, -1, 0, 0)),
    ((-1, 0, -1, 0), (1, -1, 1, -1)),
)
INITIAL = (5, 1)
INFLOW = (1, 0)
CAPACITY, STORAGE = 5, 20
RHO = Fr(1, 100)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def solve(target, days):
    totals = [tuple(a + b for a, b in zip(*pair)) for pair in LEVELS]
    zero_levels = [tuple(s + day * x for s, x in zip(INITIAL, INFLOW)) for day in (1, 2)]
    zero_totals = [sum(pair) for pair in zero_levels]
    columns = list(zip(*totals))
    hessian = [[2 * (dot(u, v) + (RHO if i == j else 0)) for j, v in enumerate(columns)]
               for i, u in enumerate(columns)]
    held = [tuple(-x for x in LEVELS[day][1]) for day in days]
    kkt = [a + list(b) for a, b in zip(hessian, zip(*held))]
    kkt.extend(list(a) + [0] * len(held) for a in held)
    # Solve the point and both target derivatives with the same KKT matrix.
    rhs = [[2 * dot(col, [t - z for t, z in zip(target, zero_totals)]), *(2 * x for x in col)]
           for col in columns]
    rhs.extend([zero_levels[day][1], 0, 0] for day in days)
    scale = lcm(*(Fr(x).denominator for row in kkt for x in row))
    solution = solve_exact([[int(scale * x) for x in row] for row in kkt],
                           [[Fr(scale * x) for x in row] for row in rhs])
    actions = [row[0] for row in solution[:4]]
    multipliers = [row[0] for row in solution[4:]]
    levels = [tuple(z + dot(row, actions) for z, row in zip(base, rows))
              for base, rows in zip(zero_levels, LEVELS)]
    jacobian = [row[1:] for row in solution[:2]]
    assert all(0 < a < CAPACITY for a in actions)
    assert all(0 < s < STORAGE or (s == 0 and node == 1 and day in days)
               for day, pair in enumerate(levels) for node, s in enumerate(pair))
    assert all(mu > 0 for mu in multipliers)
    return actions, multipliers, levels, jacobian


def main():
    ranks = []
    for label, target, days, expected in (
        ("end floor", (Fr("6.01"), Fr("4.97")), (1,),
         (1, [1, 1, 1, 2], [Fr(1, 50)], [(5, 1), (5, 0)],
          [[Fr(-25, 5176), Fr(-1275, 2588)], [Fr(-5075, 5176), Fr(-25, 2588)]], 2)),
        ("both floors", (Fr("3.97"), Fr("3.98")), (1, 0),
         (2, [2, 3, 1, 1], [Fr(1, 50), Fr(1, 50)], [(4, 0), (4, 0)],
          [[Fr(-2550, 2651), Fr(-50, 2651)]] * 2, 1)),
    ):
        actions, multipliers, levels, jacobian = solve(target, days)
        rank = rank_q(jacobian, 2)
        ranks.append(rank)
        held = sum(level == 0 for pair in levels for level in pair)
        actual = (held, actions, multipliers, levels, jacobian, rank)
        for name, got, printed in zip(("held floors", "schedule", "multipliers", "levels", "first-action map", "rank"),
                                      actual, expected):
            if name in ("schedule", "multipliers"):
                got, printed = tuple(map(str, got)), tuple(map(str, printed))
            elif name == "levels":
                got, printed = [tuple(map(str, row)) for row in got], [tuple(map(str, row)) for row in printed]
            elif name == "first-action map":
                got, printed = [list(map(str, row)) for row in got], [list(map(str, row)) for row in printed]
            show(f"{label} {name}", got, printed)
    show("rank change when the first predicted floor is held", tuple(ranks), (2, 1))
    finish()


if __name__ == "__main__":
    main()
