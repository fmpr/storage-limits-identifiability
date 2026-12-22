"""Record loading and comparison helpers for the supplement scripts."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from experiments.paths import results
from reproduce.paper_numbers import MISMATCH, pct, rnd, show


def records(*parts):
    with open(results(*parts), encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def document(*parts):
    with open(results(*parts), encoding="utf-8") as file:
        return json.load(file)


def window_key(row):
    return tuple(row[field] for field in ("cell", "seed", "family", "t"))


def fit_key(row):
    return (*window_key(row), float(row["s"]))


def grid_fits():
    for path in sorted(Path(results("estimator", "grid")).glob("k*/fits.jsonl")):
        yield from records("estimator", "grid", path.parent.name, path.name)


def span(values, fmt=rnd):
    return f"{fmt(min(values))}--{fmt(max(values))}"


def of(count, total):
    return f"{count:,} of {total:,}"


def finish():
    print(f"\n{len(MISMATCH)} mismatch(es)")
    raise SystemExit(bool(MISMATCH))
