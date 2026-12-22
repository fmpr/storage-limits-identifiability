"""Recompute the harmed control and union of repaired tails in Supplement E.2.

Usage: python reproduce/supplement/e2_start_strategies.py
Reads the frozen plan and fit records in start-div-full.
"""

import json
from collections import defaultdict

from common import document, finish, results, rnd, show
import start_div as study
import start_div_report as report
from rev_fork import read_records


def study_rows():
    plan = document("start-div-full", "plan.json")
    # Authenticate the archived plan and match records to its build fingerprint.
    assert study.plan_hash(plan) == plan["plan_id"], "frozen plan checksum differs"
    done, failed = read_records(results("start-div-full", "runs.jsonl"), study.task_key, plan["fingerprint"])
    assert not failed, "failed fit records"
    planned = defaultdict(list)
    for task in plan["tasks"]:
        planned[tuple(task[:5])].append(task)

    for group, *fields in plan["cases"]:
        key = tuple(fields)
        fits = defaultdict(list)
        row_records = []
        for task in planned[key]:
            row = done[tuple(task)]
            row_records.append(row)
            fits[row["strategy"]].append(row)
        first = row_records[0]
        assert len({r["L_o"] for r in row_records}) == 1, key
        exact = {r["L_o_exact"] for r in row_records if "L_o_exact" in r}
        assert len(exact) <= 1, key
        info = dict(L_o=first["L_o"], L_o_exact=next(iter(exact), None), err_o=first["err_o"], z2_o=first["z2_o"],
                    d_ex=plan["rows"][json.dumps(fields)]["d_ex"])
        yield group, key, info, fits


def main():
    repaired = set()
    harmed = []
    for group, key, info, fits in study_rows():
        for strategy in ("A+8", "A+16", "B", "C", "D", "G", "H"):
            runs = [r for m in report.members(strategy) for r in fits[m]]
            if strategy == "A+8":
                runs = [r for r in runs if r["part"] < 8 // study.CHUNK]
            candidates = [c for r in runs for c in report.task_cands(r)]
            bounds = report.bounds(report.possible(candidates, info, key))
            if group == "T" and bounds["repaired"]:
                repaired.add(key)
            if group.startswith("C1") and strategy == "G" and bounds["harm"]:
                harmed.append((info["err_o"], bounds["default"]["err"]))
    show("original identified error on the control harmed by G (%)", ", ".join(rnd(100 * a, 1) for a, _ in harmed), "11.3")
    show("selected identified error on the control harmed by G (%)", ", ".join(rnd(100 * b, 1) for _, b in harmed), "12.5")
    show("tail cases repaired by at least one deployable strategy", len(repaired), 13)
    finish()


if __name__ == "__main__":
    main()
