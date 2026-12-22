"""Replay a grid cell at its logged inputs to count the node storage rows active in each executor call.

The replay checks the source fingerprints and computes contact totals by row type without computing identification.
The connected-region baseline episode records contain only an aggregate flag.

Usage:  python experiments/outlets_contact.py CELLDIR OUT.json [PROCS]      (CELLDIR holds episodes.jsonl)
Output: {"format": 2, "outlet_reserve": M or null, "totals": {"seed|family": contact totals as in the episode record's "contact" field
(episodes.contact_total)}, "source_fingerprint": {"seed|family": the first-pass episode fingerprint}} (the report checks the sources).
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from episodes import assert_one_reserve, check_fingerprint, contact_row, contact_total, make_episode, reserve_of  # noqa: E402
from rhplan.executor import execute  # noqa: E402
from rhplan.rollout import forecast  # noqa: E402


def work(E):
    inst, cfg, sched, rcfg, ep = make_episode(E["seed"], E["family"], E["config"], E["mode"], E["nodes"], E["regions"],
                                              E.get("nested", False), E.get("regime"))
    check_fingerprint(E, inst, sched, ep)
    rows = []
    for t in range(int(ep.actions.shape[0])):
        res = execute(inst, ep.states[t], forecast(inst, t, cfg.horizon, rcfg.events), sched.plan_at(t, cfg), cfg)
        rows.append(contact_row(inst, res))
    return f"{E['seed']}|{E['family']}", contact_total(rows), E.get("fingerprint")


if __name__ == "__main__":
    cell, out = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
    procs = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 2
    eps = [json.loads(l)["episode"] for l in open(os.path.join(cell, "episodes.jsonl"))]
    eps = [e for e in eps if e.get("mode") == "tracking" and e.get("config") == "H3b1" and not e.get("excluded")]
    assert_one_reserve(eps, cell)
    assert len({(e["seed"], e["family"]) for e in eps}) == len(eps), f"{cell}: duplicate episode records (seed, family)"
    if os.path.exists(out) and os.path.getsize(out) > 0 and "--force" not in sys.argv:
        sys.exit(f"{out} exists and is not empty: refusing to overwrite a finished replay (use --force)")
    res, src = {}, {}
    with Pool(procs) as pool:
        for k, v, fp in pool.imap_unordered(work, eps):
            res[k], src[k] = v, fp
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(dict(format=2, outlet_reserve=reserve_of(eps[0]) if eps else None, totals=res, source_fingerprint=src),
              open(out, "w"), indent=1, sort_keys=True)
    print(f"{len(res)} episodes -> {out}")
