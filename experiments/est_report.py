"""Report plan estimator performance by cell, noise level and fitting arm.

Usage: python experiments/est_report.py results/estimator/grid [--miqp <miqp.jsonl>]  -> results/estimator/grid/report.md
Summaries are per cell, noise level and arm. Windows share episodes and noise, so seeds are the clusters: ranges are
over per-seed medians or shares, never binomial intervals over windows.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import numpy as np

REC_TOL = 1e-5


def med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def fmt(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float) and (abs(x) >= 1e4 or (0 < abs(x) < 1e-2)):
        return f"{x:.1e}"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def seed_range(pairs, fn, agg=np.median):
    """Range over seeds of a per-seed summary (median of a value, or mean of a 0/1 flag = a per-seed share)."""
    by = collections.defaultdict(list)
    for r, a in pairs:
        v = fn(r, a)
        if v is not None:
            by[r["seed"]].append(float(v))
    vals = [float(agg(v)) for v in by.values() if v]
    return f"{fmt(min(vals))}-{fmt(max(vals))} ({len(vals)} seeds)" if len(vals) > 1 else f"1 seed"


def share(rows, fn):
    v = [fn(r) for r in rows]
    v = [x for x in v if x is not None]
    return (sum(v) / len(v)) if v else None


def report(d, miqp=None):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*", "fits.jsonl"))):
        rows += [json.loads(l) for l in open(f)]
    fps = {r.get("fingerprint") for r in rows}
    keys = collections.Counter((r["cell"], r["seed"], r["family"], r["t"], r.get("s")) for r in rows)
    dup = [k for k, n in keys.items() if n > 1]
    if len(fps) > 1 or dup:
        raise SystemExit(f"refusing to report: builds {fps}, duplicate keys {dup[:3]}")
    out = [f"# Estimator without oracle masks: {os.path.basename(os.path.normpath(d))}", "",
           f"Build fingerprint {fps.pop()}.", ""]
    skipped = [r for r in rows if r.get("skipped")]
    rows = [r for r in rows if not r.get("skipped")]
    out.append(f"{len(rows)} window x s rows ({len({(r['cell'], r['seed'], r['family'], r['t']) for r in rows})} "
               f"windows); {len(skipped)} skipped (incomplete at the truth).")
    out.append("")
    cells = sorted({r["cell"] for r in rows})
    arms = sorted({a for r in rows for a in r["arms"]})
    for cell in cells:
        for s in sorted({r["s"] for r in rows if r["cell"] == cell}):
            R = [r for r in rows if r["cell"] == cell and r["s"] == s]
            d_ex = [r["d_ex"] for r in R]
            out.append(f"## {cell}, s = {s} ({len(R)} windows; d_ex median {med(d_ex):.0f}, range {min(d_ex)}-{max(d_ex)})")
            out.append("")
            hdr = ["", "estimator", "matched", "oracle-mask"]
            lines = []
            if s > 0:
                lines.append(["z2 / d_ex, median (BLUE: " + fmt(med([r["blue"]["z2"] / r["d_ex"] for r in R])) + ")"])
            else:
                lines.append([f"identified plan recovered to {REC_TOL:g} x ref (share)"])
            body = {}
            for arm in arms:
                A = [(r, r["arms"][arm]) for r in R if arm in r["arms"]]
                if not A:
                    continue
                g = lambda k, a: a[k]  # noqa: E731
                row = {}
                for name in ("est", "matched", "oracle"):
                    if s > 0:
                        row[name] = med([a[name]["z2"] / r["d_ex"] for r, a in A if a.get(name)])
                    else:
                        row[name] = share([a for _, a in A],
                                          lambda a, n=name: (a[n]["err_id_inf_rel"] <= REC_TOL) if a.get(n) else None)
                body[arm] = (A, row)
            out.append("| arm | " + " | ".join(hdr[1:]) + " |")
            out.append("|---|---|---|---|")
            metric = "z2/d_ex median" if s > 0 else f"recovered to {REC_TOL:g} ref (share)"
            for arm, (A, row) in body.items():
                out.append(f"| {arm}: {metric} | {fmt(row['est'])} | {fmt(row['matched'])} | {fmt(row['oracle'])} |")
                if s > 0:
                    rng = seed_range(A, lambda r, a: a["est"]["z2"] / r["d_ex"])
                else:
                    rng = seed_range(A, lambda r, a: a["est"]["err_id_inf_rel"] <= REC_TOL, np.mean)
                out.append(f"| {arm}: estimator, seed range | {rng} | | |")
            if s > 0:
                out.append(f"| BLUE (arm-free): z2/d_ex median | {fmt(med([r['blue']['z2'] / r['d_ex'] for r in R]))} | | |")
            out.append("")
            out.append("| arm | identified error / ref, median (est / matched / oracle) | best-start label | masks equal: "
                       "steps / windows (core) | witness gap > tol | starts within tol of best, median | "
                       "fit s per start, median (max) | solver failures (all starts) |")
            out.append("|---|---|---|---|---|---|---|---|")
            for arm, (A, row) in body.items():
                labels = collections.Counter(a["label"] for _, a in A)
                steps_eq = sum(a["masks"]["steps_equal"] for _, a in A) / sum(r["Hp"] for r, _ in A)
                core_eq = sum(a["masks"]["steps_equal_core"] for _, a in A) / sum(r["Hp"] for r, _ in A)
                win_eq = share([a for _, a in A], lambda a: a["masks"]["window_equal_core"])
                gap = share([a for _, a in A], lambda a: a["gap_flag"])
                close = med([sum(x["close"] for x in a["agree"]) for _, a in A])
                secs = [st["seconds"] for _, a in A for st in a["starts"]]
                errs = "/".join(fmt(med([a[n]["err_id_rel"] for _, a in A if a.get(n)]), 3) for n in ("est", "matched", "oracle"))
                out.append(f"| {arm} | {errs} | " + ", ".join(f"{k} {v}" for k, v in labels.most_common()) +
                           f" | {fmt(steps_eq)} ({fmt(core_eq)}) / {fmt(win_eq)} | {fmt(gap)} | {fmt(close)} of "
                           f"{len(A[0][1]['starts'])} | {fmt(med(secs), 1)} ({fmt(max(secs), 1)}) | "
                           + (", ".join(f"{k} {v}" for k, v in sum((collections.Counter(st.get("fails") or {})
                                                                      for _, a in A for st in a["starts"]),
                                                                     collections.Counter()).most_common()) or "none")
                           + " |")
            out.append("")
            out.append("Per window (estimator, best start):")
            out.append("")
            out.append("| seed | family | t | d_ex | arm | L_hat | L_oracle | L_true | label | z2/d (est / matched / oracle / BLUE) "
                       "| id. err / ref (est) | starts close | max dist (close) | labels over starts |")
            out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for r in sorted(R, key=lambda r: (r["seed"], r["family"], r["t"])):
                for arm, a in r["arms"].items():
                    if s > 0:
                        z = "/".join(fmt(x["z2"] / r["d_ex"]) if x else "-" for x in (a["est"], a["matched"], a["oracle"], r["blue"]))
                    else:
                        z = "-"
                    cl = [x for x in a["agree"] if x["close"]]
                    lab = collections.Counter(st["label"] for st in a["starts"])
                    out.append(f"| {r['seed']} | {r['family']} | {r['t']} | {r['d_ex']} | {arm} | {fmt(a['L_hat'], 4)} | "
                               f"{fmt(a['L_oracle'], 4)} | {fmt(a['L_true'], 4)} | {a['label']} | {z} | "
                               f"{fmt(a['est']['err_id_rel'], 4)} | {len(cl)} | {fmt(max(x['dist'] for x in cl), 2)} | "
                               + ", ".join(f"{k} {v}" for k, v in lab.most_common()) + " |")
            out.append("")
    # timing
    secs = [st["seconds"] for r in rows for a in r["arms"].values() for st in a["starts"]]
    if secs:
        out.append("## Timing")
        out.append("")
        out.append(f"- Per start: median {np.median(secs):.1f} s, 90th percentile {np.percentile(secs, 90):.1f} s, max "
                   f"{max(secs):.1f} s over {len(secs)} starts.")
        tasks = [r["seconds"] for r in rows]
        out.append(f"- Per window x s task (setup, {len(rows[0]['arms'])} arms x starts, comparators, masks): median "
                   f"{np.median(tasks):.0f} s, max {max(tasks):.0f} s.")
        out.append(f"- Setup (truth classification + exact F): median {np.median([r['setup_s'] for r in rows]):.1f} s.")
        out.append("")
    if miqp:
        out += miqp_section(miqp)
    path = os.path.join(d, "report.md")
    open(path, "w").write("\n".join(out) + "\n")
    return path


def miqp_section(path):
    rows = [json.loads(l) for l in open(path)]
    skipped = [r for r in rows if r.get("skipped")]
    rows = [r for r in rows if not r.get("skipped")]
    out = ["## Better-point search (SOS1 KKT-MIQP)", "",
           f"{len(rows)} windows; {len(skipped)} excluded ({', '.join(sorted({r['skipped'] for r in skipped})) or 'none'}). "
           "A verdict comes only from a validated incumbent; Gurobi's bound is shown as a diagnostic and certifies "
           "nothing.", "",
           "| cell | seed | family | t | L_loc | verdict | better L | root relaxation | bound (diagnostic) | nodes | "
           "runtime s | start | incumbent valid | z2/d local -> better witness | D2 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        inc = r.get("incumbent")
        out.append(f"| {r['cell']} | {r['seed']} | {r['family']} | {r['t']} | {fmt(r['L_loc'], 4)} | "
                   f"{r['verdict']} | {fmt(r['U'], 4) if r['verdict'] == 'better_point' else '-'} | "
                   f"{(r.get('root') or '-').replace('Root relaxation: ', '')[:40]} | {fmt(r['B_diagnostic'], 4)} | "
                   f"{fmt(r['nodes'], 0)} | {fmt(r['runtime'], 0)} | {r.get('start')} | "
                   f"{'-' if not inc else inc['ok']} | "
                   f"{fmt(r['loc_grade'].get('z2', 0) / r['d_ex']) if r.get('loc_grade') else '-'} -> "
                   f"{fmt(r['cand_grade'].get('z2', 0) / r['d_ex']) if r.get('cand_grade') else '-'} | {fmt(r.get('D2'))} |")
    out.append("")
    v = collections.Counter(r["verdict"] for r in rows)
    out.append("Verdicts: " + ", ".join(f"{k}: {n}" for k, n in sorted(v.items())))
    out.append("")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--miqp", default=None)
    a = ap.parse_args()
    print(report(os.path.expanduser(a.dir), a.miqp))
