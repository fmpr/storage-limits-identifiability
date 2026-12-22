"""Summarise alias diagnostics from schema 3 JSON records for a requested list of cases.

Requested cases: a text file, one case per line, first five fields "cell seed family t s" (extra fields ignored; the
tail-windows.txt format). Each case must have exactly one <dir>/alias-<cell_>-<seed>-<family>-<t>-<s>.json of schema 3
whose case fields match the request; all files must share one estimator build and one diagnostic build (alias_diag.py
source); every refit must carry the expected mu and logs; every number used must be finite, and an SSE below
-NEG_SSE x n_obs x cap_med^2 is invalid. Failing cases are listed, not counted, and the run exits non-zero after printing.
Everything is classified from full-precision JSON values.

Descriptive classes only; no class names a mechanism (no "returns to truth", no "ridge displacement", no causes).
  objective comparison, s logs, full objective (SSE + ridge): "estimate lower" / "truth-start endpoint lower" / "tie"
    (|difference| <= TIE_TOL (1 + larger)). Float losses; neither endpoint is a certified minimum.
  every noise-free endpoint (mu = MU and mu = 0 refits alike, no gate), residual and separation jointly:
    residual: "near-zero residual" if RMS per observation <= RES_REL x cap_med, else "residual";
    separation: "separated" if identified error >= SEP_REL of ref, else "not separated";
    local compatibility (only for near-zero residual and separated): the profiled local information predicts SSE >=
      lam_min_id (SEP_REL ref)^2 at that separation; the endpoint is a "near-zero-residual alias candidate" only if its
      SSE is below LOCAL_FRAC of that floor. Otherwise "within local sensitivity" (an ordinary small displacement is not
      excluded).
  Threshold sensitivity: the number of alias candidates over RES_REL x SEP_REL in GRID_RES x GRID_SEP.
A candidate is numerical, not an established alias: exact residuals at candidates are checked by the alias-test driver.
Usage: python experiments/alias_summary.py results/alias-test <cases.txt> > summary.md
"""
from __future__ import annotations

import json
import math
import os
import sys

SCHEMA = 3
TIE_TOL = 1e-6     # = est_grade.GAP_TOL
RES_REL = 1e-4     # near-zero residual: RMS per observation <= 1e-4 x median capacity (1% of the s = 0.01 noise sd)
SEP_REL = 1e-3     # separated: identified error >= 0.1% of the median region reference
LOCAL_FRAC = 1e-2  # alias candidate: SSE below 1% of the local quadratic floor at SEP_REL
NEG_SSE = 1e-12    # SSE below -NEG_SSE n_obs cap^2 is invalid (roundoff above it is clamped to 0)
GRID_RES = (1e-5, 1e-4, 1e-3)
GRID_SEP = (1e-4, 1e-3, 1e-2)
EXPECT = {"nf_from_estimate": ("noise-free", "MU"), "nf_from_truth": ("noise-free", "MU"),
          "noisy_from_truth": ("s", "MU"), "nf_unreg_from_nf_estimate_end": ("noise-free", 0.0),
          "nf_unreg_from_nf_truth_end": ("noise-free", 0.0)}
NOISE_FREE = ("nf_from_estimate", "nf_from_truth", "nf_unreg_from_nf_estimate_end", "nf_unreg_from_nf_truth_end")


def case_name(c, sd, fam, t, s):
    return f"{c.replace('/', '_')}-{sd}-{fam}-{t}-{s:g}"


def fin(*xs):
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def validate(r, key):
    """Problems with one record (empty list = valid)."""
    out = []
    cs = r.get("case", {})
    if r.get("schema") != SCHEMA or (cs.get("cell"), cs.get("seed"), cs.get("family"), cs.get("t"), cs.get("s")) != key:
        return ["schema or case identity does not match the request"]
    n, cap, ref, mu = r.get("n_obs"), r.get("cap_med"), r.get("ref_med"), r.get("mu")
    if not (fin(n, cap, ref, mu) and n > 0 and cap > 0 and ref > 0 and mu > 0):
        return ["n_obs, cap_med, ref_med or mu missing or invalid"]
    if not (r.get("lam_min_id") is None or fin(r["lam_min_id"])):
        out.append("lam_min_id not finite")
    pt = r.get("points", {}).get(f"estimate_s{key[4]:g}")
    if pt is None or not fin(pt.get("L_s"), pt.get("err_id_rel")):
        out.append("estimate point missing or not finite")
    for k, (logs, m) in EXPECT.items():
        f = r.get("refits", {}).get(k)
        if f is None:
            out.append(f"refit {k} missing")
            continue
        want_logs = "noise-free" if logs == "noise-free" else f"s = {key[4]}"
        want_mu = mu if m == "MU" else 0.0
        if f.get("logs") != want_logs or f.get("mu") != want_mu:
            out.append(f"refit {k}: logs {f.get('logs')!r} / mu {f.get('mu')} (expected {want_logs!r} / {want_mu})")
        if not fin(f.get("sse"), f.get("L"), f.get("err_id_rel")):
            out.append(f"refit {k}: non-finite values")
        elif f["sse"] < -NEG_SSE * n * cap ** 2:
            out.append(f"refit {k}: negative SSE {f['sse']:.3g}")
    return out


def nf_class(f, r, res_rel=RES_REL, sep_rel=SEP_REL):
    n, cap, ref = r["n_obs"], r["cap_med"], r["ref_med"]
    sse = max(f["sse"], 0.0)
    near0 = math.sqrt(sse / n) <= res_rel * cap
    sep = f["err_id_rel"] >= sep_rel
    if near0 and sep:
        lam = r["lam_min_id"]
        floor = None if lam is None else lam * (sep_rel * ref) ** 2
        if floor is not None and sse < LOCAL_FRAC * floor:
            return "near-zero-residual alias candidate"
        return "near-zero residual, separated, within local sensitivity"
    return f"{'near-zero residual' if near0 else 'residual'}, {'separated' if sep else 'not separated'}"


def main(d, cases_file):
    req, problems = [], []
    for line in open(cases_file):
        f = line.split()
        if not f:
            continue
        key = (f[0], int(f[1]), f[2], int(f[3]), float(f[4]))
        if key in req:
            problems.append(f"duplicate request {key}")
        else:
            req.append(key)
    builds, rows = set(), []
    for key in req:
        path = os.path.join(d, f"alias-{case_name(*key)}.json")
        if not os.path.exists(path):
            problems.append(f"missing {path}")
            continue
        r = json.load(open(path))
        bad = validate(r, key)
        if bad:
            problems += [f"{path}: {b}" for b in bad]
            continue
        builds.add((r["build"], r["diag_build"]))
        rows.append((key, r))
    if len(builds) > 1:
        problems.append(f"files of several builds (estimator, diagnostic): {sorted(builds)}")

    print(f"Processed {len(rows)} of {len(req)} requested cases; builds (estimator, diagnostic) "
          f"{', '.join(map(str, sorted(builds))) or '-'}. Thresholds: tie {TIE_TOL:g} (1 + L); near-zero residual RMS <= "
          f"{RES_REL:g} x cap_med; separated >= {SEP_REL:g} of ref; alias candidate SSE < {LOCAL_FRAC:g} x local floor.\n")
    print("| case | d_ex/d_u | gap flag | z2/d (estimate) | full objective, s logs: estimate / truth-start endpoint | "
          "comparison | " + " | ".join(f"{k}: SSE, err/ref, label -> class" for k in NOISE_FREE) + " |")
    print("|---" * (6 + len(NOISE_FREE)) + "|")
    counts = {}
    for key, r in rows:
        est, tb = r["points"][f"estimate_s{key[4]:g}"], r["refits"]["noisy_from_truth"]
        hi = max(est["L_s"], tb["L"])
        cmp_ = ("tie" if abs(est["L_s"] - tb["L"]) <= TIE_TOL * (1.0 + hi)
                else "estimate lower" if est["L_s"] < tb["L"] else "truth-start endpoint lower")
        counts[f"objective: {cmp_}"] = counts.get(f"objective: {cmp_}", 0) + 1
        cells = []
        for k in NOISE_FREE:
            f = r["refits"][k]
            c = nf_class(f, r)
            counts[f"{k}: {c}"] = counts.get(f"{k}: {c}", 0) + 1
            cells.append(f"{f['sse']:.3g}, {f['err_id_rel']:.3g}, {f['label']} -> {c}")
        z = est.get("z2_over_d")
        print(f"| {key[0]} {key[1]} {key[2]} {key[3]} {key[4]:g} | {r['d_ex']}/{r['d_u']} | {r['gap_flag']} | "
              f"{'-' if z is None else f'{z:.3g}'} | {est['L_s']:.7g} / {tb['L']:.7g} | {cmp_} | " + " | ".join(cells) + " |")
    print("\nCounts: " + "; ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print("\nThreshold sensitivity (noise-free endpoints classed as alias candidates, all cases and refits):\n")
    print("| RES_REL \\ SEP_REL | " + " | ".join(f"{x:g}" for x in GRID_SEP) + " |")
    print("|---" * (1 + len(GRID_SEP)) + "|")
    for rr in GRID_RES:
        n_c = [sum(nf_class(r["refits"][k], r, rr, sr) == "near-zero-residual alias candidate"
                   for _, r in rows for k in NOISE_FREE) for sr in GRID_SEP]
        print(f"| {rr:g} | " + " | ".join(map(str, n_c)) + " |")
    if problems:
        print("\n**Problems (cases not counted):**\n" + "\n".join(f"- {x}" for x in problems))
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
