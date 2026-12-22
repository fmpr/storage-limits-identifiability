"""Test for plan aliases on noise-free logs and compare fitted objectives on noisy logs.

Two questions per case, answered separately:
  1. noise-free ambiguity: is there a mu = 0 endpoint with near-zero residual that is separated from the truth beyond
     local sensitivity ("near-zero-residual alias candidate", alias_summary.nf_class, confirmed by the exact SSE)?
  2. noisy objective comparison on the case's own logs: competitor against every truth-side witness, by the exact loss
     where it exists ("competitor lower" / "truth-side witness lower" / "tie" / "numerically unresolved").
The noise continuation is described (merge / stay separated / jump / fail), never interpreted. Nothing here certifies a
minimum. Headline precedence: (a) a numerical-validity failure, (b) an alias candidate, (c) a truth-side witness lower,
(d) competitor lower plus the continuation pattern.

The thresholds, nf_class and the 3 x 3 sensitivity grid come from alias_summary. Refits use est_fit.fit with mu = MU
on the noise-free logs and mu = 0 for polishing. The alias_diag.py source hash is part of diag_build. The competitor
and truth-start endpoints are loaded from results/start-div-full and results/start-div-econtrols, with provenance.
Selection uses start_div_report's status(), WORSEN_PP and MATERIAL rules.

Layout: pure logic (compare, refine_intervals, branch_jumps, continuation_pattern, headline, ...) takes plain dicts;
the backend is a Case (real_case here; the toy cases are in alias_fixtures.py). Records are JSONL per job under
<out>/case<N>/, resume-safe (an ok record is never recomputed; a failed one is retried), each carrying the estimator build,
this driver's build, mu and logs. Usage (with OPENBLAS_NUM_THREADS=1):
    python experiments/alias_test.py provenance N                       competitor / E selection for case N, no fits
    python experiments/alias_test.py run N --out results/alias-test [--procs 3]
    python experiments/alias_test.py assemble --out results/alias-test   result.md / result.json per case, cross-case sensitivity table
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from multiprocessing import Pool
from typing import Callable

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

import alias_summary as SM  # noqa: E402
from paths import results  # noqa: E402

SCHEMA = 1
GRID_LAMS = (1.0, 0.5, 0.25, 0.1, 0.05, 0.0)
ENDPOINT_LAMS = (1.0, 0.0)
MAX_REFINE = 3
JUMP_FACTOR = 10.0      # a step above 10 x the branch's median step is a jump
JUMP_FLOOR = 1e-12      # (reference units) round-off floor on the median step; the spec rule (step > 10 x median) otherwise
MERGE_TOL = SM.SEP_REL  # operational merge rule (added here, disclosed in the results): identified distance <= the "separated" threshold
FLOAT_ONLY_REL = 1e-3   # about 10x the largest recorded float-exact discrepancy (1.16e-4)
N_PATH, N_PROFILE = 21, 11
PROFILE_EQ_TOL = 1e-9   # relative to (1 + reference), on the equality rows of the profile
PROFILE_FEAS_TOL = 1e-6  # a profile solve counts only if the functional holds to this (relative to 1 + reference) after clipping

DIAG_BUILD = hashlib.sha256(b"".join(open(os.path.join(_HERE, f), "rb").read() for f in
                                     ("alias_test.py", "alias_summary.py", "alias_diag.py", "start_div_report.py"))).hexdigest()[:16]


def fin(*xs):
    return all(x is not None and isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


# ------------------------------------------------------------------ backend interface

@dataclass
class Case:
    """Everything the driver needs from a window x noise case. Backends: real_case (here), toy cases (fixtures)."""
    name: str
    key: tuple                    # (cell, seed, family, t, s)
    build: str                    # estimator build the records were made with
    mu: float
    prior: np.ndarray
    theta_true: np.ndarray
    window: Callable              # (lam, mu) -> Window; logs = noise-free logs + lam x (noisy - noise-free)
    grade: Callable               # theta -> dict(err_id_rel, err_full_rel)
    dist: Callable                # (theta_a, theta_b) -> (identified, full) distance / reference
    exact: Callable               # (window, theta) -> exact full objective or None
    n_obs: int
    cap_med: float
    ref_med: float
    lam_min_id: float | None
    functional: np.ndarray | None  # C (d_ex x p): the identified current-plan coordinates; None if d_ex = 0
    profile_solve: Callable | None  # (window, start, C, f, tol) -> (theta | None, status)
    fit: Callable = None          # (window, start) -> FitResult-like (theta, L, label, n_iter, seconds)
    given: dict = field(default_factory=dict)  # "competitor", "E": dict(theta, source)
    plan: dict = field(default_factory=dict)   # role, lams, stages
    diag: Callable = None         # optional (window, theta) -> dict: per-step residuals and masks against the truth (lam = 0 points)


# ------------------------------------------------------------------ records

def inputs_id(case):
    """Fingerprint of everything a record depends on besides its own fields: the case, both builds, the loaded sources
    (competitor and E thetas with their provenance) and the plan. Records of another input set are never reused."""
    if "_inputs" not in case.__dict__:
        blob = json.dumps(dict(key=list(case.key), name=case.name, build=case.build, diag=DIAG_BUILD, mu=case.mu,
                               theta_true=[float(x) for x in case.theta_true], prior=[float(x) for x in case.prior],
                               logs={lam: [np.asarray(a, float).round(14).tolist() for a in case.window(lam, case.mu).a_obs]
                                     for lam in (0.0, 1.0)},
                               given={k: dict(theta=[float(x) for x in v["theta"]], source=v["source"]) for k, v in case.given.items()},
                               plan={k: v for k, v in case.plan.items() if k != "selection"}), sort_keys=True, default=str)
        case.__dict__["_inputs"] = hashlib.sha256(blob.encode()).hexdigest()[:16]
    return case.__dict__["_inputs"]


def kkey(kind, branch, lam, mu):
    return f"{kind}|{branch}|{lam:.12g}|{mu:.12g}"


class Store:
    """Append-only JSONL, one file per job family; the latest record of a key wins; flock around every append."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def all(self):
        """Keyed records. An unparsable final line (an interrupted append) is ignored; any other one is fatal."""
        out = {}
        if os.path.exists(self.path):
            lines = [x for x in open(self.path).read().split("\n") if x.strip()]
            for i, line in enumerate(lines):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    if i == len(lines) - 1:
                        continue
                    raise
                out[r["key"]] = r
        return out

    def get(self, key):
        return self.all().get(key)

    def put(self, rec):
        """Append one record under an exclusive lock; an interrupted final fragment is cut off first, so the new record
        always starts on its own line."""
        with open(self.path, "ab+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.seek(0, 2)
            size = fh.tell()
            if size:
                fh.seek(size - 1)
                if fh.read(1) != b"\n":
                    fh.seek(0)
                    data = fh.read()
                    cut = data.rfind(b"\n") + 1
                    try:
                        json.loads(data[cut:])  # a complete record that only lacks its newline is kept
                        fh.seek(0, 2)
                        fh.write(b"\n")
                    except json.JSONDecodeError:
                        fh.truncate(cut)
            fh.seek(0, 2)
            fh.write((json.dumps(rec) + "\n").encode())
            fh.flush()
            os.fsync(fh.fileno())
            fcntl.flock(fh, fcntl.LOCK_UN)


def mask_hash(acts):
    return hashlib.sha1(np.packbits(np.concatenate([np.asarray(a, bool).ravel() for a in acts])).tobytes()).hexdigest()[:12]


def validate_point(case, r):
    """Problems with one point record (empty = valid): finite values, no negative SSE (float or exact) beyond round-off."""
    out = []
    lim = -SM.NEG_SSE * case.n_obs * case.cap_med ** 2
    th = r.get("theta") or []
    if len(th) != len(case.prior) or not all(fin(v) and v >= 0 for v in th):
        return ["theta has the wrong dimension, a negative or a non-finite entry"]
    if not fin(r.get("L"), r.get("sse"), r.get("err_id_rel"), r.get("err_full_rel"), r.get("ridge_unit"), r.get("mu")):
        return ["non-finite or missing value"]
    mu = r["mu"]
    g = case.grade(np.asarray(th, float))
    if abs(g["err_id_rel"] - r["err_id_rel"]) > 1e-9 * (1 + g["err_id_rel"]) or abs(g["err_full_rel"] - r["err_full_rel"]) > 1e-9 * (1 + g["err_full_rel"]):
        out.append("recorded recovery error does not match theta")
    if case.diag is not None and r.get("kind") in ("cont", "polish", "rev"):
        dg = r.get("diag")
        if not dg or not all(fin(v) for v in dg.get("residual_norm", [float("nan")])):
            out.append("required diagnostic missing or non-finite")
    if r.get("kind") == "polish" and not fin(r.get("mu_switch_id"), r.get("mu_switch_full"), r.get("mu_switch_theta"), r.get("mu_switch_dSSE")):
        out.append("mu-switch movement missing or non-finite")
    ridge = float(np.sum((np.asarray(th) - case.prior) ** 2))
    if abs(r["ridge_unit"] - ridge) > 1e-9 * (1 + ridge) or abs(r["L"] - (r["sse"] + mu * ridge)) > 1e-9 * (1 + abs(r["L"])):
        out.append("loss, SSE and ridge are inconsistent")
    if r["sse"] < lim:
        out.append(f"negative SSE {r['sse']:.3g}")
    if (r.get("Lx") is None) != (r.get("sse_x") is None):
        out.append("exact loss and exact SSE are not both present or both absent")
    elif r.get("Lx") is not None:
        if not fin(r["Lx"], r["sse_x"]):
            out.append("non-finite exact loss")
        elif abs(r["sse_x"] - (r["Lx"] - mu * ridge)) > 1e-9 * (1 + abs(r["Lx"])):
            out.append("exact loss and exact SSE are inconsistent")
        elif r["sse_x"] < lim:
            out.append(f"negative exact SSE {r['sse_x']:.3g}")
    if r.get("exact_error"):
        out.append("exact evaluation raised: " + r["exact_error"][:80])
    if r.get("diag_error"):
        out.append("diagnostic raised: " + r["diag_error"][:80])
    return out


def check_rec(case, r):
    """One stage-aware validator, used before a record is reused, warm-started from, classified or counted: schema, case,
    builds, key against fields, mu and logs expected for its stage, and the point checks. Empty list = usable."""
    out = []
    if r.get("schema") != SCHEMA:
        out.append(f"schema {r.get('schema')}")
    if r.get("case") != case.name:
        out.append(f"record of another case ({r.get('case')})")
    if r.get("build") != case.build or r.get("diag_build") != DIAG_BUILD:
        out.append(f"record of another build ({r.get('build')}, {r.get('diag_build')})")
    if r.get("inputs") != inputs_id(case):
        out.append("record made from other inputs (competitor, E endpoint or plan)")
    k, lam, mu = r.get("kind"), r.get("lam"), r.get("mu")
    if not fin(lam, mu) or r.get("key") != kkey(k, r.get("branch"), lam, mu):
        out.append("key does not match its fields")
        return out
    if not 0.0 <= lam <= 1.0:
        out.append(f"lam {lam:g} outside [0, 1]")
    if mu != (0.0 if k == "polish" else float(case.mu)):
        out.append(f"mu {mu:g} not the expected one for a {k} record")
    if k == "polish" and lam != 0.0:
        out.append("polish record not on the noise-free logs")
    if k in ("wit", "prof") and lam != 1.0:
        out.append(f"{k} record not on the lam = 1 logs")
    if r.get("logs") != f"lam={lam:g}":
        out.append(f"logs {r.get('logs')!r} do not match lam {lam:g}")
    if not r.get("ok"):
        out += r.get("problems") or ["failed"]
    elif k != "prof":
        out += validate_point(case, r)
    return out


def usable(case, r):
    return r is not None and not check_rec(case, r)


def point(case, kind, branch, lam, mu, theta, f=None, start=None, **extra):
    """Evaluate theta on the lam-logs (mu): float and exact loss, SSE, grade, mask hash. f: the FitResult that made it."""
    th = np.maximum(np.asarray(theta, float), 0.0)
    win = case.window(lam, mu)
    ev = win.evaluate(th)
    ridge = float(np.sum((th - case.prior) ** 2))
    Lx, exact_err = None, None
    try:
        Lx = case.exact(win, th)
    except Exception as e:  # noqa: BLE001  (a raised exception is a validity problem; only an honest None is "unavailable")
        exact_err = repr(e)[:200]
    g = case.grade(th)
    rec = dict(key=kkey(kind, branch, lam, mu), kind=kind, branch=branch, lam=float(lam), mu=float(mu),
               logs=f"lam={lam:g}", case=case.name, schema=SCHEMA, build=case.build, diag_build=DIAG_BUILD,
               inputs=inputs_id(case), theta=[float(v) for v in th], L=float(ev.L), Lx=None if Lx is None else float(Lx), exact_error=exact_err,
               ridge_unit=ridge, sse=float(ev.L - mu * ridge), sse_x=None if Lx is None else float(Lx - mu * ridge),
               err_id_rel=g["err_id_rel"], err_full_rel=g["err_full_rel"], mask=mask_hash(ev.acts), **extra)
    if case.diag is not None and kind in ("cont", "polish", "rev"):
        try:  # truth-relative masks and per-step noise-free residuals, on the noise-free logs, at every continuation point
            rec["diag"] = case.diag(case.window(0.0, mu), th)
        except Exception as e:  # noqa: BLE001
            rec["diag_error"] = repr(e)[:200]
    if f is not None:
        s0 = np.maximum(np.asarray(start, float), 0.0)
        did, dfull = case.dist(th, s0)  # identified and current-plan (E0 theta) distance
        rec.update(label=f.label, n_iter=f.n_iter, seconds=round(float(f.seconds), 3), dist_start_id=did,
                   dist_start_full=dfull, dist_start_theta=float(np.linalg.norm(th - s0) / case.ref_med))  # whole schedule
    rec["problems"] = validate_point(case, rec)
    rec["ok"] = not rec["problems"]
    return rec


def fail_rec(case, kind, branch, lam, mu, why):
    return dict(key=kkey(kind, branch, lam, mu), kind=kind, branch=branch, lam=float(lam), mu=float(mu),
                logs=f"lam={lam:g}", case=case.name, schema=SCHEMA, build=case.build, diag_build=DIAG_BUILD,
                inputs=inputs_id(case), ok=False, problems=[why.strip().splitlines()[-1][:200]], failed=why)


def fit_point(case, kind, branch, lam, mu, start, **extra):
    t0 = time.perf_counter()
    try:
        win = case.window(lam, mu)
        f = case.fit(win, start)
        rec = point(case, kind, branch, lam, mu, f.theta, f=f, start=start, **extra)
        rec["wall_s"] = round(time.perf_counter() - t0, 3)
        return rec
    except Exception:  # noqa: BLE001
        return fail_rec(case, kind, branch, lam, mu, traceback.format_exc(limit=6))


def warm_source(case, recs, kind, branch, lam, mu):
    """The nearest usable record of the branch with a larger lam (the previous endpoint)."""
    c = [r for r in recs.values() if r["kind"] == kind and r["branch"] == branch and r["mu"] == mu and usable(case, r)
         and r["lam"] > lam]
    return min(c, key=lambda r: r["lam"]) if c else None


# ------------------------------------------------------------------ pure logic

def compare(a, b):
    """a, b: dicts with L (float) and Lx (exact or None). 'a lower' / 'b lower' / 'tie' / 'unresolved'.
    Both exact: tie within TIE_TOL (1 + larger). Otherwise the float losses decide only beyond FLOAT_ONLY_REL relative."""
    if a.get("Lx") is not None and b.get("Lx") is not None:
        d, hi = a["Lx"] - b["Lx"], max(a["Lx"], b["Lx"])
        if abs(d) <= SM.TIE_TOL * (1.0 + hi):
            return "tie"
        return "a lower" if d < 0 else "b lower"
    d, hi = a["L"] - b["L"], max(abs(a["L"]), abs(b["L"]))
    if abs(d) > FLOAT_ONLY_REL * hi:
        return "a lower" if d < 0 else "b lower"
    return "unresolved"


def sign_at(comp, truth):
    """-1 competitor lower, +1 truth-side lower, 0 tie, None unresolved or a missing point."""
    if comp is None or truth is None or not (comp["ok"] and truth["ok"]):
        return None
    return {"a lower": -1, "b lower": 1, "tie": 0, "unresolved": None}[compare(comp, truth)]


def jumps_from_steps(steps):
    """steps: [(lam_hi, lam_lo, identified_distance)] of one branch. Returns the list of jump intervals."""
    if not steps:
        return []
    med = max(float(np.median([d for _, _, d in steps])), JUMP_FLOOR)
    return [(hi, lo, d) for hi, lo, d in steps if d > JUMP_FACTOR * med]


def intervals(case, recs, branch):
    """Ok-or-failed records of a branch sorted by descending lam."""
    return sorted([r for r in recs.values() if r["kind"] == "cont" and r["branch"] == branch and r["mu"] == case.mu],
                  key=lambda r: -r["lam"])


def branch_steps(case, rows):
    """Distances between consecutive ok endpoints of one branch (rows sorted by descending lam)."""
    ok = [r for r in rows if r["ok"]]
    return [(a["lam"], b["lam"], case.dist(np.array(a["theta"]), np.array(b["theta"]))[0]) for a, b in zip(ok, ok[1:])]


def refine_intervals(case, comp_rows, truth_rows, grid):
    """Consecutive-lam intervals (hi, lo, reasons) to bisect: the objective order of the branches changes, a branch moves
    more than JUMP_FACTOR x its median step, a mask changes, or a fit fails at either end. An interval is refinable only
    while it is wider than its initial grid interval / 2^MAX_REFINE, so the depth limit holds across resumes."""
    by = {r["lam"]: r for r in comp_rows}
    byt = {r["lam"]: r for r in truth_rows}
    lams = sorted(set(by) & set(byt), reverse=True)
    jumps = {}
    for name, rows in (("competitor", comp_rows), ("truth", truth_rows)):
        for hi, lo, d in jumps_from_steps(branch_steps(case, rows)):
            jumps.setdefault((hi, lo), []).append(f"{name} branch jump")
    out = []
    for hi, lo in zip(lams, lams[1:]):
        why = []
        s_hi, s_lo = sign_at(by[hi], byt[hi]), sign_at(by[lo], byt[lo])
        if s_hi is not None and s_lo is not None and s_hi != s_lo:
            why.append("objective order changes")
        for name, d in (("competitor", by), ("truth", byt)):
            if not (d[hi]["ok"] and d[lo]["ok"]):
                why.append(f"{name} fit failed")
            elif d[hi]["mask"] != d[lo]["mask"]:
                why.append(f"{name} mask changes")
        for (jh, jl), ws in jumps.items():  # a jump between consecutive ok points spans every grid interval inside it
            if jh >= hi and jl <= lo:
                why += ws
        gp = next((gh - gl for gh, gl in zip(grid, grid[1:]) if gh >= hi - 1e-12 and gl <= lo + 1e-12), hi - lo)
        if why and (hi - lo) > gp / 2 ** MAX_REFINE * (1 + 1e-9) and (hi - lo) > 1e-9:
            out.append((hi, lo, sorted(set(why))))
    return out


def continuation_pattern(case, comp_rows, truth_rows):
    """Descriptive pattern of the two branches as lam -> 0. Precedence: fail, merge, jump, separated."""
    allrows = comp_rows + truth_rows
    if any(not usable(case, r) for r in allrows) or not any(r["lam"] == 0.0 for r in comp_rows) \
            or not any(r["lam"] == 0.0 for r in truth_rows):
        return dict(pattern="fail", detail=[(check_rec(case, r) or ["?"])[0][:80] for r in allrows if not usable(case, r)][:3] or
                    ["lam = 0 endpoint missing"])
    by = {r["lam"]: r for r in comp_rows}
    byt = {r["lam"]: r for r in truth_rows}
    lams = sorted(set(by) & set(byt), reverse=True)
    dist = {lam: case.dist(np.array(by[lam]["theta"]), np.array(byt[lam]["theta"])) for lam in lams}
    merge_lam = None
    for lam in lams:  # the largest lam from which every smaller lam is within MERGE_TOL
        if all(dist[x][0] <= MERGE_TOL for x in lams if x <= lam):
            merge_lam = lam
            break
    jumps = []
    for name, rows in (("competitor", comp_rows), ("truth", truth_rows)):
        jumps += [(name, hi, lo, d) for hi, lo, d in jumps_from_steps(branch_steps(case, rows))]
    signs = [(lam, sign_at(by[lam], byt[lam])) for lam in lams]
    cross = [(a, b) for (a, sa), (b, sb) in zip(signs, signs[1:]) if sa is not None and sb is not None and sa != sb]
    out = dict(merge_lambda=merge_lam, jumps=jumps, crossings=[dict(hi=a, lo=b, width=a - b)
                                                                for a, b in cross],
               dist_identified={f"{k:g}": v[0] for k, v in dist.items()}, dist_full={f"{k:g}": v[1] for k, v in dist.items()})
    # Precedence: fail, merge, jump, separated. A competitor branch that ends on the truth branch can do so in one large
    # step, so a jump inside a merge is reported with the merge; jumps are always listed.
    out["pattern"] = "merge" if merge_lam is not None else ("jump" if jumps else "separated")
    return out


def describe_pattern(p):
    if p["pattern"] == "fail":
        return "a fit failed in the continuation"
    if p["pattern"] == "jump":
        j = p["jumps"][0]
        return f"a {j[0]} branch jumps between lambda {j[1]:g} and {j[2]:g}"
    if p["pattern"] == "merge":
        j = f" (a {p['jumps'][0][0]} branch jump between lambda {p['jumps'][0][1]:g} and {p['jumps'][0][2]:g})" if p["jumps"] else ""
        return f"merges with the truth branch by lambda {p['merge_lambda']:g}{j}"
    return "stays separated from the truth branch as lambda goes to 0"


def alias_floor(case):
    return None if case.lam_min_id is None else case.lam_min_id * (SM.SEP_REL * case.ref_med) ** 2


def classify_polished(case, rec):
    """alias_summary.nf_class on a mu = 0 noise-free endpoint, then the exact-SSE confirmation. Returns
    (class, verified candidate?, problem or None)."""
    r = dict(n_obs=case.n_obs, cap_med=case.cap_med, ref_med=case.ref_med, lam_min_id=case.lam_min_id)
    c = SM.nf_class(rec, r)
    if c != "near-zero-residual alias candidate":
        return c, False, None
    fl = alias_floor(case)
    if rec.get("sse_x") is None:
        return c, False, "alias candidate without an exact SSE"
    if max(rec["sse_x"], 0.0) < SM.LOCAL_FRAC * fl:
        return c, True, None
    return c + " (exact SSE above the bound)", False, None


def witness_comparison(comp, wits):
    """Question 2. comp: record at lam = 1; wits: {name: dict(L, Lx)}. Returns dict(result, rows)."""
    rows = {n: compare(comp, w) for n, w in wits.items()}
    if any(v == "b lower" for v in rows.values()):
        res = "truth-side witness lower"
    elif rows and all(v == "a lower" for v in rows.values()):
        res = "competitor lower"
    elif any(v == "unresolved" for v in rows.values()):
        res = "numerically unresolved"
    elif rows:
        res = "tie"
    else:
        res = "no witness"
    return dict(result=res, rows=rows)


def headline(has_competitor, problems, verified_candidates, q2, pattern):
    """(a) validity failure, (b) alias candidate, (c) truth-side witness lower, (d) competitor lower + pattern."""
    if problems:
        return "numerically unresolved"
    if verified_candidates:
        return "near-zero-residual alias candidate"
    if not has_competitor:
        return "no near-zero-residual alias candidate found"
    if q2["result"] == "truth-side witness lower":
        return "competitor suboptimal"
    if q2["result"] == "competitor lower":
        return "competitor lower" + (f"; {describe_pattern(pattern)}" if pattern else "")
    return q2["result"]


def profile_verdict(inner, e0, e1):
    """inner: best achieved value (dict L, Lx) per interior profile point; e0, e1: the two endpoints' values. The achieved
    values are upper bounds on the profile, so this is a description of them, not a basin claim. Comparisons go through
    compare() (exact where it exists)."""
    if e0 is None or e1 is None or not inner or any(v is None for v in inner):
        return "numerically unresolved (a profile point is missing)"
    barrier = unresolved = False
    for v in inner:
        c0, c1 = compare(e0, v), compare(e1, v)  # "a lower": the endpoint is below the interior point
        if c0 == "a lower" and c1 == "a lower":
            barrier = True
        elif "unresolved" in (c0, c1) and "b lower" not in (c0, c1):
            unresolved = True
    if barrier:
        return "barrier above both endpoints"
    return "numerically unresolved (a profile comparison)" if unresolved else "no barrier found"


# ------------------------------------------------------------------ stages (workers)

def _fit_into(case, st, kind, branch, lam, mu, **kw):
    recs = st.all()
    if usable(case, recs.get(kkey(kind, branch, lam, mu))):
        return
    src = warm_source(case, recs, kind, branch, lam, mu)
    st.put(fail_rec(case, kind, branch, lam, mu, "no usable warm start") if src is None else
           fit_point(case, kind, branch, lam, mu, np.array(src["theta"]), start_lam=src["lam"], **kw))


def run_chain(case, out, branch, lams):
    """Grid chain of one branch (descending lam): lam = 1 is the loaded endpoint, each later point is fitted from the
    previous endpoint, mu = MU fixed. Resume-safe. A refinement point is an extra sample of the path: grid points after
    it keep the warm start they had (each record names its start_lam)."""
    st = Store(os.path.join(out, f"cont-{branch}.jsonl"))
    for lam in lams:
        if lam == 1.0:
            if not usable(case, st.all().get(kkey("cont", branch, lam, case.mu))):
                g = case.given["competitor" if branch == "comp" else "E"]
                st.put(point(case, "cont", branch, lam, case.mu, g["theta"], source=g["source"],
                             label=f"given ({g['source'].get('label') if isinstance(g['source'], dict) else g['source']})"))
            continue
        _fit_into(case, st, "cont", branch, lam, case.mu)


def run_mid(case, out, branch, lam):
    _fit_into(case, Store(os.path.join(out, f"cont-{branch}.jsonl")), "cont", branch, lam, case.mu)


def run_reverse(case, out, lams_up, include_sweep):
    """nf truth-start refit (lam = 0, mu = MU) and, if include_sweep, the ascending sweep to lam = 1 on the final grid."""
    st = Store(os.path.join(out, "reverse.jsonl"))
    prev = case.theta_true
    for lam in (0.0,) + tuple(lams_up if include_sweep else ()):
        r = st.all().get(kkey("rev", "truth", lam, case.mu))
        if not usable(case, r):
            r = fit_point(case, "rev", "truth", lam, case.mu, prev)
            st.put(r)
            if not usable(case, r):
                return
        prev = np.array(r["theta"])


def run_polish(case, out, name, src_key_file, src_key):
    """mu = 0 polish of an lam = 0 endpoint (noise-free logs). Reported separately from the noise path."""
    st = Store(os.path.join(out, f"polish-{name}.jsonl"))
    if usable(case, st.all().get(kkey("polish", name, 0.0, 0.0))):
        return
    src = Store(os.path.join(out, src_key_file)).all().get(src_key)
    if not usable(case, src):
        st.put(fail_rec(case, "polish", name, 0.0, 0.0, f"source {src_key} missing or unusable"))
        return
    r = fit_point(case, "polish", name, 0.0, 0.0, np.array(src["theta"]), source_key=src_key, source_theta=src["theta"])
    if "theta" in r:  # the movement fields are part of what a polish record must carry: add them, then validate
        du = case.dist(np.array(r["theta"]), np.array(src["theta"]))
        r.update(mu_switch_id=du[0], mu_switch_full=du[1],
                 mu_switch_theta=float(np.linalg.norm(np.array(r["theta"]) - np.array(src["theta"])) / case.ref_med),
                 mu_switch_dSSE=r["sse"] - src["sse"])
        r["problems"] = validate_point(case, r)
        r["ok"] = not r["problems"]
    st.put(r)


def run_witnesses(case, out, names):
    """Evaluate truth-side witnesses on the lam = 1 logs (float and exact loss). names: [(name, theta)]"""
    st = Store(os.path.join(out, "witness.jsonl"))
    for name, th in names:
        if not usable(case, st.all().get(kkey("wit", name, 1.0, case.mu))):
            st.put(point(case, "wit", name, 1.0, case.mu, th))


def run_profile_point(case, out, i, thE, thC):
    """One profile point: fix the identified current-plan functional on the segment E -> competitor and refit the rest
    from three starts. A start counts only if the functional holds after clipping and the loss is finite."""
    st = Store(os.path.join(out, "profile.jsonl"))
    k = kkey("prof", f"a{i:02d}", 1.0, case.mu)
    if st.all().get(k) is not None and not check_rec_prof(case, st.all()[k]):
        return
    C = case.functional
    al = i / (N_PROFILE - 1)
    fE, fC = C @ np.asarray(thE, float), C @ np.asarray(thC, float)
    f = (1 - al) * fE + al * fC
    tol = PROFILE_EQ_TOL * (1.0 + case.ref_med)
    feas = max(PROFILE_FEAS_TOL * (1.0 + case.ref_med), 10 * tol)
    win = case.window(1.0, case.mu)
    starts = {"E": np.asarray(thE, float), "competitor": np.asarray(thC, float),
              "interp": (1 - al) * np.asarray(thE, float) + al * np.asarray(thC, float)}
    res, best = {}, None
    for nm, s0 in starts.items():
        try:
            th, status = case.profile_solve(win, s0, C, f, tol)
        except Exception as e:  # noqa: BLE001
            th, status = None, f"exception {e!r}"[:120]
        if th is None:
            res[nm] = dict(status=status, feasible=False)
            continue
        th = np.maximum(th, 0.0)
        L = float(win.evaluate(th).L)
        resid = float(np.max(np.abs(C @ th - f)))
        okp = bool(fin(L) and resid <= feas and all(fin(v) for v in th))
        res[nm] = dict(status=status, L=L, functional_resid=resid, feasible=okp, theta=[float(v) for v in th])
        if okp and (best is None or L < best[0]):
            best = (L, nm, th)
    rec = dict(key=k, kind="prof", branch=f"a{i:02d}", lam=1.0, mu=float(case.mu), logs="lam=1", case=case.name, schema=SCHEMA,
               build=case.build, diag_build=DIAG_BUILD, inputs=inputs_id(case), alpha=al, target_functional=[float(v) for v in f], tol=tol,
               feasibility_tol=feas, starts=res)
    if best is None:
        rec.update(ok=False, problems=["no profile start solved to a feasible point"], best=None)
    else:
        Lx, err = None, None
        try:
            Lx = case.exact(win, best[2])
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:120]
        rec.update(ok=err is None, problems=[] if err is None else [f"exact evaluation raised: {err}"],
                   best=dict(L=best[0], Lx=None if Lx is None else float(Lx)), best_start=best[1])
    st.put(rec)


def check_rec_prof(case, r):
    """A profile record: the generic checks (logs included), the target functional recomputed from the case, the selected
    start feasible after clipping with its own recomputed residual, and finite best losses that match that start."""
    out = check_rec(case, r)
    if not r.get("ok") or out:
        return out
    i = int(r["branch"][1:])
    al = i / (N_PROFILE - 1)
    C = case.functional
    f = (1 - al) * (C @ np.asarray(case.given["E"]["theta"], float)) + al * (C @ np.asarray(case.given["competitor"]["theta"], float))
    feas = max(PROFILE_FEAS_TOL * (1.0 + case.ref_med), 10 * PROFILE_EQ_TOL * (1.0 + case.ref_med))
    st = (r.get("starts") or {}).get(r.get("best_start"))
    b = r.get("best")
    tgt = np.asarray(r.get("target_functional", [np.nan]), float)
    if not (abs(r.get("alpha", np.nan) - al) <= 1e-12 and tgt.shape == f.shape and np.max(np.abs(tgt - f)) <= 1e-9 * (1 + np.max(np.abs(f)))):
        out.append("profile target functional or alpha differs from the case's (or is not finite)")
    if not (st and st.get("feasible") and len(st.get("theta", [])) == len(case.prior) and all(fin(v) and v >= 0 for v in st["theta"])):
        out.append("best profile start missing or infeasible")
    elif np.max(np.abs(C @ np.asarray(st["theta"]) - f)) > feas:
        out.append("best profile start violates the functional constraint")
    elif not (b and fin(b.get("L")) and abs(b["L"] - st["L"]) <= 1e-9 * (1 + abs(b["L"])) and (b.get("Lx") is None or fin(b["Lx"]))):
        out.append("profile best value missing, non-finite or not the selected start's")
    else:
        th = np.asarray(st["theta"], float)
        L_re = float(case.window(1.0, case.mu).evaluate(th).L)
        ridge = case.mu * float(np.sum((th - case.prior) ** 2))
        if abs(L_re - st["L"]) > 1e-9 * (1 + abs(L_re)):
            out.append("profile start loss does not match its theta")
        if b.get("Lx") is not None and b["Lx"] < ridge - 1e-9 * (1 + abs(b["Lx"])):
            out.append("profile exact loss below its ridge term")
    return out


# ------------------------------------------------------------------ straight path

def straight_path(case, thE, thC):
    """Truth -> competitor, 21 points: SSE on the noise-free and the noisy logs, identified error (no fits)."""
    w0, w1 = case.window(0.0, case.mu), case.window(1.0, case.mu)
    rows = []
    for al in np.linspace(0, 1, N_PATH):
        th = np.maximum((1 - al) * case.theta_true + al * np.asarray(thC, float), 0.0)
        ridge = case.mu * float(np.sum((th - case.prior) ** 2))
        rows.append(dict(alpha=float(al), sse0=float(w0.evaluate(th).L - ridge), sse1=float(w1.evaluate(th).L - ridge),
                         err_id_rel=case.grade(th)["err_id_rel"]))
    return rows


# ------------------------------------------------------------------ orchestration

_CACHE = {}


def build_case(ref):
    if ref not in _CACHE:
        if ref[0] == "real":
            _CACHE[ref] = real_case(ref[1])
        else:
            import alias_fixtures as FX
            _CACHE[ref] = FX.toy_case(ref[1])
    return _CACHE[ref]


def _task(a):
    ref, out, op, args = a
    case = build_case(ref)
    {"chain": run_chain, "mid": run_mid, "reverse": run_reverse, "polish": run_polish, "wit": run_witnesses,
     "prof": run_profile_point}[op](case, out, *args)
    return op


def cont_rows(out, b):
    p = os.path.join(out, f"cont-{b}.jsonl")
    return sorted([r for r in (Store(p).all().values() if os.path.exists(p) else []) if r["kind"] == "cont"], key=lambda r: -r["lam"])


def run_case(ref, out, procs=3):
    case = build_case(ref)
    out = os.path.join(out, case.name)
    os.makedirs(out, exist_ok=True)
    lock = open(os.path.join(out, "run.lock"), "w")  # one coordinator per case
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"{out}: another run holds this case")
    plan = case.plan
    lams = plan["lams"]
    has_comp = "competitor" in case.given
    cj = os.path.join(out, "case.json")
    if os.path.exists(cj) and json.load(open(cj)).get("inputs") != inputs_id(case):
        sys.exit(f"{cj}: this directory holds a run from other inputs (competitor, E endpoint, plan or build): new --out")
    with open(cj, "w") as fh:
        json.dump(dict(inputs=inputs_id(case), name=case.name, key=list(case.key), build=case.build, diag_build=DIAG_BUILD, plan=plan,
                       given={k: dict(theta=[float(x) for x in v["theta"]], source=v["source"]) for k, v in case.given.items()},
                       theta_true=[float(x) for x in case.theta_true]), fh, indent=1, default=str)
    pool = Pool(procs) if procs > 1 else None
    mp = (lambda tasks: pool.map(_task, tasks)) if pool else (lambda tasks: [_task(t) for t in tasks])
    try:
        if has_comp and plan["cont"]:
            mp([(ref, out, "chain", (b, lams)) for b in ("comp", "truth")])
            for _round in range(MAX_REFINE + 2 if plan["refine"] else 0):  # depth is bounded by refine_intervals (width limit); this is a hard guard
                todo = refine_intervals(case, cont_rows(out, "comp"), cont_rows(out, "truth"), list(lams))
                if not todo:
                    break
                mids = sorted({(hi + lo) / 2 for hi, lo, _ in todo})
                with open(os.path.join(out, "refine.requests"), "a") as rf:  # the requested points, persisted before dispatch
                    rf.write(json.dumps(dict(round=_round, mids=mids)) + "\n")
                mp([(ref, out, "mid", (b, m)) for m in mids for b in ("comp", "truth")])
        stage = []
        if has_comp and plan["cont"]:
            stage += [(ref, out, "polish", (b, f"cont-{b}.jsonl", kkey("cont", b, 0.0, case.mu))) for b in ("comp", "truth")]
        if plan["reverse"] or plan["probe"]:
            final = sorted({r["lam"] for b in ("comp", "truth") for r in cont_rows(out, b)} | set(lams)) if plan["reverse"] else []
            stage.append((ref, out, "reverse", (tuple(l for l in final if l > 0), plan["reverse"])))
        mp(stage)  # the reverse sweep runs on the final (refined) grid
        if plan["reverse"] or plan["probe"]:
            mp([(ref, out, "polish", ("nf_truth", "reverse.jsonl", kkey("rev", "truth", 0.0, case.mu)))])
        if has_comp:
            mp([(ref, out, "wit", (witness_names(case, out),))])
            if plan["profile"] and case.functional is not None and case.profile_solve is not None:
                mp([(ref, out, "prof", (i, case.given["E"]["theta"], case.given["competitor"]["theta"]))
                    for i in range(N_PROFILE)])
    finally:
        if pool:
            pool.close()
    return assemble_case(case, out)


def witness_names(case, out):
    """Truth, E's endpoint, every usable truth-branch endpoint (but lam = 1, which is E) and every reverse endpoint."""
    names = [("truth", case.theta_true), ("E_endpoint", case.given["E"]["theta"])]
    names += [(f"truth@{r['lam']:.12g}", r["theta"]) for r in cont_rows(out, "truth") if r["lam"] != 1.0 and usable(case, r)]
    p = os.path.join(out, "reverse.jsonl")
    if os.path.exists(p):
        names += [(f"rev@{r['lam']:.12g}", r["theta"]) for r in Store(p).all().values() if usable(case, r)]
    return names


# ------------------------------------------------------------------ assembly

def required_keys(case, out, allrecs):
    """The manifest: every record the plan and the refinement require. Anything missing is a validity problem."""
    plan = case.plan
    has_comp = "competitor" in case.given
    mu = case.mu
    req = []
    if has_comp and plan["cont"]:
        union = {r["lam"] for b in ("comp", "truth") for r in cont_rows(out, b)} | set(plan["lams"])
        rp = os.path.join(out, "refine.requests")
        if os.path.exists(rp):  # every refinement point ever requested is required, whatever files survive
            union |= {m for x in open(rp) if x.strip() for m in json.loads(x)["mids"]}
        for b in ("comp", "truth"):  # both branches at every lambda either has (refinement is symmetric)
            req += [kkey("cont", b, lam, mu) for lam in sorted(union, reverse=True)]
            req.append(kkey("polish", b, 0.0, 0.0))
    if plan["reverse"] or plan["probe"]:
        req += [kkey("rev", "truth", 0.0, mu), kkey("polish", "nf_truth", 0.0, 0.0)]
    if plan["reverse"]:
        grid = {r["lam"] for b in ("comp", "truth") for r in cont_rows(out, b)} | set(plan["lams"])
        req += [kkey("rev", "truth", lam, mu) for lam in grid if lam > 0]
    if has_comp:
        req += [kkey("wit", n, 1.0, mu) for n, _ in witness_names(case, out)]
        if plan["profile"] and case.functional is not None:
            req += [kkey("prof", f"a{i:02d}", 1.0, mu) for i in range(N_PROFILE)]
    return list(dict.fromkeys(req))


def expected_file(r):
    k, b = r.get("kind"), r.get("branch")
    return {"cont": f"cont-{b}.jsonl", "polish": f"polish-{b}.jsonl", "rev": "reverse.jsonl", "wit": "witness.jsonl",
            "prof": "profile.jsonl"}.get(k)


def assemble_case(case, out):
    plan, problems = case.plan, []
    has_comp = "competitor" in case.given
    res = dict(case=case.name, key=list(case.key), build=case.build, diag_build=DIAG_BUILD, role=plan.get("role"),
               has_competitor=has_comp, provenance={k: v["source"] for k, v in case.given.items()},
               thresholds=dict(jump_factor=JUMP_FACTOR, jump_floor=JUMP_FLOOR, merge_tol=MERGE_TOL, tie_tol=SM.TIE_TOL,
                               float_only_rel=FLOAT_ONLY_REL, res_rel=SM.RES_REL, sep_rel=SM.SEP_REL, local_frac=SM.LOCAL_FRAC,
                               max_refine=MAX_REFINE),
               constants=dict(n_obs=case.n_obs, cap_med=case.cap_med, ref_med=case.ref_med, lam_min_id=case.lam_min_id))
    files = sorted(f for f in os.listdir(out) if f.endswith(".jsonl"))
    allrecs = {}
    for f in files:
        for k, r in Store(os.path.join(out, f)).all().items():
            if f != expected_file(r):
                problems.append(f"{f} {k}: record in an unexpected file (expected {expected_file(r)})")
                continue
            bad = check_rec_prof(case, r) if r.get("kind") == "prof" else check_rec(case, r)
            if bad:
                problems.append(f"{f} {k}: {bad[0][:100]}")
            else:
                allrecs[k] = r
    for n, th in witness_names(case, out):  # a witness must still describe the point it was made from
        w = allrecs.get(kkey("wit", n, 1.0, case.mu))
        if w is not None and np.max(np.abs(np.asarray(w["theta"]) - np.asarray(th, float)), initial=0.0) > 0:
            problems.append(f"witness {n} is stale: its source point changed")
    for pn in ("comp", "truth", "nf_truth"):  # a polish must still describe the endpoint it was made from
        src = allrecs.get(kkey("rev", "truth", 0.0, case.mu) if pn == "nf_truth" else kkey("cont", pn, 0.0, case.mu))
        pr_ = allrecs.get(kkey("polish", pn, 0.0, 0.0))
        if src is not None and pr_ is not None and pr_.get("source_key") == src["key"] and \
                np.max(np.abs(np.asarray(pr_["source_theta"]) - np.asarray(src["theta"])), initial=0.0) > 0:
            problems.append(f"polish {pn} is stale: its source endpoint changed")
    for k in required_keys(case, out, allrecs):
        if k not in allrecs and not any(k in p for p in problems):
            problems.append(f"missing required record {k}")
    comp = {b: cont_rows(out, b) for b in ("comp", "truth")}
    pat = None
    if has_comp and plan["cont"]:
        if plan["refine"] and refine_intervals(case, comp["comp"], comp["truth"], list(plan["lams"])):
            problems.append("refinement incomplete: a flagged interval is still refinable")
        pat = continuation_pattern(case, comp["comp"], comp["truth"])
        byt = {r["lam"]: r for r in comp["truth"]}
        rows = []
        for a in comp["comp"]:
            b = byt.get(a["lam"])
            if b is None:
                problems.append(f"truth branch has no point at lam {a['lam']:g}")
                continue
            good = usable(case, a) and usable(case, b)
            rows.append(dict(lam=a["lam"], order=compare(a, b) if good else "failed",
                             comp={k: a.get(k) for k in ("L", "Lx", "sse", "label", "err_id_rel", "err_full_rel", "mask", "start_lam")},
                             truth={k: b.get(k) for k in ("L", "Lx", "sse", "label", "err_id_rel", "err_full_rel", "mask", "start_lam")}))
        res["continuation"] = dict(pattern=pat, rows=rows)
    # question 1: every noise-free mu = 0 endpoint
    cands, q1 = [], {}
    for k, r in allrecs.items():
        if r["kind"] != "polish":
            continue
        c, ok, prob = classify_polished(case, r)
        q1[r["branch"]] = dict(sse=r["sse"], sse_x=r.get("sse_x"), err_id=r["err_id_rel"], err_full=r["err_full_rel"],
                               label=r["label"], cls=c, verified=ok, mu_switch_id=r.get("mu_switch_id"),
                               mu_switch_full=r.get("mu_switch_full"), mu_switch_theta=r.get("mu_switch_theta"),
                               mu_switch_dSSE=r.get("mu_switch_dSSE"), diag=r.get("diag"))
        if prob:
            problems.append(f"{r['branch']}: {prob}")
        if ok:
            cands.append(r["branch"])
    res["q1"] = q1
    # question 2
    q2 = dict(result="not applicable", rows={})
    if has_comp:
        c1 = byk(comp["comp"], 1.0)
        if c1 is None or not usable(case, c1):
            problems.append("competitor record at lam = 1 missing")
            c1 = point(case, "cont", "comp", 1.0, case.mu, case.given["competitor"]["theta"])
        wits = {r["branch"]: r for r in allrecs.values() if r["kind"] == "wit"}
        q2 = witness_comparison(c1, wits)
        q2["competitor"] = dict(L=c1["L"], Lx=c1.get("Lx"))
        q2["witnesses"] = {n: dict(L=w["L"], Lx=w.get("Lx")) for n, w in wits.items()}
        res["path"] = straight_path(case, case.given["E"]["theta"], case.given["competitor"]["theta"])
    res["q2"] = q2
    pr = sorted([r for r in allrecs.values() if r["kind"] == "prof"], key=lambda r: r["alpha"])
    if plan["profile"] and has_comp and case.functional is not None:
        if len(pr) == N_PROFILE:
            res["profile"] = dict(values=[r["best"] for r in pr], verdict=profile_verdict([r["best"] for r in pr[1:-1]], pr[0]["best"], pr[-1]["best"]),
                                  note="achieved values are upper bounds on the profile; no basin claim")
        else:
            res["profile"] = dict(values=[r["best"] for r in pr], verdict="numerically unresolved (a profile point is missing)",
                                  note="achieved values are upper bounds on the profile; no basin claim")
    res["problems"] = problems
    res["verified_candidates"] = cands
    res["headline"] = headline(has_comp, problems, cands, q2, pat)
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1, default=str)
    open(os.path.join(out, "result.md"), "w").write(render_case(res))
    return res


def byk(rows, lam):
    return next((r for r in rows if r["lam"] == lam), None)


def render_case(res):
    L = [f"## Case {res['case']}: {res['key']}  ({res['role']})", "", f"**Headline: {res['headline']}**", ""]
    if res["problems"]:
        L += ["Validity problems: " + "; ".join(res["problems"][:6]), ""]
    t = res["thresholds"]
    L += [f"Thresholds: tie {t['tie_tol']:g} (1 + L); float-only comparison beyond {t['float_only_rel']:g} relative; near-zero residual "
          f"RMS <= {t['res_rel']:g} x capacity; separated >= {t['sep_rel']:g} of the reference; alias candidate SSE < "
          f"{t['local_frac']:g} x the local floor; merge = identified distance <= {t['merge_tol']:g} (operational, added by the "
          f"driver); jump = step > {t['jump_factor']:g} x the branch's median step (round-off floor {t['jump_floor']:g}); "
          f"refinement depth {t['max_refine']}.", ""]
    for k, v in res["provenance"].items():
        L.append(f"- {k}: {v}")
    L += ["", "Question 1 (noise-free, mu = 0 endpoints): " + (
        "; ".join(f"{b}: SSE {v['sse']:.3g} (exact {v['sse_x']}), identified error {v['err_id']:.3g}, {v['cls']}; moved by the mu "
                  f"switch: identified {v['mu_switch_id']}, current plan {v['mu_switch_full']}, whole schedule {v['mu_switch_theta']}"
                  for b, v in res["q1"].items()) or "no endpoint"), ""]
    q2 = res["q2"]
    L.append(f"Question 2 (noisy logs): {q2['result']}")
    for n, w in q2.get("witnesses", {}).items():
        L.append(f"  - {n}: L {w['L']:.8g}, exact {w['Lx']}  -> {q2['rows'].get(n)}")
    c = res.get("continuation")
    if c:
        p = c["pattern"]
        L += ["", f"Continuation: {describe_pattern(p)}. Crossings (objective order of the branches changes; an interval, not a "
              f"location): {p.get('crossings')}. Refinement points are extra samples; each record names its start lambda.",
              "| lambda | competitor L (exact), SSE / label / start / err id, full | truth branch L (exact), SSE / label / start / err id, full | order | branch distance id / full |",
              "|---|---|---|---|---|"]
        for r in c["rows"]:
            k = f"{r['lam']:g}"
            a, b = r["comp"], r["truth"]
            L.append(f"| {k} | {a['L']} ({a['Lx']}), {a['sse']} / {a['label']} / {a['start_lam']} / {a['err_id_rel']}, {a['err_full_rel']} | "
                     f"{b['L']} ({b['Lx']}), {b['sse']} / {b['label']} / {b['start_lam']} / {b['err_id_rel']}, {b['err_full_rel']} | "
                     f"{r['order']} | {p.get('dist_identified', {}).get(k)} / {p.get('dist_full', {}).get(k)} |")
    if "profile" in res:
        L += ["", f"Profile: {res['profile']['verdict']} ({res['profile']['note']})"]
    return "\n".join(L) + "\n"


def candidate_at(case, rec, rr, sr):
    """A verified alias candidate under thresholds (rr, sr): nf_class, then the exact SSE below the bound at that sr."""
    r = dict(n_obs=case.n_obs, cap_med=case.cap_med, ref_med=case.ref_med, lam_min_id=case.lam_min_id)
    if SM.nf_class(rec, r, rr, sr) != "near-zero-residual alias candidate":
        return False
    return rec.get("sse_x") is not None and max(rec["sse_x"], 0.0) < SM.LOCAL_FRAC * case.lam_min_id * (sr * case.ref_med) ** 2


def sensitivity_table(items):
    """The 3 x 3 threshold-sensitivity table over every usable mu = 0 endpoint of the listed (case, directory) pairs, with
    the exact-SSE confirmation applied at each cell. Records that fail validation are excluded and counted."""
    n = {(rr, sr): 0 for rr in SM.GRID_RES for sr in SM.GRID_SEP}
    excluded = 0
    for case, d in items:
        for f in sorted(x for x in os.listdir(d) if x.startswith("polish-") and x.endswith(".jsonl")):
            for rec in Store(os.path.join(d, f)).all().values():
                if rec.get("kind") != "polish" or rec.get("lam") != 0.0 or rec.get("mu") != 0.0 or not usable(case, rec):
                    excluded += 1
                    continue
                for (rr, sr) in n:
                    n[(rr, sr)] += candidate_at(case, rec, rr, sr)
    lines = ["| RES_REL \\ SEP_REL | " + " | ".join(f"{x:g}" for x in SM.GRID_SEP) + " |", "|---" * (1 + len(SM.GRID_SEP)) + "|"]
    for rr in SM.GRID_RES:
        lines.append(f"| {rr:g} | " + " | ".join(str(n[(rr, sr)]) for sr in SM.GRID_SEP) + " |")
    return "\n".join(lines) + f"\n\n(excluded as invalid: {excluded} records)"


# ------------------------------------------------------------------ the real cases

CASES = {
    1: dict(key=("k0.0/12-4", 4, "step", 8, 0.01), role="disputed", expect="B", grid="full", reverse=True, profile=True, probe=False),
    2: dict(key=("k0.0/12-4", 6, "event_response", 8, 0.01), role="disputed", expect="orig", grid="full", reverse=True, profile=True, probe=False),
    3: dict(key=("k0.0/12-4", 1, "step", 0, 0.1), role="disputed + noise-free probe", expect="G", grid="full", reverse=True, profile=True, probe=True),
    4: dict(key=("k0.0/12-4", 7, "constant", 0, 0.01), role="suboptimality control", expect="A", grid="ends", reverse=False, profile=False, probe=False),
    5: dict(key=("k0.0/12-6", 3, "step", 0, 0.01), role="noise-free probe only", expect=None, grid="none", reverse=False, profile=False, probe=True),
    6: dict(key=("k0.003/12-6", 4, "event_response", 16, 0.1), role="disputed", expect="G", grid="full", reverse=True, profile=True, probe=False),
    7: dict(key=("k0.003/12-6", 1, "step", 8, 0.1), role="negative control", expect="A", grid="ends", reverse=False, profile=False, probe=False),
    8: dict(key=("k0.0/12-4", 1, "constant", 0, 0.01), role="clean control", expect="orig", fallback=True, grid="full", reverse=False, profile=False, probe=False),
}
PLAN_DIR = results("start-div-full")
EC_DIR = results("start-div-econtrols")


def select_provenance(num, exact_fn):
    """Competitor and E endpoint of case num from the start-strategy comparison and truth-start control records. exact_fn(theta) -> exact loss on the
    case's noisy logs (or None); it re-ranks the candidates within 1e-3 relative of the lowest float objective.
    Returns (given, table) or raises."""
    import start_div as S
    import start_div_report as R
    from rev_fork import read_records
    d = CASES[num]
    k = d["key"]
    plan = S.load_plan(PLAN_DIR)
    done, _ = read_records(os.path.join(PLAN_DIR, "runs.jsonl"), S.task_key, plan["fingerprint"])
    group = next(c[0] for c in plan["cases"] if tuple(c[1:]) == k)
    recs = [done[tuple(tk)] for tk in plan["tasks"] if tuple(tk[:5]) == k and tk[5] != "E"]
    row = plan["rows"][json.dumps(list(k))]
    if group == "T":
        e_rec, e_file = done[k + ("E", 0)], os.path.join(PLAN_DIR, "runs.jsonl")
    else:
        ec, ecf = read_records(os.path.join(EC_DIR, "runs.jsonl"), S.task_key, plan["fingerprint"])
        assert not ecf
        e_rec, e_file = ec[k + ("E", 0)], os.path.join(EC_DIR, "runs.jsonl")
    allr = recs + [e_rec]
    bad = [r for r in allr if r.get("plan_id") != plan["plan_id"] or "failed" in r]
    assert not bad, (k, "records of another plan or failed", len(bad))
    if group != "T":
        import start_div_econtrols as EC
        assert {r["ec_build"] for r in ec.values()} == {EC.EC_BUILD} and {r["plan_id"] for r in ec.values()} == {plan["plan_id"]}, \
            "econtrols records are not of the current start_div_econtrols build"
    assert len({r["L_o"] for r in allr}) == 1, (k, "L_o differs between runs")
    Lxs = {r["L_o_exact"] for r in allr if "L_o_exact" in r}
    assert len(Lxs) <= 1, k
    Lx = next(iter(Lxs)) if Lxs else None
    L_o, err_o = e_rec["L_o"], e_rec["err_o"]
    e = e_rec["fits"][0]
    cands = [dict(strategy="orig", L=L_o, L_exact=Lx, err_id_rel=err_o, theta=row["theta_hat"],
                  source=dict(file=os.path.join(PLAN_DIR, "plan.json"), task=list(k), fit="rows.theta_hat", plan_id=plan["plan_id"],
                              label=row.get("label")))]
    for r in recs:
        for x in r["fits"]:
            if R.status(x, L_o, Lx) == "valid":
                cands.append(dict(strategy=r["strategy"], L=x["L"], L_exact=x.get("L_exact"), err_id_rel=x["err_id_rel"],
                                  theta=x["theta"], source=dict(file=os.path.join(PLAN_DIR, "runs.jsonl"), label=x.get("label"),
                                                                task=[*k, r["strategy"], r["part"]], fit=x["idx"],
                                                                plan_id=r["plan_id"], fingerprint=r["fingerprint"])))
    worse = lambda c: c["err_id_rel"] - e["err_id_rel"] >= R.WORSEN_PP and c["err_id_rel"] > R.MATERIAL  # noqa: E731
    mis = [c for c in cands if worse(c)]
    table = dict(group=group, n_candidates=len(cands), n_misaligned=len(mis), E=dict(L=e["L"], err=e["err_id_rel"]))
    if mis:
        lo = min(c["L"] for c in mis)
        grp = [c for c in mis if c["L"] <= lo * (1 + 1e-3)]
        for c in grp:
            c["Lx_here"] = exact_fn(c["theta"])
        table["rerank_group"] = [(c["strategy"], c["L"], c["Lx_here"]) for c in grp]
        if len(grp) > 1 and any(c["Lx_here"] is None for c in grp):
            raise SystemExit(f"case {num}: {len(grp)} candidates within 1e-3 of the lowest and an exact loss is unavailable: the "
                             f"selection is undecidable ({table['rerank_group']})")
        pick = min(grp, key=lambda c: c["Lx_here"]) if len(grp) > 1 else grp[0]
    else:
        pick = cands[0] if d.get("fallback") else None
        table["fallback_original"] = pick is not None
    if d["expect"] is None:
        pick = None  # a probe-only case has no competitor, whatever the records hold
    elif pick is None or pick["strategy"] != d["expect"]:
        raise SystemExit(f"case {num}: selection gives {None if pick is None else pick['strategy']}, expected {d['expect']}: "
                         f"{table}")
    given = {"E": dict(theta=e["theta"], source=dict(file=e_file, task=[*k, "E", 0], fit=0, plan_id=plan["plan_id"], label=e.get("label"),
                                                    fingerprint=e_rec["fingerprint"], ec_build=e_rec.get("ec_build"),
                                                    L=e["L"], err=e["err_id_rel"]))}
    if pick is not None:
        given["competitor"] = dict(theta=pick["theta"], source=dict(**pick["source"], strategy=pick["strategy"], L=pick["L"],
                                                                    L_exact=pick["L_exact"], err=pick["err_id_rel"]))
    return given, table


def real_case(num):
    import est_grade as G
    import start_div as S
    from est_fit import Window, fit
    d = CASES[num]
    cell, seed, family, t, s = d["key"]
    inst, cfg, sched, ep, xs, noise = G.episode(seed, family, cell)
    w = G.setup_window(inst, cfg, sched, ep, xs, t)
    assert w["complete"]
    cap_med = float(np.median(inst.capacity))
    ref_med = float(np.median(np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)))
    sigma = s * cap_med
    prior, _ = G.arm_priors(seed, family, t, G.HP, w["cols"], int(inst.n_regions), w["theta_true"], w["persistence"])["truth_free"]
    a0 = [ep.actions[t + j] for j in range(G.HP)]
    nz = [noise[t + j] for j in range(G.HP)]
    F_eig = np.sort(np.asarray(w["F_eig"], float))[::-1]
    C = (np.asarray(w["F_basis"], float).T @ w["E0"]) if w["d_ex"] > 0 else None

    def window(lam, mu):
        return Window(w["steps"], w["Es"], [a + lam * sigma * n for a, n in zip(a0, nz)], prior, mu)

    given, table = select_provenance(num, lambda th: S.exact_L(window(1.0, G.MU), th))

    def diag(win, th):
        """Truth-relative masks and the per-step noise-free residual of a lam = 0 point (alias_diag section 3)."""
        ev = win.evaluate(th)
        mk = G.masks_at(win, ev, w)
        return dict(steps_equal=mk["steps_equal"], steps_equal_core=mk["steps_equal_core"], status_hat=mk["status_hat"],
                    residual_norm=[float(np.linalg.norm(x - y)) for x, y in zip(ev.a0, a0)])

    def dist(a, b):
        dc = w["E0"] @ (np.asarray(a, float) - np.asarray(b, float))
        return float(np.linalg.norm(w["F_basis"].T @ dc) / ref_med), float(np.linalg.norm(dc) / ref_med)

    def grade(th):
        g = G.grade(w, th, 0.0, ref_med)
        return dict(err_id_rel=g["err_id_rel"], err_full_rel=g["err_full_rel"])

    def profile_solve(win, start, C_, f, tol):
        from est_reduce import region_qp
        ev = win.evaluate(start)
        Gx, hx = np.vstack([C_, -C_]), np.r_[f + tol, -(f - tol)]
        return region_qp([st.qp for st in win.steps], win.Es, ev.acts, win.a_obs, win.prior, win.mu, extra=(Gx, hx))

    lams = {"full": GRID_LAMS, "ends": ENDPOINT_LAMS, "none": ()}[d["grid"]]
    case = Case(name=f"case{num}", key=d["key"], build=f"{G.FINGERPRINT}+{S.FINGERPRINT}", diag=diag, mu=G.MU, prior=prior, theta_true=np.asarray(w["theta_true"], float),
                window=window, grade=grade, dist=dist, exact=lambda win, th: S.exact_L(win, th), n_obs=int(sum(a.size for a in a0)),
                cap_med=cap_med, ref_med=ref_med, lam_min_id=float(F_eig[w["d_ex"] - 1]) if w["d_ex"] > 0 else None, functional=C,
                profile_solve=profile_solve, fit=fit, given=given,
                plan=dict(role=d["role"], lams=list(lams), cont=d["grid"] != "none", refine=d["grid"] == "full", reverse=d["reverse"],
                          probe=d["probe"], profile=d["profile"], selection=table))
    for nm, g in given.items():  # the records must reproduce on this machine: same float loss as recorded
        L_ev = float(window(1.0, G.MU).evaluate(np.asarray(g["theta"], float)).L)
        g["source"]["L_evaluated"] = L_ev
        if abs(L_ev - g["source"]["L"]) > 1e-6 * (1.0 + g["source"]["L"]):
            raise SystemExit(f"case {num}: {nm} record does not reproduce: recorded L {g['source']['L']}, evaluated {L_ev}")
    return case


def smoke(num):
    """No fits: build the case, check that the loaded endpoints reproduce their recorded loss, exact losses, path."""
    case = build_case(("real", num))
    w1 = case.window(1.0, case.mu)
    print(f"case {num} {case.key}: dim {len(case.theta_true)}, n_obs {case.n_obs}, lam_min_id {case.lam_min_id}, "
          f"ref_med {case.ref_med:.4g}, plan {case.plan['role']}, lams {case.plan['lams']}")
    for nm, g in case.given.items():
        t0 = time.perf_counter()
        Lx = case.exact(w1, np.asarray(g["theta"], float))
        print(f"  {nm}: recorded L {g['source']['L']:.10g}, evaluated {g['source']['L_evaluated']:.10g}, exact "
              f"{Lx if Lx is None else format(Lx, '.10g')} ({time.perf_counter() - t0:.1f} s), identified error "
              f"{case.grade(np.asarray(g['theta'], float))['err_id_rel']:.4g} (recorded {g['source']['err']:.4g})")
    if "competitor" in case.given:
        path = straight_path(case, case.given["E"]["theta"], case.given["competitor"]["theta"])
        print("  path truth -> competitor, SSE noise-free / noisy at alpha 0, 0.5, 1:", [(round(path[i]["sse0"], 5), round(path[i]["sse1"], 5)) for i in (0, 10, 20)])
    if case.plan["profile"] and case.functional is not None:  # wiring check of the equality rows on one interior point
        import tempfile
        d = tempfile.mkdtemp(prefix="alias-smoke-")
        t0 = time.perf_counter()
        run_profile_point(case, d, N_PROFILE // 2, case.given["E"]["theta"], case.given["competitor"]["theta"])
        r = next(iter(Store(os.path.join(d, "profile.jsonl")).all().values()))
        print(f"  profile point alpha 0.5 ({time.perf_counter() - t0:.1f} s): ok {r['ok']}, best {r.get('best')}, starts "
              f"{ {k: (v.get('status'), v.get('feasible'), v.get('functional_resid')) for k, v in r['starts'].items()} }")


# ------------------------------------------------------------------ CLI

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("provenance")
    p.add_argument("num", type=int)
    r = sub.add_parser("run")
    r.add_argument("num", type=int)
    r.add_argument("--out", required=True)
    r.add_argument("--procs", type=int, default=3)
    sm = sub.add_parser("smoke")
    sm.add_argument("num", type=int)
    a = sub.add_parser("assemble")
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        sys.exit("set OPENBLAS_NUM_THREADS=1")
    if args.cmd == "provenance":
        case = build_case(("real", args.num))
        print(json.dumps(dict(table=case.plan["selection"], sources={k: v["source"] for k, v in case.given.items()}), indent=1, default=str))
    elif args.cmd == "smoke":
        smoke(args.num)
    elif args.cmd == "run":
        res = run_case(("real", args.num), args.out, args.procs)
        print(res["headline"])
    else:
        names = sorted(x for x in os.listdir(args.out) if x.startswith("case") and os.path.isdir(os.path.join(args.out, x)))
        items, refused = [], []
        for n in names:  # rebuild every case, revalidate its records and regenerate its result from them
            case = build_case(("real", int(n[4:])))
            lk = open(os.path.join(args.out, n, "run.lock"), "w")
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                sys.exit(f"{n}: a run is active; assemble after it finishes")
            res = assemble_case(case, os.path.join(args.out, n))
            if not res["problems"]:
                items.append((case, os.path.join(args.out, n)))
            print(open(os.path.join(args.out, n, "result.md")).read())
            if res["problems"]:
                refused.append(n)
        print("Threshold sensitivity:\n" + sensitivity_table(items) + f"\n(cases excluded for validity problems: {len(refused)})")
        if refused:
            print("Cases with validity problems:", ", ".join(refused))
            sys.exit(1)


if __name__ == "__main__":
    main()
