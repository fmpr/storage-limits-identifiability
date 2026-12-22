"""Test the alias driver's classification, continuation, refinement, resume and validation on piecewise-affine maps with enumerable pieces.

Toy: one scalar plan coordinate theta >= 0, steps a_j(theta) = np.interp(theta, kinks, values) (flat beyond the last kink),
logs a_j(theta*) + lam n_j, loss sum (a_j - log_j)^2 + mu (theta - prior)^2, a deterministic local descent in place of the
estimator (piece-wise exact minimisation, stop where both one-sided derivatives point outward), exact loss = float loss.
The identified coordinate is theta itself (reference 1, capacity 1, one observation per step).

Situations (each driven through alias_test.run_case, then asserted):
  alias        a tent with a zero-residual second plan: headline "near-zero-residual alias candidate"
  merge        a noise-made competitor that is lower on the noisy logs and merges as the noise vanishes:
               "competitor lower; merges with the truth branch by lambda ..."
  suboptimal   a competitor whose objective is above a truth-side witness: "competitor suboptimal"
plus: ties, unavailable exact loss, jump / separated / fail patterns, refinement triggers, resume, a fit failure that must
give "numerically unresolved", a record of another build that must be refused, and the profile verdict.
Run with a 4 GB memory cap: systemd-run --user --scope -p MemoryMax=4G python experiments/alias_fixtures.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

import alias_summary as SM  # noqa: E402
import alias_test as AT  # noqa: E402

RESULTS = []
MU = 1e-6
CALLS = {"fit": 0}


def check(name, ok, **info):
    RESULTS.append(dict(check=name, ok=bool(ok), **info))
    print(f"  [{'ok' if ok else 'FAIL'}] {name} " + " ".join(f"{k}={v}" for k, v in info.items()), flush=True)


# ------------------------------------------------------------------ the toy map

class ToyWindow:
    def __init__(self, steps, a_obs, prior, mu):
        self.steps, self.a_obs, self.prior, self.mu = steps, a_obs, np.asarray(prior, float), float(mu)

    def evaluate(self, th):
        x = float(np.maximum(np.asarray(th, float), 0.0).ravel()[0])
        L, acts = self.mu * (x - self.prior[0]) ** 2, []
        for (k, v), o in zip(self.steps, self.a_obs):
            L += float(np.interp(x, k, v) - o) ** 2
            i = int(np.clip(np.searchsorted(k, x, "right") - 1, 0, len(k) - 1))
            acts.append(np.eye(len(k), dtype=bool)[i])
        return SimpleNamespace(theta=np.array([x]), L=float(L), acts=acts)


def slope(k, v, i):
    return 0.0 if i >= len(k) - 1 or i < 0 else (v[i + 1] - v[i]) / (k[i + 1] - k[i])


def toy_fit(win, start):
    """Local descent: move into the side with a negative one-sided derivative, to the piece minimiser or the next kink."""
    t0 = time.perf_counter()
    CALLS["fit"] += 1
    x = max(float(np.asarray(start, float).ravel()[0]), 0.0)
    kinks = sorted({float(q) for k, _ in win.steps for q in k})
    it = 0
    for it in range(1, 500):
        r = [float(np.interp(x, k, v) - o) for (k, v), o in zip(win.steps, win.a_obs)]
        ms = {}
        for side, mode in (("R", "right"), ("L", "left")):
            ms[side] = [slope(k, v, int(np.clip(np.searchsorted(k, x, mode) - 1, 0, len(k) - 1)) if side == "R" else
                              int(np.clip(np.searchsorted(k, x, "left") - 1, 0, len(k) - 1))) for k, v in win.steps]
        dR = 2 * sum(m * q for m, q in zip(ms["R"], r)) + 2 * win.mu * (x - win.prior[0])
        dL = 2 * sum(m * q for m, q in zip(ms["L"], r)) + 2 * win.mu * (x - win.prior[0])
        if dR < -1e-13:
            m, nxt = ms["R"], next((q for q in kinks if q > x + 1e-15), np.inf)
        elif dL > 1e-13:
            m, nxt = ms["L"], max([q for q in kinks if q < x - 1e-15] + [0.0])
        else:
            break
        den = sum(q * q for q in m) + win.mu
        step = -(sum(q * w for q, w in zip(m, r)) + win.mu * (x - win.prior[0])) / den
        x = min(x + step, nxt) if dR < -1e-13 else max(x + step, nxt)
    th = np.array([x])
    return SimpleNamespace(theta=th, L=win.evaluate(th).L, label="local_min_tol", n_iter=it, seconds=time.perf_counter() - t0)


def make_toy(name, steps_kv, theta_true, noise, comp, E, plan_over=None, exact=None, fit=toy_fit, prior=None):
    prior = np.array([theta_true if prior is None else prior], float)
    a0 = [float(np.interp(theta_true, k, v)) for k, v in steps_kv]

    def window(lam, mu):
        return ToyWindow(steps_kv, [a + lam * n for a, n in zip(a0, noise)], prior, mu)

    plan = dict(role="toy", lams=list(AT.GRID_LAMS), cont=True, refine=True, reverse=False, probe=False, profile=True)
    plan.update(plan_over or {})
    F = sum(slope(k, v, int(np.clip(np.searchsorted(k, theta_true, "right") - 1, 0, len(k) - 1))) ** 2 for k, v in steps_kv)
    return AT.Case(name=name, key=("toy", 0, name, 0, 0.0), build="toy", mu=MU, prior=prior, theta_true=np.array([theta_true], float),
                   window=window, grade=lambda th: dict(err_id_rel=abs(float(th[0]) - theta_true), err_full_rel=abs(float(th[0]) - theta_true)),
                   dist=lambda a, b: (abs(float(a[0]) - float(b[0])),) * 2, exact=exact or (lambda w, th: w.evaluate(th).L),
                   n_obs=len(steps_kv), cap_med=1.0, ref_med=1.0, lam_min_id=F, functional=np.array([[1.0]]),
                   profile_solve=lambda w, s0, C, f, tol: (np.array([float(f[0])]), "optimal"), fit=fit,
                   given=dict(competitor=dict(theta=[comp], source="toy"), E=dict(theta=[E], source="toy")), plan=plan)


K4 = (0.0, 1.0, 2.0, 3.0)
TOYS = {
    "alias": lambda: make_toy("alias", [(K4, (0.0, 1.0, 0.0, 0.0))], 0.5, [0.2], 1.3, 0.7),
    "merge": lambda: make_toy("merge", [(K4, (1.75, 1.75, 1.25, 0.25)), (K4, (1.0, 1.0, 1.25, 0.75))], 1.25, [-0.5, -0.25], 2.275, 1.85),
    "suboptimal": lambda: make_toy("suboptimal", [(K4, (0.25, 1.0, 1.5, 2.0)), (K4, (1.0, 0.5, 1.25, 0.75))], 0.5, [0.0, 0.5], 1.462, 0.192),
}


def toy_case(name):
    return TOYS[name]()


def run(name, tmp, procs=1, case=None):
    """Drive a toy through run_case (serial: the toy case is built in this process)."""
    if case is not None:
        AT._CACHE[("toy", name)] = case
    return AT.run_case(("toy", name), tmp, procs)


def rec(lam, L, Lx=None, ok=True, mask="m", theta=0.0, name="merge"):
    """A fabricated, otherwise valid, continuation record (it must pass check_rec)."""
    ridge = (theta - 1.25) ** 2  # the merge toy's prior is its true plan, 1.25
    return dict(key=AT.kkey("cont", "x", lam, MU), kind="cont", branch="x", lam=float(lam), mu=MU, logs=f"lam={lam:g}", case=name,
                schema=AT.SCHEMA, build="toy", diag_build=AT.DIAG_BUILD, inputs=AT.inputs_id(toy_case("merge")), theta=[theta], L=L,
                Lx=Lx, ridge_unit=ridge, sse=L - MU * ridge, sse_x=None if Lx is None else Lx - MU * ridge, err_id_rel=abs(theta - 1.25),
                err_full_rel=abs(theta - 1.25), exact_error=None, ok=ok, mask=mask, problems=[] if ok else ["failed"])


# ------------------------------------------------------------------ pure logic
def fx_logic():
    print("fixture A: compare, ties, unavailable exact loss, headline precedence, witness comparison", flush=True)
    a, b = dict(L=1.0, Lx=1.0), dict(L=1.0 + 5e-7, Lx=1.0 + 5e-7)
    check("tie_on_exact_within_1e-6", AT.compare(a, b) == "tie")
    check("exact_decides_beyond_tie", AT.compare(dict(L=1, Lx=1.0), dict(L=1, Lx=1.01)) == "a lower")
    check("float_only_decided_beyond_1e-3", AT.compare(dict(L=1.0, Lx=None), dict(L=1.002, Lx=1.002)) == "a lower")
    check("float_only_unresolved_within_1e-3", AT.compare(dict(L=1.0, Lx=None), dict(L=1.0005, Lx=1.0005)) == "unresolved")
    check("float_only_never_a_tie", AT.compare(dict(L=1.0, Lx=None), dict(L=1.0, Lx=None)) == "unresolved")
    q = lambda res: dict(result=res)  # noqa: E731
    pat_m = dict(pattern="merge", merge_lambda=0.25, jumps=[])
    check("headline_a_failure_first", AT.headline(True, ["x"], ["c"], q("competitor lower"), pat_m) == "numerically unresolved")
    check("headline_b_alias_over_witness", AT.headline(True, [], ["c"], q("truth-side witness lower"), pat_m) == "near-zero-residual alias candidate")
    check("headline_c_suboptimal", AT.headline(True, [], [], q("truth-side witness lower"), pat_m) == "competitor suboptimal")
    check("headline_d_with_pattern", AT.headline(True, [], [], q("competitor lower"), pat_m) == "competitor lower; merges with the truth branch by lambda 0.25")
    check("headline_probe_only", AT.headline(False, [], [], q("not applicable"), None) == "no near-zero-residual alias candidate found")
    check("headline_unresolved_comparison", AT.headline(True, [], [], q("numerically unresolved"), pat_m) == "numerically unresolved")
    comp = dict(L=1.0, Lx=1.0)
    w1 = {"E": dict(L=1.2, Lx=1.2), "t": dict(L=1.5, Lx=1.5)}
    check("q2_competitor_lower", AT.witness_comparison(comp, w1)["result"] == "competitor lower")
    check("q2_one_witness_lower_is_enough", AT.witness_comparison(comp, {**w1, "w": dict(L=0.9, Lx=0.9)})["result"] == "truth-side witness lower")
    check("q2_tie", AT.witness_comparison(comp, {**w1, "w": dict(L=1.0, Lx=1.0)})["result"] == "tie")
    check("q2_unresolved", AT.witness_comparison(dict(L=1.0, Lx=None), {"w": dict(L=1.0004, Lx=None)})["result"] == "numerically unresolved")
    check("jumps_flag_above_10x_median", [round(j[2], 3) for j in AT.jumps_from_steps([(1, .5, .01), (.5, .25, .012), (.25, 0, .5)])] == [0.5])
    check("no_jump_when_even", AT.jumps_from_steps([(1, .5, .01), (.5, .25, .012), (.25, 0, .011)]) == [])
    pv = lambda x: dict(L=x, Lx=x)  # noqa: E731
    check("profile_barrier", AT.profile_verdict([pv(0.9)], pv(0.5), pv(0.6)) == "barrier above both endpoints")
    check("profile_no_barrier", AT.profile_verdict([pv(0.55)], pv(0.5), pv(0.6)) == "no barrier found")
    check("profile_nothing_solved", AT.profile_verdict([None, None], pv(0.5), pv(0.6)).startswith("numerically unresolved"))
    check("profile_unresolved_comparison", AT.profile_verdict([dict(L=0.5004, Lx=None)], dict(L=0.5, Lx=None), pv(0.4)).startswith("numerically unresolved"))
    case = toy_case("merge")
    pat = lambda comp_, truth_: AT.continuation_pattern(case, comp_, truth_)  # noqa: E731
    mk = lambda lam, th, mask="m": rec(lam, 1.0, 1.0, theta=th, mask=mask)  # noqa: E731
    sep = pat([mk(1, 3.0), mk(.5, 3.0), mk(0, 3.0)], [mk(1, 1.0), mk(.5, 1.0), mk(0, 1.0)])
    check("pattern_separated", sep["pattern"] == "separated" and sep["merge_lambda"] is None)
    jmp = pat([mk(1, 3.0), mk(.5, 3.0), mk(.25, 3.0), mk(.1, 3.0), mk(0, 2.0)], [mk(1, 1.0), mk(.5, 1.0), mk(.25, 1.0), mk(.1, 1.0), mk(0, 1.0)])
    check("pattern_jump_without_merge", jmp["pattern"] == "jump" and jmp["jumps"][0][:3] == ("competitor", 0.1, 0.0), jumps=jmp["jumps"])
    mer = pat([mk(1, 3.0), mk(.5, 3.0), mk(.25, 1.0), mk(.1, 1.0), mk(0, 1.0)], [mk(1, 1.0), mk(.5, 1.0), mk(.25, 1.0), mk(.1, 1.0), mk(0, 1.0)])
    check("pattern_merge_with_its_jump_listed", mer["pattern"] == "merge" and mer["merge_lambda"] == 0.25 and len(mer["jumps"]) == 1)
    bad = pat([mk(1, 3.0), rec(.5, np.nan, ok=False), mk(0, 1.0)], [mk(1, 1.0), mk(.5, 1.0), mk(0, 1.0)])
    check("pattern_fail", bad["pattern"] == "fail")
    r_ = AT.refine_intervals(case, [rec(1, 1.0, 1.0, theta=3.0), rec(.5, 1.0, 1.0, theta=3.0, mask="n"), rec(0, 1.0, 1.0, theta=3.0, mask="n")],
                             [rec(1, 2.0, 2.0, theta=1.0), rec(.5, 2.0, 2.0, theta=1.0), rec(0, 2.0, 2.0, theta=1.0)], [1.0, 0.5, 0.0])
    check("refine_on_mask_change_only_in_that_interval", [(h, l) for h, l, _ in r_] == [(1, .5)] and "competitor mask changes" in r_[0][2], r=r_)
    r2 = AT.refine_intervals(case, [rec(1, 1.0, 1.0, theta=3.0), rec(.5, 3.0, 3.0, theta=3.0), rec(0, 3.0, 3.0, theta=3.0)],
                             [rec(1, 2.0, 2.0, theta=1.0), rec(.5, 2.0, 2.0, theta=1.0), rec(0, 2.0, 2.0, theta=1.0)], [1.0, 0.5, 0.0])
    check("refine_on_order_change", [(h, l) for h, l, _ in r2] == [(1, .5)] and "objective order changes" in r2[0][2])
    r3 = AT.refine_intervals(case, [rec(1, 1.0, 1.0, theta=3.0), rec(.5, np.nan, ok=False), rec(0, 1.0, 1.0, theta=3.0)],
                             [rec(1, 2.0, 2.0, theta=1.0), rec(.5, 2.0, 2.0, theta=1.0), rec(0, 2.0, 2.0, theta=1.0)], [1.0, 0.5, 0.0])
    check("refine_on_failure_both_intervals", len(r3) == 2 and all("competitor fit failed" in w for _, _, w in r3))


# ------------------------------------------------------------------ toy situations
def fx_toys(tmp):
    print("fixture B: alias / merge / suboptimal through run_case", flush=True)
    out = {}
    for nm in ("alias", "merge", "suboptimal"):
        out[nm] = run(nm, tmp)
        r = out[nm]
        print(f"    {nm}: {r['headline']}  | q2 {r['q2']['result']} | pattern {r.get('continuation', {}).get('pattern', {}).get('pattern')} "
              f"| q1 {json.dumps({k: (v['cls'], round(v['err_id'], 4)) for k, v in r['q1'].items()})}", flush=True)
    check("alias_headline", out["alias"]["headline"] == "near-zero-residual alias candidate" and out["alias"]["verified_candidates"] == ["comp"],
          cands=out["alias"]["verified_candidates"])
    check("merge_headline", out["merge"]["headline"].startswith("competitor lower; merges with the truth branch by lambda"),
          headline=out["merge"]["headline"])
    check("merge_no_alias_candidate", out["merge"]["verified_candidates"] == [])
    check("suboptimal_headline", out["suboptimal"]["headline"] == "competitor suboptimal", headline=out["suboptimal"]["headline"])
    cm = out["merge"]["continuation"]["pattern"]
    orders = {r["lam"]: r["order"] for r in out["merge"]["continuation"]["rows"]}
    check("merge_crossings_are_real_sign_changes", cm["crossings"] != [] and all(
        orders[c["hi"]] != orders[c["lo"]] for c in cm["crossings"]) and any("a lower" in (orders[c["hi"]], orders[c["lo"]]) for c in cm["crossings"]),
        crossings=[(c["hi"], c["lo"]) for c in cm["crossings"]], orders=sorted(orders.items()))
    check("merge_refinement_complete_and_valid", out["merge"]["problems"] == [], problems=out["merge"]["problems"])
    return out


def fx_resume_validity(tmp):
    print("fixture C: resume, a fit failure, a record of another build", flush=True)
    t2 = os.path.join(tmp, "resume")
    run("merge", t2)
    n0 = CALLS["fit"]
    r = run("merge", t2)
    check("resume_refits_nothing", CALLS["fit"] == n0, extra_fits=CALLS["fit"] - n0)

    def bad_fit(win, start):
        if abs(win.a_obs[0] - (np.interp(1.25, K4, (1.75, 1.75, 1.25, 0.25)) - 0.5 * 0.25)) < 1e-12:  # lam = 0.25 on the merge logs
            raise RuntimeError("injected solver failure")
        return toy_fit(win, start)

    case = make_toy("merge_fail", [(K4, (1.75, 1.75, 1.25, 0.25)), (K4, (1.0, 1.0, 1.25, 0.75))], 1.25, [-0.5, -0.25], 2.275, 1.85, fit=bad_fit)
    rf = run("merge_fail", os.path.join(tmp, "fail"), case=case)
    check("fit_failure_gives_numerically_unresolved", rf["headline"] == "numerically unresolved" and any("injected" in p for p in rf["problems"]),
          headline=rf["headline"])
    # another build: edit one record's build and assemble again
    d = os.path.join(t2, "merge")
    p = os.path.join(d, "cont-comp.jsonl")
    lines = open(p).read().splitlines()
    first = json.loads(lines[0])
    first["build"] = "other"
    lines[0] = json.dumps(first)
    lines = [json.dumps({**json.loads(x), "key": json.loads(x)["key"]}) for x in lines]
    open(p, "w").write("\n".join(lines) + "\n")
    ra = AT.assemble_case(toy_case("merge"), d)
    check("other_build_record_refused", ra["headline"] == "numerically unresolved" and any("another build" in x for x in ra["problems"]))


def fx_exact_none(tmp):
    print("fixture D: unavailable exact loss on the competitor decides on the float loss only beyond 1e-3", flush=True)
    base = toy_case("suboptimal")
    th_c = base.given["competitor"]["theta"][0]
    ex = lambda w, th: None if abs(float(th[0]) - th_c) < 1e-9 else w.evaluate(th).L  # noqa: E731
    case = make_toy("subopt_noexact", [(K4, (0.25, 1.0, 1.5, 2.0)), (K4, (1.0, 0.5, 1.25, 0.75))], 0.5, [0.0, 0.5], 1.462, 0.192, exact=ex)
    r = run("subopt_noexact", os.path.join(tmp, "noex"), case=case)
    check("float_only_decides_when_gap_large", r["q2"]["result"] == "truth-side witness lower" and r["q2"]["competitor"]["Lx"] is None,
          q2=r["q2"]["result"])
    # a competitor whose float loss is within 1e-3 of the witness's: unresolved
    case2 = make_toy("subopt_close", [(K4, (0.25, 1.0, 1.5, 2.0)), (K4, (1.0, 0.5, 1.25, 0.75))], 0.5, [0.0, 0.5], 0.192, 0.192, exact=lambda w, th: None,
                     plan_over=dict(cont=False, refine=False, profile=False))
    r2 = run("subopt_close", os.path.join(tmp, "close"), case=case2)
    check("close_float_losses_unresolved", r2["q2"]["result"] == "numerically unresolved", q2=r2["q2"]["result"], headline=r2["headline"])


def fx_profile(tmp):
    print("fixture E: profile verdict equals a dense scan on the suboptimal toy", flush=True)
    case = toy_case("suboptimal")
    r = json.load(open(os.path.join(tmp, "suboptimal", "result.json")))
    pr = r["profile"]
    win = case.window(1.0, MU)
    E, C = case.given["E"]["theta"][0], case.given["competitor"]["theta"][0]
    vals = [win.evaluate(np.array([(1 - a) * E + a * C])).L for a in np.linspace(0, 1, AT.N_PROFILE)]
    pr["values"] = [v["L"] for v in pr["values"]]
    expect = "barrier above both endpoints" if max(vals[1:-1]) > max(vals[0], vals[-1]) else "no barrier found"
    check("profile_values_match_scan", np.allclose(pr["values"], vals, atol=1e-12))
    check("profile_verdict_matches_scan", pr["verdict"] == expect, verdict=pr["verdict"], expect=expect)


def fx_reverse_probe(tmp):
    print("fixture F: reverse sweep adds witnesses; a probe-only case (no competitor); the sensitivity table", flush=True)
    case = make_toy("merge_rev", [(K4, (1.75, 1.75, 1.25, 0.25)), (K4, (1.0, 1.0, 1.25, 0.75))], 1.25, [-0.5, -0.25], 2.275, 1.85,
                    plan_over=dict(reverse=True))
    r = run("merge_rev", os.path.join(tmp, "rev"), case=case)
    wn = set(r["q2"]["witnesses"])
    check("reverse_endpoints_are_witnesses", {"rev@0", "rev@0.5", "rev@1"} <= wn and "truth" in wn and "E_endpoint" in wn, witnesses=sorted(wn))
    check("reverse_polish_reported_as_nf_truth", "nf_truth" in r["q1"], q1=list(r["q1"]))
    # probe only: no competitor, no noisy refit anywhere
    base = make_toy("probe", [(K4, (0.0, 1.0, 0.0, 0.0))], 0.5, [0.2], 1.3, 0.7,
                    plan_over=dict(cont=False, refine=False, reverse=False, probe=True, profile=False, lams=[]))
    del base.given["competitor"]
    rp = run("probe", os.path.join(tmp, "probe"), case=base)
    files = sorted(f for f in os.listdir(os.path.join(tmp, "probe", "probe")) if f.endswith(".jsonl"))
    check("probe_headline_and_no_noisy_fit", rp["headline"] == "no near-zero-residual alias candidate found" and files == ["polish-nf_truth.jsonl", "reverse.jsonl"]
          and all(json.loads(x)["lam"] == 0.0 for x in open(os.path.join(tmp, "probe", "probe", "reverse.jsonl"))), files=files)
    tab2 = AT.sensitivity_table([(toy_case("alias"), os.path.join(tmp, "alias"))])
    cnt = [int(x) for x in tab2.splitlines()[4].split("|")[2:-1]]
    check("sensitivity_counts_the_alias_at_loose_thresholds", cnt[0] >= 1 and "excluded as invalid: 0" in tab2, row=cnt)


def fx_safeguards(tmp):
    print("fixture G: the exact-SSE gate, missing and invalid records, an infeasible profile, one coordinator per case", flush=True)
    # (1) float says near-zero residual, the exact SSE does not: no verified candidate
    ex = lambda w, th: w.evaluate(th).L + (1.0 if w.mu == 0.0 else 0.0)  # noqa: E731
    case = make_toy("alias_gate", [(K4, (0.0, 1.0, 0.0, 0.0))], 0.5, [0.2], 1.3, 0.7, exact=ex)
    r = run("alias_gate", os.path.join(tmp, "gate"), case=case)
    check("exact_sse_gate_blocks_the_candidate", r["verified_candidates"] == [] and "exact SSE above the bound" in r["q1"]["comp"]["cls"]
          and r["headline"] != "near-zero-residual alias candidate", cls=r["q1"]["comp"]["cls"], headline=r["headline"])
    # (2) a deleted required record, then a record with another mu
    d = os.path.join(tmp, "alias")
    os.rename(os.path.join(d, "polish-comp.jsonl"), os.path.join(d, "polish-comp.bak"))
    rm = AT.assemble_case(toy_case("alias"), d)
    check("missing_required_record_gives_unresolved", rm["headline"] == "numerically unresolved" and any("missing required" in p for p in rm["problems"]),
          headline=rm["headline"])
    os.rename(os.path.join(d, "polish-comp.bak"), os.path.join(d, "polish-comp.jsonl"))
    lines = [json.loads(x) for x in open(os.path.join(d, "polish-comp.jsonl"))]
    lines[0]["mu"] = 1e-3
    open(os.path.join(d, "polish-comp.jsonl"), "w").write("\n".join(json.dumps(x) for x in lines) + "\n")
    ri = AT.assemble_case(toy_case("alias"), d)
    check("record_with_another_mu_is_refused", ri["headline"] == "numerically unresolved" and ri["verified_candidates"] == [], problems=ri["problems"][:2])
    # (3) a profile whose solver returns infeasible points
    case = make_toy("subopt_badprof", [(K4, (0.25, 1.0, 1.5, 2.0)), (K4, (1.0, 0.5, 1.25, 0.75))], 0.5, [0.0, 0.5], 1.462, 0.192)
    case.profile_solve = lambda w, s0, C, f, tol: (np.array([float(f[0]) + 0.4]), "optimal")
    rb = run("subopt_badprof", os.path.join(tmp, "badprof"), case=case)
    check("infeasible_profile_gives_unresolved", rb["headline"] == "numerically unresolved" and any("profile" in p for p in rb["problems"]),
          headline=rb["headline"])
    # (4) one coordinator per case
    import fcntl
    os.makedirs(os.path.join(tmp, "lockdir", "alias"), exist_ok=True)
    fh = open(os.path.join(tmp, "lockdir", "alias", "run.lock"), "w")
    fcntl.flock(fh, fcntl.LOCK_EX)
    try:
        AT.run_case(("toy", "alias"), os.path.join(tmp, "lockdir"), 1)
        locked = False
    except SystemExit:
        locked = True
    check("second_coordinator_refused", locked)
    # (5) an interrupted final line is ignored, an interrupted middle line is fatal
    path = os.path.join(tmp, "trunc.jsonl")
    open(path, "w").write(json.dumps({"key": "a"}) + "\n" + '{"key": "b", "x"')
    check("truncated_last_line_ignored", list(AT.Store(path).all()) == ["a"])
    AT.Store(path).put({"key": "c"})
    AT.Store(path).put({"key": "d"})
    check("append_after_truncated_tail_repairs_it", list(AT.Store(path).all()) == ["a", "c", "d"])
    # (6) tampered records: each must stop the verified alias
    def tamper(fn):
        dd = os.path.join(tmp, "tamper")
        shutil.rmtree(dd, ignore_errors=True)
        shutil.copytree(os.path.join(tmp, "alias_clean"), dd)
        pp = os.path.join(dd, "polish-comp.jsonl")
        rows = [json.loads(x) for x in open(pp)]
        fn(rows[0])
        open(pp, "w").write("\n".join(json.dumps(x) for x in rows) + "\n")
        return AT.assemble_case(toy_case("alias"), dd)
    shutil.rmtree(os.path.join(tmp, "alias_clean"), ignore_errors=True)
    run("alias", os.path.join(tmp, "alias_clean_parent"))
    shutil.copytree(os.path.join(tmp, "alias_clean_parent", "alias"), os.path.join(tmp, "alias_clean"))
    for nm, fn in (("empty_theta", lambda r: r.update(theta=[])), ("exact_loss_dropped_sse_kept", lambda r: r.update(Lx=None)),
                   ("loss_sse_inconsistent", lambda r: r.update(L=r["L"] + 1.0)), ("other_inputs", lambda r: r.update(inputs="x"))):
        rt = tamper(fn)
        check(f"tamper_{nm}_refused", rt["verified_candidates"] == [] and rt["headline"] == "numerically unresolved", problems=rt["problems"][:1])
    # (7) a missing refined competitor point, a tampered profile, a diagnostic that raises, changed inputs in a reused directory
    dm = os.path.join(tmp, "merge")
    pc = os.path.join(dm, "cont-comp.jsonl")
    rows = [json.loads(x) for x in open(pc)]
    gone = next(r for r in rows if r["lam"] not in AT.GRID_LAMS)
    open(pc, "w").write("\n".join(json.dumps(x) for x in rows if x["key"] != gone["key"]) + "\n")
    rg = AT.assemble_case(toy_case("merge"), dm)
    check("missing_refined_competitor_point_refused", rg["headline"] == "numerically unresolved" and any("missing required" in x for x in rg["problems"]),
          lam=gone["lam"])
    dp = os.path.join(tmp, "suboptimal")
    pp = os.path.join(dp, "profile.jsonl")
    rows = [json.loads(x) for x in open(pp)]
    rows[3]["starts"][rows[3]["best_start"]]["theta"] = [999.0]
    open(pp, "w").write("\n".join(json.dumps(x) for x in rows) + "\n")
    rpf = AT.assemble_case(toy_case("suboptimal"), dp)
    check("tampered_profile_refused", rpf["headline"] == "numerically unresolved" and any("profile" in x for x in rpf["problems"]), problems=rpf["problems"][:1])
    case = make_toy("alias_diag", [(K4, (0.0, 1.0, 0.0, 0.0))], 0.5, [0.2], 1.3, 0.7)
    case.diag = lambda w, th: (_ for _ in ()).throw(ArithmeticError("diag"))
    rd = run("alias_diag", os.path.join(tmp, "diag"), case=case)
    check("diagnostic_exception_is_a_validity_problem", rd["headline"] == "numerically unresolved", headline=rd["headline"])
    c2 = make_toy("alias", [(K4, (0.0, 1.0, 0.0, 0.0))], 0.5, [0.2], 0.55, 0.7)
    try:
        run("alias", os.path.join(tmp, "alias_clean_parent"), case=c2)
        reused = False
    except SystemExit:
        reused = True
    check("changed_inputs_in_a_reused_directory_refused", reused)
    # Counterexamples for the continuation and classification logic
    ca = toy_case("alias")
    dnew = os.path.join(tmp, "n42")
    shutil.copytree(os.path.join(tmp, "alias_clean"), dnew)
    c42 = make_toy("alias", [(K4, (0.0, 1.0, 0.0, 0.0))], 0.5, [4.2], 1.3, 0.7)
    check("other_noise_gives_another_inputs_id", AT.inputs_id(c42) != AT.inputs_id(ca))
    def edit(dirname, fname, fn):
        pth = os.path.join(dirname, fname)
        rows_ = [json.loads(x) for x in open(pth)]
        fn(rows_)
        open(pth, "w").write("\n".join(json.dumps(x) for x in rows_) + "\n")
    d1 = os.path.join(tmp, "t1")
    shutil.copytree(os.path.join(tmp, "alias_clean"), d1)
    edit(d1, "polish-comp.jsonl", lambda rs: rs[0].update(err_id_rel=0.0))
    r1 = AT.assemble_case(toy_case("alias"), d1)
    check("wrong_recovery_error_refused", r1["headline"] == "numerically unresolved" and any("recovery error" in x for x in r1["problems"]))
    d2 = os.path.join(tmp, "t2")
    shutil.copytree(os.path.join(tmp, "alias_clean"), d2)
    edit(d2, "polish-comp.jsonl", lambda rs: rs[0].update(mu_switch_id=float("nan")))
    r2 = AT.assemble_case(toy_case("alias"), d2)
    check("nan_mu_switch_refused", r2["headline"] == "numerically unresolved")
    d3 = os.path.join(tmp, "t3")
    shutil.copytree(os.path.join(tmp, "alias_clean"), d3)
    shutil.copy(os.path.join(d3, "polish-comp.jsonl"), os.path.join(d3, "polish-decoy.jsonl"))
    r3 = AT.assemble_case(toy_case("alias"), d3)
    check("record_in_unexpected_file_refused", any("unexpected file" in x for x in r3["problems"]) or any("decoy" in x for x in r3["problems"]))
    d4 = os.path.join(tmp, "t4")
    shutil.copytree(os.path.join(tmp, "alias_clean"), d4)
    edit(d4, "cont-truth.jsonl", lambda rs: [x.update(theta=[0.5000001]) for x in rs if x["lam"] == 0.0])
    r4 = AT.assemble_case(toy_case("alias"), d4)
    check("stale_polish_or_witness_refused", r4["headline"] == "numerically unresolved", problems=r4["problems"][:2])
    # refinement point deleted from BOTH branches: the persisted request still requires it
    d5 = os.path.join(tmp, "t5")
    shutil.copytree(os.path.join(tmp, "merge"), d5)
    mids = [json.loads(x)["mids"] for x in open(os.path.join(d5, "refine.requests"))][0]
    for fn in ("cont-comp.jsonl", "cont-truth.jsonl"):
        edit(d5, fn, lambda rs: rs.__setitem__(slice(None), [x for x in rs if abs(x["lam"] - mids[0]) > 1e-12]))
    r5 = AT.assemble_case(toy_case("merge"), d5)
    check("refinement_point_deleted_from_both_branches_refused", r5["headline"] == "numerically unresolved"
          and any("missing required" in x for x in r5["problems"]), lam=mids[0])
    # an out-of-domain lambda cannot loop run_case
    d6 = os.path.join(tmp, "t6", "merge")
    shutil.copytree(os.path.join(tmp, "merge"), d6)
    for br in ("comp", "truth"):
        AT.Store(os.path.join(d6, f"cont-{br}.jsonl")).put(AT.point(toy_case("merge"), "cont", br, 2.0, MU, [0.0], label="given"))
    AT._CACHE.pop(("toy", "merge"), None)
    r6 = AT.run_case(("toy", "merge"), os.path.join(tmp, "t6"), 1)
    check("out_of_domain_lambda_refused_and_terminates", r6["headline"] == "numerically unresolved" and any("outside" in x for x in r6["problems"]))
    # a complete final record without its newline survives the next append
    pth = os.path.join(tmp, "nonl.jsonl")
    open(pth, "w").write(json.dumps({"key": "a"}) + "\n" + json.dumps({"key": "b"}))
    AT.Store(pth).put({"key": "c"})
    check("complete_unterminated_record_kept", list(AT.Store(pth).all()) == ["a", "b", "c"])
    # an endpoints-only plan (cases 4 and 7) never refines, even where a flagged interval exists
    ce = make_toy("merge_ends", [(K4, (1.75, 1.75, 1.25, 0.25)), (K4, (1.0, 1.0, 1.25, 0.75))], 1.25, [-0.5, -0.25], 2.275, 1.85,
                  plan_over=dict(lams=[1.0, 0.0], refine=False, profile=False))
    re_ = run("merge_ends", os.path.join(tmp, "ends"), case=ce)
    lams_ = sorted({x["lam"] for x in map(json.loads, open(os.path.join(tmp, "ends", "merge_ends", "cont-comp.jsonl")))})
    check("endpoints_only_plan_never_refines", lams_ == [0.0, 1.0] and not os.path.exists(os.path.join(tmp, "ends", "merge_ends", "refine.requests")),
          lams=lams_)
    # (8) sensitivity: a refused case is not counted (the CLI passes only valid cases; the table itself excludes bad records)
    ts = AT.sensitivity_table([(toy_case("alias"), os.path.join(tmp, "tamper"))])
    check("sensitivity_excludes_invalid_records", "excluded as invalid: 1" in ts, tail=ts.splitlines()[-1])


def main():
    tmp = tempfile.mkdtemp(prefix="alias-fx-")
    try:
        fx_logic()
        fx_toys(tmp)
        fx_resume_validity(tmp)
        fx_exact_none(tmp)
        fx_profile(tmp)
        fx_reverse_probe(tmp)
        fx_safeguards(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    bad = [r for r in RESULTS if not r["ok"]]
    print(f"\n{len(RESULTS) - len(bad)} pass, {len(bad)} fail")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
