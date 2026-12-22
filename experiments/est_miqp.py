"""Use a Gurobi MIQP to search for points with lower loss than the local plan estimator finds.

Requires gurobipy. The search uses the same loss, parameters and prior as the local estimate it checks.
Each step's executor QP (dynamics condensed in
est_reduce.StepQP) is replaced by its KKT conditions, jointly linear in (theta, y, lam):
    Q y + c0 + Dq E_j theta + C' lam = 0,   C y + sl = d,   lam >= 0,   sl >= 0,   lam_i sl_i = 0 for every row.
Complementarity is exact without multiplier bounds: SOS1(lam_i, sl_i) with PreSOS1BigM = 0 (no internal big-M). LICQ
failure does not break the formulation. A paired-indicator formulation can report OPTIMAL even when it admits a
lower-loss point, as in k0.003/12-4, seed 4, event_response, t = 16, where SOS1 finds the lower-loss point.

Domain: from a validated incumbent loss U, any theta beating it has |theta_i - prior_i| <= sqrt(U / mu); intersected
with theta >= 0 and rounded outward. Settings: FeasibilityTol 1e-9, IntFeasTol 1e-9, OptimalityTol 1e-9, MIPGapAbs =
the verdict tolerance, a time budget (default 300 s), 4 threads; stopped once a better point is found.

Re-check outside Gurobi (on the MIQP's own certificate): primal feasibility, stationarity, multiplier signs and
complementarity; full-horizon actions and levels against `execute`; the loss recomputed through the executor, whose
discrepancy from Gurobi's must be below tol / 10. This validates the incumbent, not Gurobi's lower bound.

Verdicts: "better_point" (a re-checked incumbent with loss below L_loc - tol, tol = 1e-6 (1 + L_loc));
"executor_witness" (an incumbent that fails the re-check but whose loss recomputed through `execute` is below
L_loc - tol, whatever its action match; graded like any estimate); "failed_recheck" (at least one incumbent fails the re-check
and there is neither a better point nor a witness: counted as a numerical failure); "numerical_failure" (an unusable termination, or a bound above a
validated feasible loss); "none_found" (unresolved: it says nothing about optimality and never enters an upper bound).
Gurobi's bound is recorded as a diagnostic and never read as a certificate: at 12 nodes, H' = 10 the KKT relaxation is
too weak to certify. Every incumbent is validated outside Gurobi when it appears (MIPSOL callback); the
search stops early only on a validated better point, and otherwise continues with the remaining time. Theta and L_exec
are saved for every incumbent.
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import nnls

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

from paths import results  # noqa: E402
try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:  # only the mixed-integer search needs Gurobi; reading its records does not
    class _NoGurobi:
        def __getattr__(self, name):
            raise ImportError("the mixed-integer search needs gurobipy and a Gurobi licence")
    gp = GRB = _NoGurobi()

CHECK = dict(primal=1e-8, stationarity=1e-7, sign=1e-9, compl=1e-8, actions=1e-7)
VERDICT_TOL = 1e-6


_ENV = None


def env():
    global _ENV
    if _ENV is None:
        _ENV = gp.Env(params={"OutputFlag": 0})
    return _ENV


def theta_box(prior, mu, U):
    """Every theta with loss below U lies in |theta - prior| <= sqrt(U / mu), intersected with theta >= 0 (outward)."""
    r = math.sqrt(U / mu) if mu > 0 else math.inf
    lb = np.maximum(np.asarray(prior, float) - r, 0.0)
    ub = np.asarray(prior, float) + r
    return np.nextafter(lb, -np.inf).clip(0.0), np.nextafter(ub, np.inf)


class MIQP:
    """The window KKT-MIQP with SOS1 complementarity. steps: list of StepQP. fix_theta: pin theta (fixtures);
    fix_acts: fix complementarity to given masks (active rows: sl = 0; others: lam = 0)."""

    def __init__(self, steps, Es, a_obs, prior, mu, lb=None, ub=None, fix_theta=None, fix_acts=None):
        self.steps, self.Es, self.a_obs = steps, [np.asarray(E, float) for E in Es], [np.asarray(a, float) for a in a_obs]
        self.prior, self.mu = np.asarray(prior, float), float(mu)
        p = self.prior.size
        m = gp.Model(env=env())
        if fix_theta is not None:
            lb = ub = np.asarray(fix_theta, float)
        lb = np.zeros(p) if lb is None else lb
        ub = np.full(p, GRB.INFINITY) if ub is None else np.where(np.isfinite(ub), ub, GRB.INFINITY)
        self.th = m.addMVar(p, lb=lb, ub=ub, name="theta")
        self.y, self.lam, self.sl = [], [], []
        obj = self.mu * ((self.th - self.prior) @ (self.th - self.prior)) if self.mu > 0 else 0.0
        const = 0.0
        for j, (st, E, a) in enumerate(zip(steps, self.Es, self.a_obs)):
            y = m.addMVar(st.n, lb=-GRB.INFINITY, name=f"y{j}")
            lam = m.addMVar(st.mc, lb=0.0, name=f"lam{j}")
            sl = m.addMVar(st.mc, lb=0.0, name=f"sl{j}")
            C = sp.csr_matrix(st.C)
            m.addConstr(C @ y + sl == st.d)
            m.addConstr(sp.csr_matrix(st.Q) @ y + sp.csr_matrix(st.Dq @ E) @ self.th + C.T @ lam == -st.c0)
            if fix_acts is not None:
                act = np.asarray(fix_acts[j], bool)
                sl.ub = np.where(act, 0.0, GRB.INFINITY)
                lam.ub = np.where(act, GRB.INFINITY, 0.0)
            else:
                lv, sv = lam.tolist(), sl.tolist()
                for i in range(st.mc):
                    m.addSOS(GRB.SOS_TYPE1, [lv[i], sv[i]], [1, 2])
            ya = y[: st.m]
            obj = obj + ya @ ya - 2.0 * (a @ ya)
            const += float(a @ a)
            self.y.append(y)
            self.lam.append(lam)
            self.sl.append(sl)
        m.setObjective(obj + const, GRB.MINIMIZE)  # (th - prior)@(th - prior) already carries mu ||prior||^2
        m.Params.FeasibilityTol = 1e-9
        m.Params.IntFeasTol = 1e-9
        m.Params.OptimalityTol = 1e-9
        m.Params.Threads = 4
        m.Params.PreSOS1BigM = 0
        self.model = m

    # ---------------------------------------------------------- MIP start
    def start_from(self, theta, acts):
        """A complete primal, dual and complementarity start at theta with the given masks (y from the masks' affine
        solution, lam_A from NNLS, lam_I = 0). Checked before it is passed. Returns (passed, check dict)."""
        theta = np.asarray(theta, float)
        ys, lams, sls = [], [], []
        for st, E, act in zip(self.steps, self.Es, acts):
            aff = st.affine_full(act)
            if aff is None:
                return False, dict(reason="inconsistent mask")
            r, G = aff
            y = r + G @ (E @ theta)
            g = st.Q @ y + st.c(E @ theta)
            idx = np.flatnonzero(act)
            lam = np.zeros(st.mc)
            if idx.size:
                lam[idx] = nnls(st.C[idx].T, -g, maxiter=50 * idx.size)[0]
            sl = st.d - st.C @ y
            sl[idx] = 0.0
            ys.append(y)
            lams.append(lam)
            sls.append(np.maximum(sl, 0.0))
        chk = self.check(theta, ys, lams, sls)
        if not chk["ok"]:
            return False, chk
        self.set_start(theta, ys, lams, sls)
        return True, chk

    def set_start(self, theta, ys, lams, sls):
        self.th.Start = theta
        for j in range(len(self.steps)):
            self.y[j].Start, self.lam[j].Start, self.sl[j].Start = ys[j], lams[j], sls[j]

    def check(self, theta, ys, lams, sls):
        """The MIQP's own certificate at a point: primal feasibility, stationarity, multiplier signs, complementarity."""
        out = dict(primal=0.0, stationarity=0.0, sign=0.0, compl=0.0)
        for st, E, y, lam, sl in zip(self.steps, self.Es, ys, lams, sls):
            out["primal"] = max(out["primal"], float(np.max(st.C @ y - st.d, initial=0.0)),
                                float(np.max(np.abs(st.C @ y + sl - st.d), initial=0.0)))
            out["stationarity"] = max(out["stationarity"], float(np.max(np.abs(st.Q @ y + st.c(E @ theta) + st.C.T @ lam))))
            out["sign"] = max(out["sign"], float(np.max(-lam, initial=0.0)), float(np.max(-sl, initial=0.0)))
            out["compl"] = max(out["compl"], float(np.max(np.minimum(np.abs(lam), np.abs(sl)), initial=0.0)))
        out["ok"] = all(out[k] <= CHECK[k] for k in ("primal", "stationarity", "sign", "compl"))
        return out

    # ---------------------------------------------------------- solve
    def solve(self, time_limit=300.0, gap_abs=None, L_loc=None, win=None, stop_early=True):
        m = self.model
        m.Params.TimeLimit = time_limit
        if gap_abs is not None:
            m.Params.MIPGapAbs = gap_abs
            m.Params.MIPGap = 0.0  # the relative default could stop before the absolute verdict tolerance
        msgs = []
        trace = []
        incs = []  # every incumbent, validated outside Gurobi when it appears (needs win)
        errs = []
        t0 = time.perf_counter()

        def cb(model, where):
            if where == GRB.Callback.MESSAGE:
                msgs.append(model.cbGet(GRB.Callback.MSG_STRING))
            elif where == GRB.Callback.MIP:
                bst, bnd = model.cbGet(GRB.Callback.MIP_OBJBST), model.cbGet(GRB.Callback.MIP_OBJBND)
                if not (math.isfinite(bnd) and abs(bnd) < 1e30):
                    return
                tt = time.perf_counter() - t0
                if not trace or tt - trace[-1][0] > 5.0:
                    trace.append((round(tt, 1), bnd, bst, model.cbGet(GRB.Callback.MIP_NODCNT)))
            elif where == GRB.Callback.MIPSOL and win is not None and gap_abs is not None:
                th, sol = None, None
                try:  # theta first: it is saved even if a later read fails
                    th = np.asarray(model.cbGetSolution(self.th), float)
                    sol = dict(theta=th, obj=float(model.cbGet(GRB.Callback.MIPSOL_OBJ)),
                               ys=[np.asarray(model.cbGetSolution(v), float) for v in self.y],
                               lams=[np.asarray(model.cbGetSolution(v), float) for v in self.lam],
                               sls=[np.asarray(model.cbGetSolution(v), float) for v in self.sl])
                except Exception as e:
                    errs.append(repr(e))
                if th is not None:  # a partial read still gets its executor loss (_safe_recheck falls back to it)
                    rc = _safe_recheck(win, self, sol if sol is not None else dict(theta=th), gap_abs)
                    incs.append(dict(rc, obj=None if sol is None else sol["obj"], theta=[float(v) for v in th],
                                     t=round(time.perf_counter() - t0, 1)))
                    if stop_early and rc["ok"] and L_loc is not None and L_loc - rc["L_exec"] > gap_abs:
                        model.terminate()  # a validated better point; Gurobi's raw objective never stops the search

        m.Params.OutputFlag = 1
        m.Params.LogToConsole = 0
        m.optimize(cb)
        text = "".join(msgs)
        start = None
        if "Loaded user MIP start" in text or "User MIP start produced solution" in text:
            start = "accepted"
        elif "User MIP start" in text:
            start = "rejected"
        out_msgs = [l.strip() for l in text.splitlines() if "MIP start" in l]
        out = dict(status=int(m.Status), runtime=m.Runtime, nodes=m.NodeCount, sol_count=m.SolCount, start=start,
                   start_msgs=out_msgs, trace=trace, incumbents=incs, callback_errors=errs)
        try:
            out["bound"] = float(m.ObjBound)
        except gp.GurobiError:
            out["bound"] = None
        root = [l for l in text.splitlines() if l.startswith("Root relaxation")]
        out["root"] = root[0] if root else None
        if m.SolCount > 0:
            out["obj"] = float(m.ObjVal)
            out["theta"] = np.asarray(self.th.X, float)
            out["ys"] = [np.asarray(v.X, float) for v in self.y]
            out["lams"] = [np.asarray(v.X, float) for v in self.lam]
            out["sls"] = [np.asarray(v.X, float) for v in self.sl]
        return out


def recheck(win, mq: MIQP, sol, tol):
    """Validate the incumbent outside Gurobi. Returns dict(ok, L_exec, ...)."""
    th = sol["theta"]
    chk = mq.check(th, sol["ys"], sol["lams"], sol["sls"])
    ev = win.evaluate(th)
    dact, dlev = 0.0, 0.0
    for j, st in enumerate(win.steps):
        y = sol["ys"][j]
        h = ev.handles[j]
        a_full = getattr(h, "a", None)
        if a_full is not None:
            dact = max(dact, float(np.max(np.abs(a_full.ravel() - y))))
            if getattr(st.qp, "S", None) is not None:
                dlev = max(dlev, float(np.max(np.abs(h.s.ravel() - (st.qp.S @ y + st.qp.c_s)))))
        else:
            dact = max(dact, float(np.max(np.abs(ev.a0[j] - y[: st.m]))))
    disc = abs(ev.L - sol["obj"])
    ok = chk["ok"] and dact <= CHECK["actions"] and dlev <= CHECK["actions"] and disc < tol / 10.0
    return dict(ok=bool(ok), L_exec=ev.L, cert=chk, d_actions=dact, d_levels=dlev, loss_discrepancy=disc)


def _safe_recheck(win, mq, sol, tol):
    """recheck that never raises: an error is a failed re-check with L_exec = inf, and the theta is kept by the caller."""
    try:
        return recheck(win, mq, sol, tol)
    except Exception as e:
        try:  # the executor loss at theta stands on its own: a certificate error must not hide a witness
            L = float(win.evaluate(sol["theta"]).L)
        except Exception:
            L = math.inf
        return dict(ok=False, L_exec=L, cert=None, d_actions=None, d_levels=None, loss_discrepancy=None,
                    error=repr(e))


def better_point_search(win, theta_loc, time_limit=300.0, start=True, stop_early=True):
    """Look for a validated point below the local estimate's loss. win: est_fit.Window."""
    ev = win.evaluate(theta_loc)
    L_loc = ev.L
    tol = VERDICT_TOL * (1.0 + L_loc)
    lb, ub = theta_box(win.prior, win.mu, L_loc)
    mq = MIQP([st.qp for st in win.steps], win.Es, win.a_obs, win.prior, win.mu, lb=lb, ub=ub)
    out = dict(L_loc=L_loc, tol=tol, box_halfwidth=float(math.sqrt(L_loc / win.mu)) if win.mu > 0 else None)
    if start:
        locs = win.classify(ev)
        acts = [l.act if l.act is not None else a for l, a in zip(locs, ev.acts)]
        passed, chk = mq.start_from(ev.theta, acts)
        out.update(start_passed=passed, start_check={k: v for k, v in chk.items() if k != "ok"})
    t0 = time.perf_counter()
    sol = mq.solve(time_limit=time_limit, gap_abs=tol, L_loc=L_loc, win=win, stop_early=stop_early)
    out.update({k: sol[k] for k in ("status", "runtime", "nodes", "sol_count", "start", "start_msgs", "bound", "root",
                                     "trace", "callback_errors")})
    incs = list(sol["incumbents"])
    if sol["sol_count"] > 0:  # the final solution is always re-checked, even if the callback saw it (no approximate dedupe)
        rc = _safe_recheck(win, mq, sol, tol)
        incs.append(dict(rc, obj=sol["obj"], theta=[float(v) for v in sol["theta"]], t=None, final=True))
    out["n_incumbents"] = len(incs)
    out["n_failed_recheck"] = sum(1 for i in incs if not i["ok"])
    out["incumbents"] = [{k: v for k, v in i.items() if k != "cert"} for i in incs]
    best = min(incs, key=lambda i: i["L_exec"]) if incs else None  # lowest executor loss, validated or not
    valid = [i for i in incs if i["ok"]]
    L_valid = min((i["L_exec"] for i in valid), default=None)
    if best is not None:
        out["incumbent"] = dict(best)
    U = L_loc if L_valid is None else min(L_loc, L_valid)
    B = sol["bound"]
    out.update(U=U, B_diagnostic=B, improvement=L_loc - U, L_valid=L_valid)
    ok_status = sol["status"] in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.INTERRUPTED, GRB.NODE_LIMIT, GRB.SOLUTION_LIMIT)
    bound_bad = B is not None and math.isfinite(B) and B > U + tol  # a bound above a validated feasible loss
    out["verdict"] = verdict_v14(L_loc, tol, None if best is None else best["L_exec"], L_valid,
                                 out["n_failed_recheck"], ok_status, bound_bad)
    if out["verdict"] == "none_found" and out["callback_errors"]:
        out["verdict"] = "numerical_failure"  # an incumbent that could not be read is unresolved, not "none found"
    out["numerical_failure"] = out["verdict"] in ("failed_recheck", "numerical_failure")
    theta_c, cand = None, None
    if out["verdict"] == "better_point":
        cand = min(valid, key=lambda i: i["L_exec"])
    elif out["verdict"] == "executor_witness":
        cand = best
    if cand is not None:
        theta_c = cand["theta"]
        out["L_cand"] = cand["L_exec"]  # improvement, grades and distance all describe this one point
    out["theta_cand"] = theta_c
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


def verdict_v14(L_loc, tol, L_best, L_valid, n_failed, ok_status=True, bound_bad=False):
    """Classify the search outcome. L_best: lowest executor loss over all incumbents (None if none); L_valid: lowest over the
    validated ones (None if none); n_failed: incumbents that failed the re-check (any failure, even beside a valid one,
    makes a non-detecting window a failed_recheck)."""
    if L_valid is not None and L_loc - L_valid > tol:
        return "better_point"
    if L_best is not None and L_loc - L_best > tol:
        return "executor_witness"
    if n_failed > 0:
        return "failed_recheck"
    if not ok_status or bound_bad:
        return "numerical_failure"
    return "none_found"


def verdict_of_record(r):
    """Read or derive the verdict of a stored record, including records with a single saved incumbent and its L_exec."""
    if r.get("verdict") in ("executor_witness", "failed_recheck") or "n_incumbents" in r:
        return r["verdict"]
    inc = r.get("incumbent")
    if r["verdict"] == "better_point":
        return "better_point"
    if inc is not None:
        if r["L_loc"] - inc["L_exec"] > r["tol"]:
            return "executor_witness"
        if not inc["ok"]:
            return "failed_recheck"
    return "numerical_failure" if r["verdict"] == "numerical_failure" else "none_found"


def nominal_ok(inst, cfg, s, x, u):
    """True if execute() solves the nominal QP without its relaxed-bound fallback (the MIQP is exact only there)."""
    from rhplan.executor import _build_qp, _solve_ipm, _validate_config, expand_plan
    p = _validate_config(cfg)
    u = np.asarray(u, float).reshape(cfg.n_blocks, inst.n_regions)
    qp = _build_qp(inst, np.asarray(s, float), np.asarray(x, float), expand_plan(u, cfg, inst.n_regions), p)
    z, _ = _solve_ipm(qp)
    return z is not None


# ------------------------------------------------------------------ timing pilot

def _pilot_windows(per_cell=3, root=20261026):
    """3 windows per cell (12/4, 12/6 x kappa 0, 3e-3), drawn at random from the complete grid windows; seed recorded."""
    import est_grade as G
    out = []
    for ci, cell in enumerate(G.CELLS):
        rng = np.random.default_rng([root, ci])
        cand = G.eligible(cell)
        order = rng.permutation(len(cand))
        out += [(cell, *cand[k], [root, ci]) for k in order[:per_cell]]
    return out


def _pilot_task(task):
    import est_grade as G
    from est_fit import Window, fit
    cell, seed, fam, t, sel_seed, s, time_limit = task
    inst, cfg, sched, ep, xs, noise = G.episode(seed, fam, cell)
    w = G.setup_window(inst, cfg, sched, ep, xs, t)
    base = dict(cell=cell, seed=seed, family=fam, t=t, s=s, selection_seed=sel_seed, complete=w["complete"])
    if not w["complete"]:
        return [dict(base, skipped="incomplete")]
    nominal = all(nominal_ok(inst, cfg, ep.states[t + j], xs[t + j], w["Es"][j] @ w["theta_true"]) for j in range(G.HP))
    if not nominal:
        return [dict(base, skipped="relaxed_fallback")]
    sigma = s * float(np.median(inst.capacity))
    a_obs = [ep.actions[t + j] + sigma * noise[t + j] for j in range(G.HP)]
    pri = G.arm_priors(seed, fam, t, G.HP, w["cols"], int(inst.n_regions), w["theta_true"], w["persistence"])
    prior, starts = pri["truth_free"]
    win = Window(w["steps"], w["Es"], a_obs, prior, G.MU)
    t0 = time.perf_counter()
    fits = [fit(win, th) for th in starts]
    best = min(fits, key=lambda f: f.L)
    base.update(L_loc_fit=best.L, label=best.label, fit_seconds=round(time.perf_counter() - t0, 1),
                starts_close=int(sum(f.L - best.L <= 1e-6 * (1 + best.L) for f in fits)), d_ex=w["d_ex"])
    ref = float(np.median(np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)))
    base["loc_grade"] = G.grade(w, best.theta, sigma, ref)
    out = better_point_search(win, best.theta, time_limit=time_limit)
    if out.get("theta_cand") is not None:
        out["cand_grade"] = G.grade(w, np.array(out["theta_cand"]), sigma, ref)
        dc = w["E0"] @ (best.theta - np.array(out["theta_cand"]))
        out["D2"] = float(dc @ w["F"] @ dc / sigma ** 2) if sigma > 0 else None
    return [dict(base, **out)]


# ------------------------------------------------------------------ grid mode
# Checks the grid's own truth-free estimates: the best start's theta_hat is read from fits.jsonl and re-evaluated on the
# same build (fingerprint checked, loss compared with the stored L_hat), so no refit. Strata: cell x s x start agreement
# ("agree": at least one other start within 1e-6 (1 + L) of the best; "disagree": none). Random order inside each
# stratum (seed recorded); the first `per_stratum` windows that pass nominal_ok are searched, the rest are spares.

def _grid_strata(grid, root=20261109):
    import json
    import est_grade as G
    strata = {}
    for ci, cell in enumerate(G.CELLS):
        for line in open(os.path.join(grid, cell.replace("/", "_"), "fits.jsonl")):
            r = json.loads(line)
            if r.get("fingerprint") != G.FINGERPRINT:
                raise SystemExit(f"fingerprint {r.get('fingerprint')} != build {G.FINGERPRINT}: estimates not reproducible")
            if not r.get("complete") or "arms" not in r:
                continue
            a = r["arms"]["truth_free"]
            n_close = int(sum(x["close"] for x in a["agree"]))
            key = (cell, float(r["s"]), "agree" if n_close >= 2 else "disagree")
            strata.setdefault(key, []).append(dict(cell=cell, seed=r["seed"], family=r["family"], t=r["t"], s=float(r["s"]),
                                                   L_hat=a["L_hat"], label=a["label"], starts_close=n_close,
                                                   theta=a["starts"][a["best"]]["theta"], est_grade=a["est"]))
    out = {}
    for key, lst in sorted(strata.items()):
        ci = list(G.CELLS).index(key[0])
        si = list(G.S_LEVELS).index(key[1])
        sel = [root, ci, si, 0 if key[2] == "agree" else 1]
        lst = sorted(lst, key=lambda d: (d["seed"], d["family"], d["t"]))
        order = np.random.default_rng(sel).permutation(len(lst))
        out[key] = dict(eligible=len(lst), selection_seed=sel,
                        order=[dict(lst[k], selection_seed=sel) for k in order])
    return out


def _grid_task(task):
    import est_grade as G
    from est_fit import Window
    key, cands, need, time_limit = task
    rows = []
    for c in cands:
        if need <= 0:
            break
        inst, cfg, sched, ep, xs, noise = G.episode(c["seed"], c["family"], c["cell"])
        w = G.setup_window(inst, cfg, sched, ep, xs, c["t"])
        base = {k: v for k, v in c.items() if k not in ("theta",)}
        base.update(stratum=key[2], d_ex=w.get("d_ex"))  # base carries selection_seed from the candidate
        if not all(nominal_ok(inst, cfg, ep.states[c["t"] + j], xs[c["t"] + j], w["Es"][j] @ w["theta_true"])
                   for j in range(G.HP)):
            rows.append(dict(base, skipped="relaxed_fallback"))
            continue
        sigma = c["s"] * float(np.median(inst.capacity))
        a_obs = [ep.actions[c["t"] + j] + sigma * noise[c["t"] + j] for j in range(G.HP)]
        pri = G.arm_priors(c["seed"], c["family"], c["t"], G.HP, w["cols"], int(inst.n_regions), w["theta_true"],
                           w["persistence"])
        win = Window(w["steps"], w["Es"], a_obs, pri["truth_free"][0], G.MU)
        th = np.asarray(c["theta"], float)
        ref = float(np.median(np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)))
        out = better_point_search(win, th, time_limit=time_limit)
        out["L_reeval_diff"] = out["L_loc"] - c["L_hat"]
        out["loc_grade"] = G.grade(w, th, sigma, ref)
        if out.get("theta_cand") is not None:
            tc = np.array(out["theta_cand"])
            out["cand_grade"] = G.grade(w, tc, sigma, ref)
            out["D"] = G.distance(w, th - tc, sigma, ref)  # SE units (s > 0) or reference units (s = 0)
        rows.append(dict(base, **out))
        need -= 1
    return key, rows


def _load_records(paths):
    """Records from one or more jsonl files, in order; a later record for the same window replaces an earlier one
    (so a rerun file overrides the original)."""
    import json
    by = {}
    for path in paths:
        for x in open(path):
            r = json.loads(x)
            by[(r["cell"], float(r["s"]), r["seed"], r["family"], r["t"])] = r
    return list(by.values())


def _manifest(path):
    """{(cell, s, stratum): eligible} from a -strata.json manifest (values are integers or dictionaries with the seed)."""
    import json
    man = json.loads(open(path).read())
    if "strata" in man:
        man = man["strata"]
    return {(k.split("|")[0], float(k.split("|")[1]), k.split("|")[2]): (v["eligible"] if isinstance(v, dict) else v)
            for k, v in man.items()}


VERDICTS = ("better_point", "executor_witness", "failed_recheck", "numerical_failure", "none_found")


def grid_report(paths, manifest):
    """Markdown summary of grid-mode jsonl(s): per stratum, then eligible-weighted detection and failure shares per
    cell x s and overall. No upper bound is drawn from none_found."""
    rows = _load_records(paths)
    elig = _manifest(manifest)
    done = [dict(r, v14=verdict_of_record(r)) for r in rows if not r.get("skipped")]
    L = ["# Better-point search on the estimator grid (truth-free arm)", "",
         f"{len(done)} window-noise pairs searched, {sum(1 for r in rows if r.get('skipped'))} skipped (relaxed fallback). "
         "SOS1 with a fixed time budget per window. Verdicts: better_point (validated), executor_witness "
         "(incumbent fails the re-check but its executor loss is below L_loc - tol), failed_recheck (an incumbent "
         "fails the re-check and none detects; a numerical failure), numerical_failure (unusable termination or contradicting bound), "
         "none_found (unresolved: says nothing about optimality and is not an upper bound).", "",
         f"Max |L re-evaluated - stored L_hat|: {max((abs(r['L_reeval_diff']) for r in done), default=0):.1e}. "
         f"MIP start accepted: {sum(1 for r in done if r.get('start_passed'))}/{len(done)}.", "",
         "| cell | s | stratum | eligible | searched | better | witness | failed re-check | num. fail | none | "
         "improvement (rel. L, executor loss), median | D (SE or ref units), median | id. err loc -> cand, median |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rate, unsearched = {}, []
    for key in sorted(elig):
        cell, s, st = key
        rs = [r for r in done if (r["cell"], r["s"], r["stratum"]) == key]
        if not rs:
            unsearched.append(key)
            continue
        cnt = {v: sum(r["v14"] == v for r in rs) for v in VERDICTS}
        det = [r for r in rs if r["v14"] in ("better_point", "executor_witness") and r.get("cand_grade")]
        imp = np.median([(r["L_loc"] - r.get("L_cand", r["incumbent"]["L_exec"])) / r["L_loc"] for r in rs
                         if r["v14"] in ("better_point", "executor_witness")] or [float("nan")])
        D = np.median([r["D"] for r in det if r.get("D") is not None] or [float("nan")])
        e0 = np.median([r["loc_grade"]["err_id_rel"] for r in det] or [float("nan")])
        e1 = np.median([r["cand_grade"]["err_id_rel"] for r in det] or [float("nan")])
        L.append(f"| {cell} | {s} | {st} | {elig[key]} | {len(rs)} | {cnt['better_point']} | {cnt['executor_witness']} | "
                 f"{cnt['failed_recheck']} | {cnt['numerical_failure']} | {cnt['none_found']} | "
                 f"{imp:.2g} | {D:.2g} | {e0:.2g} -> {e1:.2g} |")
        rate[key] = (elig[key], (cnt["better_point"] + cnt["executor_witness"]) / len(rs),
                     (cnt["failed_recheck"] + cnt["numerical_failure"]) / len(rs))
    L += ["", "Eligible-weighted shares over strata with a searched window. Detection = better_point + "
          "executor_witness; failure = failed_recheck + numerical_failure. Neither is a bound on how many windows "
          "hold a better point.", "", "| cell | s | detection share | failure share |", "|---|---|---|---|"]
    groups = (sorted({(k[0], k[1]) for k in rate}) + [("all", "all")]) if rate else []
    covered = sum(elig[k] for k in rate)
    L.insert(L.index("| cell | s | detection share | failure share |") - 1,
             f"Coverage: the searched strata hold {covered} of {sum(elig.values())} eligible window-noise pairs"
             + ("" if not unsearched else "; the shares below are conditional on the searched strata, not a "
                "full-population rate") + ".")
    DET = ("better_point", "executor_witness")
    FAIL = ("failed_recheck", "numerical_failure")

    def seed_range(ks, kinds):
        """Eligible-weighted share per seed (strata where that seed has no searched window drop out of its weights),
        reported as [min-max] over seeds."""
        vals = []
        for sd in sorted({r["seed"] for r in done if (r["cell"], r["s"], r["stratum"]) in ks}):
            num = den = 0.0
            for k in ks:
                rs = [r for r in done if (r["cell"], r["s"], r["stratum"]) == k and r["seed"] == sd]
                if rs:
                    num += elig[k] * sum(r["v14"] in kinds for r in rs) / len(rs)
                    den += elig[k]
            vals.append(num / den)
        return f"[{min(vals):.2f}-{max(vals):.2f}]"

    for g in groups:
        ks = [k for k in rate if g == ("all", "all") or (k[0], k[1]) == g]
        W = sum(rate[k][0] for k in ks)
        L.append(f"| {g[0]} | {g[1]} | {sum(rate[k][0] * rate[k][1] for k in ks) / W:.2f} {seed_range(ks, DET)} | "
                 f"{sum(rate[k][0] * rate[k][2] for k in ks) / W:.2f} {seed_range(ks, FAIL)} |")
    L += ["", "Brackets: range over seeds of the per-seed share (few windows per seed and stratum, so wide). The "
          "improvement, D and error medians in the stratum table pool the detected windows; with this few detections "
          "a per-seed range is not meaningful."]
    L += ["", f"Eligible strata with no searched window ({len(unsearched)}; left out of the weights):", ""]
    L += [f"- {c}, s = {s}, {st} (eligible {elig[(c, s, st)]})" for c, s, st in unsearched] or ["- none"]
    L += ["", "Per window:", "", "| cell | s | stratum | seed | family | t | label | L_loc | U | verdict | runtime s | "
          "nodes | bound (diag.) | id. err loc / cand |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(done, key=lambda r: (r["cell"], r["s"], r["stratum"], r["seed"], r["family"], r["t"])):
        ce = r.get("cand_grade", {}).get("err_id_rel")
        B = r.get("B_diagnostic")
        L.append(f"| {r['cell']} | {r['s']} | {r['stratum']} | {r['seed']} | {r['family']} | {r['t']} | {r['label']} | "
                 f"{r['L_loc']:.4g} | {r['U']:.4g} | {r['v14']} | {r['runtime']:.0f} | {r['nodes']:.0f} | "
                 f"{'-' if B is None else f'{B:.3g}'} | {r['loc_grade']['err_id_rel']:.2g} / "
                 f"{'-' if ce is None else f'{ce:.2g}'} |")
    return "\n".join(L) + "\n"


def _source_hash():
    import hashlib
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]


def _check_meta(out, meta):
    """Resume safety: the output's metadata file must exist and match; an output with records but no metadata is refused
    (its records cannot be vouched for). A new output gets its metadata written, after this check."""
    import json
    metap = out.replace(".jsonl", "-meta.json")
    if os.path.exists(metap):
        old = json.load(open(metap))
        bad = {k: (old.get(k), v) for k, v in meta.items() if old.get(k) != v}
        if bad:
            raise SystemExit(f"resume refused, metadata differs from {metap}: {bad}")
    elif os.path.exists(out) and os.path.getsize(out) > 0:
        raise SystemExit(f"resume refused: {out} has records but no {metap}")
    else:
        json.dump(meta, open(metap, "w"), indent=1)


def _make_meta(a):
    import est_grade as G
    return dict(grid=os.path.abspath(a.grid), fingerprint=G.FINGERPRINT, time_budget=a.time,
                per_stratum=a.per_stratum, source_hash=_source_hash(), selection_seed_root=20261109)


def _grid_tasks(strata, seen, per_stratum, time_limit):
    """Tasks for one round. Per cell x s the target is per_stratum windows in each stratum; a stratum with no candidate
    left (everything searched, skipped or excluded by nominal_ok) hands its shortfall to the other stratum."""
    tasks = []
    for (cell, s) in sorted({(k[0], k[1]) for k in strata}):
        st = {x: (cell, s, x) for x in ("agree", "disagree")}
        info = {}
        for x, k in st.items():
            v = strata.get(k)
            got = seen.get(k, set())
            tried = {y[:3] for y in got}
            cands = [] if v is None else [c for c in v["order"] if (c["seed"], c["family"], c["t"]) not in tried]
            info[x] = (k, cands, sum(1 for y in got if not y[3]))
        # target: per_stratum searched windows in each stratum, 2 x per_stratum in all. A stratum short of candidates
        # hands its shortfall to the other, and searches already done count against the group total, so the transfer is
        # not requested again each round.
        total = max(0, 2 * per_stratum - info["agree"][2] - info["disagree"][2])
        need = {x: min(max(0, per_stratum - info[x][2]), total) if info[x][1] else 0 for x in info}
        extra = total - sum(need.values())
        for x in ("disagree", "agree"):
            if extra > 0 and info[x][1]:
                need[x] += extra
                extra = 0
        for x in info:
            k, cands, _ = info[x]
            if need[x] > 0 and cands:
                tasks.append((k, cands, need[x], time_limit))
    return tasks


def _read_seen(path):
    import json
    seen = {}
    if os.path.exists(path):  # windows already searched count, skipped ones are not retried
        for x in open(path):
            r = json.loads(x)
            seen.setdefault((r["cell"], float(r["s"]), r["stratum"]), set()).add(
                (r["seed"], r["family"], r["t"], bool(r.get("skipped"))))
    return seen


def _run_tasks(tasks, procs, out):
    import json
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(procs) as p, open(out, "a") as fh:
        for k, rows in p.imap_unordered(_grid_task, tasks):
            for x in rows:
                fh.write(json.dumps(x, default=float) + "\n")
            fh.flush()
            print(f"{k}: " + ", ".join(x.get("skipped") or f"{x['verdict']} {x['runtime']:.0f}s" for x in rows)
                  + f" ({(time.time() - t0) / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    import argparse
    import json
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--grid", help="grid dir (fits.jsonl per cell): search the grid's truth-free estimates")
    ap.add_argument("--per-stratum", type=int, default=2)
    ap.add_argument("--only", help="cell,s,seed,family,t: search this one grid window and nothing else (needs --grid)")
    ap.add_argument("--report", nargs="+", help="write the markdown report for these grid-mode jsonl files (later "
                    "files override earlier records of the same window) and exit; needs --manifest")
    ap.add_argument("--manifest", help="the -strata.json manifest for --report")
    ap.add_argument("--report-out", help="markdown path for --report")
    ap.add_argument("--time", type=float, default=300.0)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--s", type=float, default=0.01)
    ap.add_argument("--out", default=results("estimator/pilot/miqp.jsonl"))
    a = ap.parse_args()
    if a.report:
        md = grid_report(a.report, a.manifest or a.report[0].replace(".jsonl", "-strata.json"))
        open(a.report_out or a.report[0].replace(".jsonl", ".md"), "w").write(md)
        print(md)
        sys.exit(0)
    if a.grid and a.only:
        import est_grade as G
        cell, s, seed, fam, t = a.only.split(",")
        _check_meta(a.out, _make_meta(a))
        strata = _grid_strata(a.grid)
        hit = [(k, c) for k, v in strata.items() for c in v["order"]
               if (c["cell"], c["s"], str(c["seed"]), c["family"], str(c["t"])) == (cell, float(s), seed, fam, t)]
        if len(hit) != 1:
            raise SystemExit(f"--only {a.only}: {len(hit)} matching grid windows")
        (key, cand), = hit
        key_, rows = _grid_task((key, [cand], 1, a.time))
        with open(a.out, "a") as fh:
            for x in rows:
                fh.write(json.dumps(x, default=float) + "\n")
        print(key_, [x.get("skipped") or x["verdict"] for x in rows])
        sys.exit(0)
    if a.grid:
        import est_grade as G
        strata = _grid_strata(a.grid)
        meta = _make_meta(a)
        _check_meta(a.out, meta)
        man = a.out.replace(".jsonl", "-strata.json")
        json.dump(dict(meta=meta, strata={f"{k[0]}|{k[1]}|{k[2]}": dict(eligible=v["eligible"],
                       selection_seed=v["selection_seed"]) for k, v in strata.items()}), open(man, "w"), indent=1)
        print(f"{len(strata)} strata; {sum(v['eligible'] for v in strata.values())} eligible rows", flush=True)
        while True:  # rounds: a stratum short after nominal exclusions is refilled from the other one
            tasks = _grid_tasks(strata, _read_seen(a.out), a.per_stratum, a.time)
            if not tasks:
                break
            print(f"round: {len(tasks)} tasks", flush=True)
            _run_tasks(tasks, a.procs, a.out)
        sys.exit(0)
    wins = _pilot_windows()
    # keep the first 3 complete windows per cell: completeness is checked inside the task, so run spares as needed
    tasks = [(c, sd, f, t, ss, a.s, a.time) for c, sd, f, t, ss in wins]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    t0 = time.time()
    with Pool(a.procs) as p, open(a.out, "a") as fh:
        for rows in p.imap_unordered(_pilot_task, tasks):
            r = rows[0]
            if r.get("skipped"):
                fh.write(json.dumps(r, default=float) + "\n")
                print(f"{r['cell']} seed {r['seed']} {r['family']} t {r['t']}: {r['skipped']}", flush=True)
                continue
            for x in rows:
                fh.write(json.dumps(x, default=float) + "\n")
            fh.flush()
            print(f"{r['cell']} seed {r['seed']} {r['family']} t {r['t']}: "
                  + ", ".join(f"{x['verdict']} {x['runtime']:.0f}s" for x in rows)
                  + f" ({(time.time() - t0) / 60:.0f} min)", flush=True)
