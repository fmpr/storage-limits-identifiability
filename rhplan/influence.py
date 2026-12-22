"""Rank component influence by perturbing inputs and re-solving the executor or replaying an episode.

On small instances the module perturbs each component to measure its influence directly.

Components (in the order returned by ``components``)
-------------------------------------------------------------------
  ("state", i)     i = 0..n_nodes-1      the current level s[i]
  ("inflow", i)    i = 0..n_nodes-1      the inflow at node i: every row of x_forecast[:, i] moved by the same
                                         amount (episode outcome: inst.inflow_mean[i] instead, see ``perturb``)
  ("capacity", j)  j = 0..n_actions-1    inst.capacity[j]
  ("storage", i)   i = 0..n_nodes-1      inst.storage[i]
  ("plan", p)      p = 0..d_u-1          entry p of the row-major flattened plan (rhplan.identify.flatten_plan)

Interventions and projection
----------------------------
Each component is a scalar parameter theta (for "inflow", the common shift of its column). An intervention of
nominal size ``size`` > 0 is applied on both sides, theta + size and theta - size, then projected back onto the
valid domain by clipping the moved value:
  state i:     [0, storage[i]]
  inflow i:    every moved entry >= 0, i.e. the shift is clipped below at -min_k x_forecast[k, i]
               (episode: -inflow_mean[i])
  capacity j:  >= 0   (a zero capacity is allowed after an intervention)
  storage i:   >= s[i] (the current level stays within storage; episode: s0[i]); zero is allowed
  plan p:      >= 0
The applied step on each side is |projected value - theta| (step_plus, step_minus; each in [0, size]).
A side is *moving* iff its step >= MIN_STEP_FRAC * size; a non-moving side is not solved and its change is 0.
This is per-parameter domain clipping, not a projection onto horizon feasibility: a moving side may make the
executor horizon infeasible. That is reported separately (see below): its +inf change is a reporting sentinel
and is never averaged with the changes of feasible sides.

Outcomes and changes
--------------------
  "objective":  f = ExecResult.objective;          change = |f' - f|
  "action":     a_0 = the first action;            change = ||(a_0' - a_0)[mask]||_2  (mask default: all True)
  "episode":    KPI of a closed-loop rollout under a constant plan (plan_fn returns the plan at every
                step). With the base plan's first block r = u[0] held FIXED as the evaluation reference for
                every rollout (base and perturbed), T executed steps, and Episode fields:
                KPI = (1/T) * [ sum_{t=1..T} ||Phi s_t - r||^2 + sum_{t=0..T-1} 1'(overflow_t + shortfall_t) ]
                with s_t = Episode.states[t]. Perturbed and base rollouts use the same seed (common random
                numbers).
A moving side is *infeasible* if its executor call returns "infeasible" (episode: the rollout terminates early);
it has change = +inf and sets ``infeasible`` for that component.

Aggregation (score) and tie rule
--------------------------------
For each moving, feasible side the normalised change is change * size / step (equal to the raw change when
the side is not clipped). score = mean of the normalised changes over the moving, feasible sides. If there is
no such side: score = +inf if some moving side is infeasible (every admissible intervention breaks
feasibility), else 0.

Ranks (``rank_components``): rank 1 is the most influential. Sort the scores descending (stable, ties in the
input order); walk the sorted list forming groups: a group starts at its first element g, and each following
element joins it iff it is +inf and g is +inf, or both are finite and score_g - score <= TIE_TOL * (1 + S),
where S = max |score| over the finite scores (S = 0 if none). Otherwise it starts a new group. Each member of
a group gets the average of the group's 1-based positions. Grouping is anchored at the group's first element,
so near-ties do not chain. Scores must be >= 0 or +inf; NaN, -inf and negative scores raise ValueError.

Constraint prices (``price_sensitivity``)
-----------------------------------------
The envelope theorem gives df/dtheta for every component from the executor's multipliers and its
Lagrangian, with no re-solve. Here theta is the unclipped QP parameter; for "inflow" it is the common shift of
the whole column x_forecast[:, i]; for "plan" it is one entry of u. Precision checks: on the tested domain
(rho, slack_quad >= 1e-3, instance data O(1)-O(10) from generate_instance, a valid executor certificate),
at points where ``rhplan.identify.identify`` reports status "ok", every entry matches the true derivative of f
to within 1e-6 * (1 + max |entry|). At other points return the same multiplier formula (the derivative may
not exist there).

Score precision checks: scores match an independent implementation of this docstring to within
1e-7 * (1 + max finite |score|) on the tested domain, and to within 1e-9 * (1 + max finite |score|) on the
three fixtures below; tests check ranks only where no score lies within 100 * the applicable tolerance of a
tie boundary (the symmetric-pair separation requirement guarantees this for its pairs).

Validation: ``size`` and ``delta`` must be finite reals (size > 0); indices must be integers in range; a
supplied ``mask`` must be a bool array of shape (n_actions,), and is validated even for "objective", where
its values are then ignored.

Fixtures
--------
Every fixture: the base executor call is "optimal"; instance data O(1)-O(10); rho, slack_quad >= 1e-3.
* ``decoy_fixture``: tracking mode, a ``rollout`` config (noise on) with at least 20 steps and a seed.
  planted = {"decoy": ("inflow", d)}. Required:
    (a) structural separation: node d lies in a weakly connected component of the internal-edge graph that
        contains neither endpoint node of any masked action (an outlet's endpoint is its node), and every
        region containing a node of that component contains only nodes of that component;
    (b) causal irrelevance, at the snapshot and along the trajectory: d's masked "action" score is <= 1e-9 at
        size 0.1, and rollouts as in (c) with seed fixture.seed and inst.inflow_mean[d] moved by +-0.1 give masked
        action series sum(actions[t][mask]) equal to the base series to within 1e-9 at every step;
    (c) statistical correlation, predeclared protocol: for each seed in fixture.seed + (0, 1, 2, 3, 4),
        ``rollout(inst, lambda t, s: u, rollout, seed, s0=s)`` runs to the end and the Pearson correlation
        between the realised inflow series at d and sum(actions[t][mask]) is >= 0.8;
    (d) some other component has a masked "action" score >= 1e-3 at size 0.1.
* ``symmetric_pair_fixture(mode)``: mode "tracking" or "bands". ``mask`` all True. planted =
  {"pairs": ((c1, c2), ...), "node_perm": array (n_nodes,), "action_perm": array (n_actions,),
   "region_perm": array (n_regions,)}: an involutive relabelling sigma that maps the instance and inputs onto
  themselves (B[node_perm][:, action_perm] == B, and capacity, storage, inflow_mean, s, the columns of
  x_forecast, Phi (rows by region_perm, columns by node_perm) and the columns of u are invariant under the
  corresponding permutations) and exchanges c1 and c2 in every pair. At least one ("state", .) pair and one
  ("capacity", .) pair, c1 != c2. Required, for outcomes "objective" and "action" at size 0.1: no side
  infeasible; within each pair the two scores agree to 1e-8 * (1 + S) and are >= 1e-6, and no other score
  lies at a distance in (1e-8, 1e-5] * (1 + S) from either of them (S = max |score|; exact ties with other
  components are allowed), so the pair gets equal ranks robustly.
* ``constraint_only_fixture``: tracking mode. planted = {"constraint": ("capacity", j)}. ``mask`` all True. Required:
    (a) a_0[j] is at capacity with ``multipliers["a_hi"][0, j] >= 1e-3``, and identify(...) reports status
        "ok" with rank_m == 0 (the plan cannot move the action);
    (b) at size 0.01: every ("plan", p) side and both ("capacity", j) sides are feasible and keep the base
        active set (rhplan.identify.same_active_set), so each single-coordinate intervention stays inside the
        base critical region; every ("plan", p) has "action" score <= 1e-9; ("capacity", j) has a finite
        "action" score >= 0.005;
    (c) price_sensitivity of ("capacity", j) is <= -1e-3 (the binding constraint has a price).
"""

from __future__ import annotations

import dataclasses
import math
import numbers
from dataclasses import dataclass

import numpy as np

from rhplan.executor import ExecResult, ExecutorConfig, execute, expand_plan, first_action
from rhplan.instance import Instance
from rhplan.rollout import EventSpec, RolloutConfig, forecast, rollout

KINDS = ("state", "inflow", "capacity", "storage", "plan")
OUTCOMES = ("objective", "action", "episode")
SIZE_DEFAULT = 0.1
TIE_TOL = 1e-7
MIN_STEP_FRAC = 1e-3  # a side moves iff its applied step >= MIN_STEP_FRAC * size


@dataclass
class InfluenceReport:
    outcome: str  # one of OUTCOMES
    components: tuple  # ((kind, index), ...) in the frozen order
    size: float
    step_plus: np.ndarray  # (C,) applied step on the + side, in [0, size]
    step_minus: np.ndarray  # (C,) applied step on the - side (a magnitude), in [0, size]
    change_plus: np.ndarray  # (C,) raw change on the + side; +inf if infeasible; 0.0 if the side does not move
    change_minus: np.ndarray  # (C,) raw change on the - side; same conventions
    infeasible: np.ndarray  # (C,) bool: some moving side was infeasible (episode: terminated early)
    scores: np.ndarray  # (C,) aggregated as in the module docstring
    ranks: np.ndarray  # (C,) rank_components(scores)
    base_value: object  # "objective": float f; "action": the full a_0 (n_actions,); "episode": float base KPI


@dataclass
class Fixture:
    name: str  # "decoy", "symmetric_pair" or "constraint_only"
    inst: Instance
    s: np.ndarray  # (n_nodes,) current level (episode start for the decoy rollout)
    x_forecast: np.ndarray  # (H, n_nodes)
    u: np.ndarray  # (n_blocks, n_regions)
    cfg: ExecutorConfig
    mask: np.ndarray  # (n_actions,) bool, the mask for the "action" outcome
    planted: dict  # see the module docstring
    rollout: RolloutConfig | None  # decoy only; None otherwise
    seed: int  # rollout seed (decoy); 0 otherwise


def components(inst: Instance, cfg: ExecutorConfig) -> tuple:
    """The frozen component tuple for this instance and config (module docstring order)."""
    if not isinstance(cfg, ExecutorConfig):
        raise ValueError(f"cfg must be an ExecutorConfig, got {type(cfg).__name__}")
    n, m, R = int(inst.n_nodes), int(inst.n_actions), int(inst.n_regions)
    d_u = int(cfg.n_blocks) * R
    return _components(n, m, d_u)


def perturb(inst: Instance, s: np.ndarray, x_forecast: np.ndarray | None, u: np.ndarray, component: tuple,
            delta: float) -> tuple:
    """Return (inst2, s2, x2, u2, applied): copies with theta moved by ``delta`` and projected as in the module
    docstring; ``applied`` = projected value - theta (signed). Inputs are not modified; ``inst2`` is a new
    Instance (dataclasses.replace) whenever an instance field changes, else ``inst`` itself.
    If ``x_forecast`` is None (episode use), "inflow" moves inst.inflow_mean[i] and x2 is None.
    Raise ValueError for an unknown kind or an out-of-range index, or if the base point is outside the valid
    domain (s outside [0, storage], a negative inflow, a negative plan entry)."""
    delta = _as_real("delta", delta)
    n, m = int(inst.n_nodes), int(inst.n_actions)
    storage = np.asarray(inst.storage, dtype=float)
    cap = np.asarray(inst.capacity, dtype=float)
    s2 = _float_array("s", s)
    if s2.shape != (n,):
        raise ValueError(f"s has shape {s2.shape}, expected ({n},)")
    u2 = _float_array("u", u)
    if u2.ndim != 2:
        raise ValueError(f"u must have shape (n_blocks, n_regions), got {u2.shape}")
    episode = x_forecast is None
    if episode:
        x2 = None
        inflow = np.asarray(inst.inflow_mean, dtype=float)
    else:
        x2 = _float_array("x_forecast", x_forecast)
        if x2.ndim != 2 or x2.shape[1] != n or x2.shape[0] < 1:
            raise ValueError(f"x_forecast has shape {x2.shape}, expected (H, {n})")
        inflow = x2
    for name, arr in (("s", s2), ("inflow", inflow), ("u", u2)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be finite")
    if np.any(s2 < 0.0) or np.any(s2 > storage):
        raise ValueError("s must lie in [0, storage] elementwise")
    if np.any(inflow < 0.0):
        raise ValueError("inflows must be >= 0")
    if np.any(u2 < 0.0):
        raise ValueError("plan entries must be >= 0")
    if np.any(cap < 0.0):
        raise ValueError("capacities must be >= 0")

    kind, idx = _check_component(component, n, m, u2.size)
    inst2 = inst
    if kind == "state":
        theta = s2[idx]
        new, applied = _move(theta, delta, 0.0, storage[idx])
        s2[idx] = new
    elif kind == "inflow":
        if episode:
            theta = float(inflow[idx])
            new, applied = _move(theta, delta, 0.0, math.inf)
            if new != theta:
                mean = np.array(inflow, dtype=float)
                mean[idx] = new
                inst2 = dataclasses.replace(inst, inflow_mean=_frozen(mean))
        else:
            # theta is the common shift of the column, 0 at the base point
            new, applied = _move(0.0, delta, -float(np.min(inflow[:, idx])), math.inf)
            x2[:, idx] = x2[:, idx] + new
    elif kind == "capacity":
        theta = cap[idx]
        new, applied = _move(theta, delta, 0.0, math.inf)
        if new != theta:
            c2 = np.array(cap, dtype=float)
            c2[idx] = new
            inst2 = dataclasses.replace(inst, capacity=_frozen(c2))
    elif kind == "storage":
        theta = storage[idx]
        new, applied = _move(theta, delta, s2[idx], math.inf)
        if new != theta:
            st2 = np.array(storage, dtype=float)
            st2[idx] = new
            inst2 = dataclasses.replace(inst, storage=_frozen(st2))
    else:  # plan
        flat = u2.reshape(-1)  # view on the private copy
        theta = flat[idx]
        new, applied = _move(theta, delta, 0.0, math.inf)
        flat[idx] = new
    return inst2, s2, x2, u2, applied


def rank_components(scores: np.ndarray) -> np.ndarray:
    """Fractional ranks (float array, same length) with the tie rule of the module docstring. NaN, -inf or
    negative scores raise ValueError; an empty input returns an empty array."""
    sc = _check_scores(scores)
    C = sc.size
    ranks = np.zeros(C, dtype=float)
    if C == 0:
        return ranks
    finite = np.isfinite(sc)
    S = float(np.max(np.abs(sc[finite]))) if np.any(finite) else 0.0
    tol = TIE_TOL * (1.0 + S)
    order = np.argsort(-sc, kind="stable")  # descending; +inf first; ties keep input order
    pos = 0
    while pos < C:
        g = sc[order[pos]]
        end = pos + 1
        while end < C:
            v = sc[order[end]]
            if math.isinf(g) and math.isinf(v):
                joins = True
            elif math.isfinite(g) and math.isfinite(v):
                joins = g - v <= tol
            else:
                joins = False
            if not joins:
                break
            end += 1
        ranks[order[pos:end]] = 0.5 * ((pos + 1) + end)  # mean of 1-based positions pos+1 .. end
        pos = end
    return ranks


def spearman(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Pearson correlation of rank_components(scores_a) and rank_components(scores_b). NaN if either rank
    vector is constant. Raise ValueError if the lengths differ or are < 2."""
    a, b = _check_scores(scores_a), _check_scores(scores_b)
    if a.size != b.size:
        raise ValueError(f"lengths differ: {a.size} and {b.size}")
    if a.size < 2:
        raise ValueError("need at least two scores")
    ra, rb = rank_components(a), rank_components(b)
    if np.all(ra == ra[0]) or np.all(rb == rb[0]):
        return math.nan
    ca, cb = ra - ra.mean(), rb - rb.mean()
    den = math.sqrt(float(np.dot(ca, ca)) * float(np.dot(cb, cb)))
    if den == 0.0:
        return math.nan
    return float(np.clip(np.dot(ca, cb) / den, -1.0, 1.0))


def influence(inst: Instance, s: np.ndarray, x_forecast: np.ndarray, u: np.ndarray, cfg: ExecutorConfig,
              outcome: str = "action", size: float = SIZE_DEFAULT, mask: np.ndarray | None = None) -> InfluenceReport:
    """Exhaustive two-sided perturbation of every component for outcome "objective" or "action" (one executor
    call per side). Raise ValueError if the base executor result is not "optimal", for an unknown outcome
    (including "episode": use ``episode_influence``), for size <= 0, or for a mask of the wrong shape or dtype.
    ``mask`` is ignored for "objective". Deterministic."""
    if not isinstance(outcome, str) or outcome not in ("objective", "action"):
        raise ValueError(f"outcome must be 'objective' or 'action' (use episode_influence for 'episode'), "
                         f"got {outcome!r}")
    size = _check_size(size)
    m = int(inst.n_actions)
    mask = _check_mask(mask, m)
    comps = components(inst, cfg)
    if x_forecast is None:
        raise ValueError("x_forecast is required (use episode_influence for the episode outcome)")
    base = execute(inst, s, x_forecast, u, cfg)
    if base.status != "optimal":
        raise ValueError(f"base executor result is {base.status!r}, not 'optimal'")
    if outcome == "objective":
        base_value = float(base.objective)
    else:
        base_value = first_action(base)

    def solve(inst2, s2, x2, u2):
        res = execute(inst2, s2, x2, u2, cfg)
        if res.status != "optimal":
            return math.inf
        if outcome == "objective":
            return abs(float(res.objective) - base_value)
        d = first_action(res) - base_value
        return float(np.linalg.norm(d[mask]))

    sides = _sweep(comps, size, lambda comp, delta: perturb(inst, s, x_forecast, u, comp, delta), solve)
    return _report(outcome, comps, size, sides, base_value)


def episode_influence(inst: Instance, u: np.ndarray, rcfg: RolloutConfig, seed: int = 0,
                      size: float = SIZE_DEFAULT, s0: np.ndarray | None = None) -> InfluenceReport:
    """As ``influence`` for outcome "episode": one closed-loop rollout per side, common random numbers.
    Components and projection use s = s0 (default inst.s0) and x_forecast = None; "plan" moves an entry of
    the constant plan, while the evaluation reference r stays the base u[0]. Raise ValueError if the base
    rollout terminates early or for size <= 0."""
    size = _check_size(size)
    if not isinstance(rcfg, RolloutConfig):
        raise ValueError(f"rcfg must be a RolloutConfig, got {type(rcfg).__name__}")
    comps = components(inst, rcfg.executor)
    R = int(inst.n_regions)
    u = _float_array("u", u)
    if u.shape != (int(rcfg.executor.n_blocks), R):
        raise ValueError(f"u has shape {u.shape}, expected ({rcfg.executor.n_blocks}, {R})")
    s_base = _float_array("s0", inst.s0 if s0 is None else s0)
    r = np.array(u[0], dtype=float)
    Phi = np.asarray(inst.Phi, dtype=float)

    def run(inst2, s2, u2):
        plan = np.array(u2, dtype=float)
        return rollout(inst2, lambda t, st: plan, rcfg, seed, s0=s2)

    ep = run(inst, s_base, u)
    if ep.terminated_at is not None:
        raise ValueError(f"base rollout terminated early at step {ep.terminated_at}")
    base_value = _episode_kpi(ep, Phi, r)

    def solve(inst2, s2, x2, u2):
        e = run(inst2, s2, u2)
        if e.terminated_at is not None:
            return math.inf
        return abs(_episode_kpi(e, Phi, r) - base_value)

    sides = _sweep(comps, size, lambda comp, delta: perturb(inst, s_base, None, u, comp, delta), solve)
    return _report("episode", comps, size, sides, base_value)


def price_sensitivity(inst: Instance, s: np.ndarray, x_forecast: np.ndarray, u: np.ndarray,
                      cfg: ExecutorConfig) -> np.ndarray:
    """df/dtheta for every component, in ``components`` order, from the multipliers of one executor call
    (envelope theorem on the executor's Lagrangian). Raise ValueError if the result is not "optimal"."""
    res = execute(inst, s, x_forecast, u, cfg)
    if res.status != "optimal":
        raise ValueError(f"executor result is {res.status!r}, not 'optimal'")
    mu = res.multipliers
    H, L, R = int(cfg.horizon), int(cfg.block_len), int(inst.n_regions)
    n_blocks = int(cfg.n_blocks)
    nu = np.asarray(mu["nu"], dtype=float)
    # Lagrangian terms that contain each parameter (module docstring of rhplan.executor):
    #   s_0 enters  -nu[0]' s_0;  x[k] enters  -nu[k]' x[k];  capacity enters  -lam_a_hi[k]' capacity;
    #   storage enters  -lam_s_hi[k]' storage;  target[k] enters f (tracking) or the band rows (bands).
    d_state = -nu[0]
    d_inflow = -np.sum(nu, axis=0)
    d_cap = -np.sum(np.asarray(mu["a_hi"], dtype=float), axis=0)
    d_storage = -np.sum(np.asarray(mu["s_hi"], dtype=float), axis=0)
    if cfg.mode == "tracking":
        target = expand_plan(u, cfg, R)
        Phi = np.asarray(inst.Phi, dtype=float)
        d_target = -2.0 * (np.asarray(res.s, dtype=float) @ Phi.T - target)  # (H, R)
    else:
        d_target = np.asarray(mu["b_lo"], dtype=float) - np.asarray(mu["b_hi"], dtype=float)
    d_plan = np.zeros((n_blocks, R))
    for k in range(H):
        d_plan[k // L] += d_target[k]
    return np.concatenate([d_state, d_inflow, d_cap, d_storage, d_plan.reshape(-1)]).astype(float)


# --------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------


def decoy_fixture() -> Fixture:
    """The decoy fixture (module docstring)."""
    # Two disconnected subsystems sharing only an event schedule (the common cause).
    #   A: node 0 -> node 1 -> outlet at node 1; both A actions are masked.
    #   D: node 2 (the decoy) drains through its own, unmasked outlet; it is alone in region 2.
    # The executor QP separates exactly across A and D (no shared edge, region, or constraint), so d's inflow
    # cannot move a masked action. Scheduled events multiply the inflow at nodes 0 and 2 together; the
    # executor anticipates them (the forecast knows events), so the masked flows rise exactly when the decoy's
    # inflow does, which gives a strong but non-causal correlation.
    edges = np.array([[0, 1]], dtype=np.int64)
    outlets = np.array([1, 2], dtype=np.int64)
    B = np.array([[-1.0, 0.0, 0.0],
                  [1.0, -1.0, 0.0],
                  [0.0, 0.0, -1.0]])
    s0 = np.array([4.0, 4.0, 4.0])
    inst = _make_instance(edges, outlets, B, capacity=[4.0, 5.0, 4.0], storage=[10.0, 10.0, 10.0],
                          region=[0, 1, 2], n_regions=3, inflow_mean=[0.5, 0.2, 0.5],
                          inflow_std=[0.05, 0.02, 0.05], s0=s0)
    cfg = ExecutorConfig(horizon=2, block_len=1, mode="tracking", rho=1e-2)
    events = tuple(EventSpec(start=start, duration=3, nodes=(0, 2), multiplier=4.0) for start in (3, 10, 17))
    rcfg = RolloutConfig(n_steps=24, executor=cfg, noise=True, events=events)
    u = np.full((cfg.n_blocks, 3), 4.0)
    return Fixture(name="decoy", inst=inst, s=s0.copy(), x_forecast=forecast(inst, 0, cfg.horizon, events), u=u,
                   cfg=cfg, mask=np.array([True, True, False]), planted={"decoy": ("inflow", 2)}, rollout=rcfg,
                   seed=7)


def symmetric_pair_fixture(mode: str = "tracking") -> Fixture:
    """The symmetric-pair fixture in the given executor mode (module docstring). ValueError for another mode."""
    if not isinstance(mode, str) or mode not in ("tracking", "bands"):
        raise ValueError(f"mode must be 'tracking' or 'bands', got {mode!r}")
    # Two mirror-image feeders (nodes 0 and 1) drain into a shared sink (node 2) and through their own outlets.
    # sigma swaps nodes 0 <-> 1, edges 0 <-> 1, the feeder outlets (actions 2 <-> 3) and regions 0 <-> 1.
    # The feeder outlets are at capacity (so their capacities matter) while the feeder edges are interior
    # (so the feeder levels move the actions).
    edges = np.array([[0, 2], [1, 2]], dtype=np.int64)
    outlets = np.array([0, 1, 2], dtype=np.int64)
    B = np.array([[-1.0, 0.0, -1.0, 0.0, 0.0],
                  [0.0, -1.0, 0.0, -1.0, 0.0],
                  [1.0, 1.0, 0.0, 0.0, -1.0]])
    s0 = np.array([6.0, 6.0, 4.0])
    inst = _make_instance(edges, outlets, B, capacity=[3.0, 3.0, 0.4, 0.4, 3.0], storage=[10.0, 10.0, 12.0],
                          region=[0, 1, 2], n_regions=3, inflow_mean=[0.6, 0.6, 0.3], inflow_std=[0.0, 0.0, 0.0],
                          s0=s0)
    if mode == "tracking":
        cfg = ExecutorConfig(horizon=2, block_len=1, mode="tracking", rho=0.1)
    else:
        cfg = ExecutorConfig(horizon=2, block_len=1, mode="bands", rho=0.5, band_width=0.2, slack_lin=1.0,
                             slack_quad=0.1)
    u = np.array([[4.0, 4.0, 5.0], [3.0, 3.0, 5.0]])
    x = np.tile(np.asarray(inst.inflow_mean, dtype=float), (cfg.horizon, 1))
    pairs = ((("state", 0), ("state", 1)), (("inflow", 0), ("inflow", 1)), (("capacity", 2), ("capacity", 3)),
             (("plan", 0), ("plan", 1)), (("plan", 3), ("plan", 4)))
    planted = {"pairs": pairs, "node_perm": np.array([1, 0, 2]), "action_perm": np.array([1, 0, 3, 2, 4]),
               "region_perm": np.array([1, 0, 2])}
    return Fixture(name="symmetric_pair", inst=inst, s=s0.copy(), x_forecast=x, u=u, cfg=cfg,
                   mask=np.ones(inst.n_actions, dtype=bool), planted=planted, rollout=None, seed=0)


def constraint_only_fixture() -> Fixture:
    """The constraint-only fixture (module docstring)."""
    # Chain 0 -> 1 -> outlet. The plan asks for node 0 low and node 1 high, so the edge runs at capacity and
    # the outlet is shut, both with large multipliers: every first action sits on a strictly complementary
    # bound, the plan cannot move a_0 (rank_m == 0), and only the edge capacity can.
    edges = np.array([[0, 1]], dtype=np.int64)
    outlets = np.array([1], dtype=np.int64)
    B = np.array([[-1.0, 0.0], [1.0, -1.0]])
    s0 = np.array([3.0, 3.0])
    inst = _make_instance(edges, outlets, B, capacity=[1.0, 2.0], storage=[10.0, 10.0], region=[0, 1],
                          n_regions=2, inflow_mean=[0.5, 0.2], inflow_std=[0.0, 0.0], s0=s0)
    cfg = ExecutorConfig(horizon=2, block_len=1, mode="tracking", rho=1e-2)
    u = np.array([[0.5, 8.0], [0.5, 8.0]])
    x = np.tile(np.asarray(inst.inflow_mean, dtype=float), (cfg.horizon, 1))
    return Fixture(name="constraint_only", inst=inst, s=s0.copy(), x_forecast=x, u=u, cfg=cfg,
                   mask=np.ones(inst.n_actions, dtype=bool), planted={"constraint": ("capacity", 0)}, rollout=None,
                   seed=0)


def _make_instance(edges, outlets, B, capacity, storage, region, n_regions, inflow_mean, inflow_std, s0) -> Instance:
    region = np.asarray(region, dtype=np.int64)
    n = region.size
    Phi = np.zeros((n_regions, n))
    Phi[region, np.arange(n)] = 1.0
    f = lambda v: _frozen(np.array(v, dtype=float))
    return Instance(n_nodes=n, n_regions=int(n_regions), edges=_frozen(np.array(edges, dtype=np.int64)),
                    outlet_nodes=_frozen(np.array(outlets, dtype=np.int64)), B=f(B), capacity=f(capacity),
                    storage=f(storage), region=_frozen(region), Phi=_frozen(Phi), inflow_mean=f(inflow_mean),
                    inflow_std=f(inflow_std), s0=f(s0), capacity_scale=1.0, seed=0)


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def _components(n: int, m: int, d_u: int) -> tuple:
    return (tuple(("state", i) for i in range(n)) + tuple(("inflow", i) for i in range(n))
            + tuple(("capacity", j) for j in range(m)) + tuple(("storage", i) for i in range(n))
            + tuple(("plan", p) for p in range(d_u)))


def _check_component(component, n: int, m: int, d_u: int) -> tuple:
    if not isinstance(component, tuple) or len(component) != 2:
        raise ValueError(f"component must be a (kind, index) tuple, got {component!r}")
    kind, idx = component
    if not isinstance(kind, str) or kind not in KINDS:
        raise ValueError(f"unknown component kind {kind!r}")
    if isinstance(idx, (bool, np.bool_)) or not isinstance(idx, numbers.Integral):
        raise ValueError(f"component index must be an integer, got {idx!r}")
    idx = int(idx)
    count = {"state": n, "inflow": n, "capacity": m, "storage": n, "plan": d_u}[kind]
    if not 0 <= idx < count:
        raise ValueError(f"{kind} index {idx} out of range [0, {count})")
    return kind, idx


def _as_real(name: str, value) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _check_size(size) -> float:
    size = _as_real("size", size)
    if not size > 0:
        raise ValueError(f"size must be > 0, got {size}")
    return size


def _check_mask(mask, m: int) -> np.ndarray:
    if mask is None:
        return np.ones(m, dtype=bool)
    arr = np.asarray(mask)
    if arr.dtype != np.bool_ or arr.shape != (m,):
        raise ValueError(f"mask must be a bool array of shape ({m},), got dtype {arr.dtype} shape {arr.shape}")
    return np.array(arr, dtype=bool, copy=True)


def _check_scores(scores) -> np.ndarray:
    try:
        sc = np.array(scores, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("scores must be a numeric array") from exc
    if sc.ndim == 0 or sc.ndim > 1:
        raise ValueError(f"scores must be a 1-D array, got shape {sc.shape}")
    if np.any(np.isnan(sc)):
        raise ValueError("scores must not be NaN")
    if np.any(sc < 0):  # also catches -inf
        raise ValueError("scores must be >= 0 or +inf")
    return sc


def _float_array(name: str, value) -> np.ndarray:
    try:
        return np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc


def _move(theta: float, delta: float, lo: float, hi: float) -> tuple:
    """Move theta by delta and clip onto [lo, hi]. Returns (new value, applied = new - theta). An unclipped
    move reports applied = delta exactly, so the applied step never exceeds |delta| through rounding."""
    theta = float(theta)
    moved = theta + delta
    if lo <= moved <= hi:
        return moved, float(delta)
    new = float(lo) if moved < lo else float(hi)
    applied = new - theta
    if abs(applied) > abs(delta):  # rounding guard
        applied = math.copysign(abs(delta), applied)
    return new, float(applied)


def _frozen(arr: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(arr)
    arr.setflags(write=False)
    return arr


def _sweep(comps: tuple, size: float, perturb_fn, solve_fn) -> dict:
    """Two-sided interventions on every component; ``solve_fn`` returns the raw change (+inf if infeasible)."""
    C = len(comps)
    out = {k: np.zeros(C) for k in ("step_plus", "step_minus", "change_plus", "change_minus")}
    out["infeasible"] = np.zeros(C, dtype=bool)
    out["scores"] = np.zeros(C)
    min_step = MIN_STEP_FRAC * size
    for c, comp in enumerate(comps):
        normalised, any_infeasible = [], False
        for sign, tag in ((1.0, "plus"), (-1.0, "minus")):
            inst2, s2, x2, u2, applied = perturb_fn(comp, sign * size)
            step = abs(applied)
            out["step_" + tag][c] = step
            if not step >= min_step:
                continue  # non-moving side: not solved, change 0
            change = solve_fn(inst2, s2, x2, u2)
            out["change_" + tag][c] = change
            if math.isinf(change):
                any_infeasible = True
            else:
                normalised.append(change * size / step)
        out["infeasible"][c] = any_infeasible
        if normalised:
            out["scores"][c] = float(np.mean(normalised))
        else:
            out["scores"][c] = math.inf if any_infeasible else 0.0
    return out


def _report(outcome: str, comps: tuple, size: float, sides: dict, base_value) -> InfluenceReport:
    return InfluenceReport(outcome=outcome, components=comps, size=size, step_plus=sides["step_plus"],
                           step_minus=sides["step_minus"], change_plus=sides["change_plus"],
                           change_minus=sides["change_minus"], infeasible=sides["infeasible"],
                           scores=sides["scores"], ranks=rank_components(sides["scores"]), base_value=base_value)


def _episode_kpi(ep, Phi: np.ndarray, r: np.ndarray) -> float:
    T = int(ep.actions.shape[0])
    dev = ep.states[1:] @ Phi.T - r[None, :]
    return float((np.sum(dev * dev) + np.sum(ep.overflow + ep.shortfall)) / T)
