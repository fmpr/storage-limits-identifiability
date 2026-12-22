"""Run closed-loop receding-horizon episodes and record the realised actions, inflows and levels.

At each step t = 0, 1, ..., the behaviour policy proposes a plan, the executor solves its QP against
a forecast of the next H inflows, and only the first action is applied to the real network:

    u_t   = plan_fn(t, s_t)                       (latent: never written to the log)
    res_t = execute(inst, s_t, forecast_t, u_t, cfg.executor)
    a_t   = first_action(res_t)
    x_t   = realised inflow at step t
    z     = s_t + B a_t + x_t                     (unclipped next level)
    s_{t+1} = clip(z, 0, storage)                 (overflow spills, a shortfall cannot be drawn)

The executor guarantees its constraints only against its forecast; the realised trajectory can still
leave [0, storage]. Those excursions are logged, not hidden:
    overflow_t  = max(z - storage, 0)    shortfall_t = max(-z, 0)      (both elementwise, per node)

Inflows
-------
* Event-adjusted mean at step t: ``mean_t = inst.inflow_mean * m_t``, where ``m_t`` is elementwise 1 except
  that, for each event with ``start <= t < start + duration``, the entries of ``m_t`` at the event's nodes are
  multiplied by the event's ``multiplier`` (overlapping events multiply).
* Forecast used by the executor at step t: rows ``mean_t, mean_{t+1}, ..., mean_{t+H-1}`` (events are
  scheduled, so the forecast knows them; it does not know the noise).
* Realised inflow: ``x_t = mean_t`` if ``cfg.noise`` is False; otherwise
  ``x_t = max(mean_t + inst.inflow_std * m_t * eps_t, 0)`` with ``eps_t`` standard normal of length n_nodes,
  drawn as ``rng.standard_normal(n_nodes)`` once per executed step from ``rng = np.random.default_rng(seed)``.

Termination
-----------
If the executor returns status "infeasible" at step t, the episode stops: step t is not executed, and
``terminated_at = t``. Otherwise ``terminated_at`` is None and all ``n_steps`` steps run.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from rhplan.executor import ExecutorConfig, _validate_config, execute, first_action
from rhplan.instance import Instance

LOG_FILE = "log.npz"  # observable data only
ORACLE_FILE = "oracle.npz"  # latent plans and executor internals: never needed to read the log


@dataclass(frozen=True)
class EventSpec:
    start: int  # >= 0
    duration: int  # >= 1
    nodes: tuple  # tuple of node indices, non-empty, each in [0, n_nodes)
    multiplier: float  # > 0


@dataclass(frozen=True)
class RolloutConfig:
    n_steps: int  # T >= 1
    executor: ExecutorConfig
    noise: bool = True
    events: tuple = ()  # tuple of EventSpec


@dataclass
class Episode:
    """Executed steps only. With T_eff = number of executed steps (n_steps, or terminated_at if terminated):

    states (T_eff + 1, n_nodes)   s_0 .. s_{T_eff}, clipped realised levels
    actions (T_eff, n_actions)    a_t applied
    inflows (T_eff, n_nodes)      realised x_t
    inflow_means (T_eff, n_nodes) event-adjusted mean_t
    overflow (T_eff, n_nodes)     max(z - storage, 0)
    shortfall (T_eff, n_nodes)    max(-z, 0)
    plans (T_eff, n_blocks, n_regions)   latent plan u_t (ORACLE)
    exec_objective (T_eff,)       executor objective at each executed step (ORACLE)
    n_active (T_eff,)             number of active inequalities in the executor solution (ORACLE)
    terminated_at                 int or None
    seed                          int
    """

    states: np.ndarray
    actions: np.ndarray
    inflows: np.ndarray
    inflow_means: np.ndarray
    overflow: np.ndarray
    shortfall: np.ndarray
    plans: np.ndarray
    exec_objective: np.ndarray
    n_active: np.ndarray
    terminated_at: int | None
    seed: int
    meta: dict = field(default_factory=dict)


def event_multiplier(inst: Instance, t: int, events: tuple) -> np.ndarray:
    """Return m_t, shape (n_nodes,), as defined in the module docstring."""
    n = int(inst.n_nodes)
    t = _as_int("t", t, minimum=0)
    evs = _validate_events(events, n)
    return _multiplier(n, t, evs)


def forecast(inst: Instance, t: int, horizon: int, events: tuple) -> np.ndarray:
    """Return the executor's forecast at step t, shape (horizon, n_nodes): rows mean_t .. mean_{t+horizon-1}."""
    n = int(inst.n_nodes)
    t = _as_int("t", t, minimum=0)
    H = _as_int("horizon", horizon, minimum=1)
    evs = _validate_events(events, n)
    return _forecast(np.asarray(inst.inflow_mean, dtype=float), n, t, H, evs)


def rollout(
    inst: Instance,
    plan_fn: Callable[[int, np.ndarray], np.ndarray],
    cfg: RolloutConfig,
    seed: int = 0,
    s0: np.ndarray | None = None,
) -> Episode:
    """Run one episode from ``s0`` (default ``inst.s0``) as described in the module docstring.

    * ``plan_fn(t, s_t)`` is called exactly once per attempted step, in order t = 0, 1, ..., with a copy of
      the current level; its return value must have shape (n_blocks, n_regions), else raise ValueError.
    * Validate ``cfg`` (n_steps >= 1; every event valid as in ``EventSpec``) and ``s0`` (shape, within
      [0, storage]); raise ValueError otherwise. Do not modify inputs.
    * Deterministic given (inst, plan_fn, cfg, seed, s0). The noise stream depends only on ``seed`` and the
      number of executed steps, as specified.
    * ``n_active`` counts True entries over all inequality keys of the executor's ``active`` dict.
    """
    if not isinstance(cfg, RolloutConfig):
        raise ValueError(f"cfg must be a RolloutConfig, got {type(cfg).__name__}")
    if not callable(plan_fn):
        raise ValueError("plan_fn must be callable")
    n, R, m = int(inst.n_nodes), int(inst.n_regions), int(inst.n_actions)
    T = _as_int("cfg.n_steps", cfg.n_steps, minimum=1)
    _validate_config(cfg.executor)  # raises ValueError on a bad executor config
    ecfg = cfg.executor
    H, n_blocks = int(ecfg.horizon), int(ecfg.n_blocks)
    if not isinstance(cfg.noise, (bool, np.bool_)):
        raise ValueError(f"cfg.noise must be a bool, got {cfg.noise!r}")
    noise = bool(cfg.noise)
    evs = _validate_events(cfg.events, n)
    seed_i = _as_int("seed", seed)

    storage = np.array(inst.storage, dtype=float)
    mean = np.array(inst.inflow_mean, dtype=float)
    std = np.array(inst.inflow_std, dtype=float)
    try:
        s = np.array(inst.s0 if s0 is None else s0, dtype=float)  # always a private copy
    except (TypeError, ValueError) as exc:
        raise ValueError("s0 must be a numeric array") from exc
    if s.shape != (n,):
        raise ValueError(f"s0 has shape {s.shape}, expected ({n},)")
    if not np.all(np.isfinite(s)):
        raise ValueError("s0 must be finite")
    if np.any(s < 0.0) or np.any(s > storage):
        raise ValueError("s0 must lie in [0, storage] elementwise")

    rng = np.random.default_rng(seed_i)
    states, actions, inflows, means = [s.copy()], [], [], []
    overflow, shortfall, plans, objs, n_act = [], [], [], [], []
    terminated_at = None

    for t in range(T):
        u_raw = plan_fn(t, s.copy())
        try:
            u = np.array(u_raw, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"plan_fn returned a non-numeric plan at step {t}") from exc
        if u.shape != (n_blocks, R):
            raise ValueError(f"plan_fn returned shape {u.shape} at step {t}, expected ({n_blocks}, {R})")
        if not np.all(np.isfinite(u)):
            raise ValueError(f"plan_fn returned a non-finite plan at step {t}")

        fc = _forecast(mean, n, t, H, evs)
        res = execute(inst, s, fc, u, ecfg)
        if res.status == "infeasible":
            terminated_at = t
            break
        a = first_action(res)

        m_t = _multiplier(n, t, evs)
        mean_t = mean * m_t
        if noise:
            eps = rng.standard_normal(n)
            x = np.maximum(mean_t + std * m_t * eps, 0.0)
        else:
            x = mean_t.copy()

        z = s + np.asarray(inst.B, dtype=float) @ a + x
        s = np.clip(z, 0.0, storage)

        states.append(s.copy())
        actions.append(a)
        inflows.append(x)
        means.append(mean_t)
        overflow.append(np.maximum(z - storage, 0.0))
        shortfall.append(np.maximum(-z, 0.0))
        plans.append(u)
        objs.append(float(res.objective))
        n_act.append(int(sum(int(np.count_nonzero(v)) for k, v in res.active.items() if k != "nu")))

    def stack(rows, shape):
        return np.array(rows, dtype=float).reshape((len(rows),) + shape)

    return Episode(
        states=stack(states, (n,)),
        actions=stack(actions, (m,)),
        inflows=stack(inflows, (n,)),
        inflow_means=stack(means, (n,)),
        overflow=stack(overflow, (n,)),
        shortfall=stack(shortfall, (n,)),
        plans=stack(plans, (n_blocks, R)),
        exec_objective=np.array(objs, dtype=float),
        n_active=np.array(n_act, dtype=np.int64),
        terminated_at=terminated_at,
        seed=seed_i,
    )


_LOG_KEYS = ("states", "actions", "inflows", "inflow_means", "overflow", "shortfall", "terminated_at", "seed")
_ORACLE_KEYS = ("plans", "exec_objective", "n_active")


def save_episode(ep: Episode, directory: str | Path) -> None:
    """Write ``LOG_FILE`` and ``ORACLE_FILE`` into ``directory`` (created if missing).

    LOG_FILE holds exactly the keys: states, actions, inflows, inflow_means, overflow, shortfall,
    terminated_at (int, -1 for None), seed. ORACLE_FILE holds exactly: plans, exec_objective, n_active.
    No plan information may appear in LOG_FILE.
    """
    if not isinstance(ep, Episode):
        raise ValueError(f"ep must be an Episode, got {type(ep).__name__}")
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    term = -1 if ep.terminated_at is None else int(ep.terminated_at)
    log = {
        "states": np.asarray(ep.states, dtype=float),
        "actions": np.asarray(ep.actions, dtype=float),
        "inflows": np.asarray(ep.inflows, dtype=float),
        "inflow_means": np.asarray(ep.inflow_means, dtype=float),
        "overflow": np.asarray(ep.overflow, dtype=float),
        "shortfall": np.asarray(ep.shortfall, dtype=float),
        "terminated_at": np.array(term, dtype=np.int64),
        "seed": np.array(int(ep.seed), dtype=np.int64),
    }
    oracle = {
        "plans": np.asarray(ep.plans, dtype=float),
        "exec_objective": np.asarray(ep.exec_objective, dtype=float),
        "n_active": np.asarray(ep.n_active, dtype=np.int64),
    }
    # Write through file handles so numpy does not append a second ".npz" suffix.
    with open(d / LOG_FILE, "wb") as fh:
        np.savez(fh, **log)
    with open(d / ORACLE_FILE, "wb") as fh:
        np.savez(fh, **oracle)


def load_log(directory: str | Path) -> dict:
    """Read LOG_FILE only and return a dict of numpy arrays with the LOG_FILE keys; ``terminated_at`` is
    returned as an int (or None for -1). Must work when ORACLE_FILE is absent."""
    out = _load_npz(Path(directory) / LOG_FILE, _LOG_KEYS)
    term = int(out["terminated_at"])
    out["terminated_at"] = None if term == -1 else term
    return out


def load_oracle(directory: str | Path) -> dict:
    """Read ORACLE_FILE and return a dict of numpy arrays with its keys."""
    return _load_npz(Path(directory) / ORACLE_FILE, _ORACLE_KEYS)


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def _as_int(name: str, value, minimum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    value = int(value)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_events(events, n_nodes: int) -> tuple:
    """Check every event as in ``EventSpec``; return a tuple of (start, end, node_idx, multiplier)."""
    if isinstance(events, (str, bytes, EventSpec)):
        raise ValueError("events must be a tuple of EventSpec")
    try:
        items = tuple(events)
    except TypeError as exc:
        raise ValueError("events must be a tuple of EventSpec") from exc
    out = []
    for i, ev in enumerate(items):
        if not isinstance(ev, EventSpec):
            raise ValueError(f"events[{i}] must be an EventSpec, got {type(ev).__name__}")
        start = _as_int(f"events[{i}].start", ev.start, minimum=0)
        duration = _as_int(f"events[{i}].duration", ev.duration, minimum=1)
        nodes = ev.nodes
        if isinstance(nodes, (str, bytes)) or not hasattr(nodes, "__len__"):
            raise ValueError(f"events[{i}].nodes must be a tuple of node indices")
        nodes = list(np.asarray(nodes, dtype=object).reshape(-1)) if isinstance(nodes, np.ndarray) else list(nodes)
        if not nodes:
            raise ValueError(f"events[{i}].nodes must be non-empty")
        idx = [_as_int(f"events[{i}].nodes", v) for v in nodes]
        if any(not 0 <= j < n_nodes for j in idx):
            raise ValueError(f"events[{i}].nodes must lie in [0, {n_nodes}), got {idx}")
        mult = ev.multiplier
        if isinstance(mult, (bool, np.bool_)) or not isinstance(mult, numbers.Real):
            raise ValueError(f"events[{i}].multiplier must be a real number, got {mult!r}")
        mult = float(mult)
        if not (np.isfinite(mult) and mult > 0):
            raise ValueError(f"events[{i}].multiplier must be finite and > 0, got {mult}")
        # A node listed twice in one event is scaled once: "the entries at the event's nodes".
        out.append((start, start + duration, np.unique(np.asarray(idx, dtype=np.int64)), mult))
    return tuple(out)


def _multiplier(n_nodes: int, t: int, evs: tuple) -> np.ndarray:
    m = np.ones(n_nodes)
    for start, end, idx, mult in evs:
        if start <= t < end:
            m[idx] *= mult
    return m


def _forecast(mean: np.ndarray, n_nodes: int, t: int, horizon: int, evs: tuple) -> np.ndarray:
    return np.stack([mean * _multiplier(n_nodes, t + k, evs) for k in range(horizon)])


def _load_npz(path: Path, keys: tuple) -> dict:
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in keys if k not in data.files]
        if missing:
            raise ValueError(f"{path.name} is missing keys {missing}")
        return {k: np.array(data[k]) for k in keys}
