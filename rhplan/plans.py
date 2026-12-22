"""Generate regional target schedules and turn them into receding-horizon plans.

A behaviour is a *schedule*: region targets over absolute time, ``targets[tau, r]`` for tau = 0..L-1
(shape (L, n_regions)). At step t the receding-horizon plan handed to the executor reads the schedule at
the start of each block:

    plan_at(t)[k, :] = targets[min(t + k * block_len, L - 1), :]      for k = 0..n_blocks-1

so consecutive plans are consistent with one underlying schedule (persistence), and the schedule is held
at its last value past its end. The schedule is the ground truth that plan recovery tries to identify.

Families
--------
* "constant":        targets[tau] = level
* "step":            targets[tau] = before if tau < step_time else after
* "event_response":  targets[tau, r] = base[r] * (1 - depth) if some event e has a node in region r and
                     e.start - lead <= tau < e.start + e.duration; otherwise base[r].
                     (The operator draws a region down ahead of a scheduled inflow event and holds it low
                     through the event.)

All targets are finite and >= 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numbers
from typing import Callable

import numpy as np

from rhplan.executor import ExecutorConfig
from rhplan.instance import Instance
from rhplan.rollout import _validate_events

FAMILIES = ("constant", "step", "event_response")


@dataclass(frozen=True)
class PlanSchedule:
    targets: np.ndarray  # (L, n_regions), float, finite, >= 0; stored read-only (flags.writeable False)
    family: str  # one of FAMILIES
    params: dict = field(default_factory=dict)
    """constant: {"level"}; step: {"before", "after", "step_time"}; event_response: {"base", "lead", "depth"}.
    Array values (level, before, after, base) have shape (n_regions,); step_time and lead are int; depth float."""

    def __post_init__(self):
        if not isinstance(self.family, str) or self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}, got {self.family!r}")
        tg = _as_float_array("targets", self.targets)
        if tg.ndim != 2 or tg.shape[0] < 1 or tg.shape[1] < 1:
            raise ValueError(f"targets must have shape (L, n_regions) with L, n_regions >= 1, got {tg.shape}")
        _check_nonneg_finite("targets", tg)
        object.__setattr__(self, "targets", _frozen(tg))
        if not isinstance(self.params, dict):
            raise ValueError("params must be a dict")

    @property
    def length(self) -> int:
        """L, the number of rows of ``targets``."""
        return int(self.targets.shape[0])

    def plan_at(self, t: int, cfg: ExecutorConfig) -> np.ndarray:
        """Return the plan at step t, shape (cfg.n_blocks, n_regions), by the formula in the module docstring.
        Raise ValueError for t < 0. Return a new array (callers may modify it)."""
        t = _as_int("t", t, minimum=0)
        n_blocks, block_len = _cfg_blocks(cfg)
        L = self.length
        rows = np.minimum(t + np.arange(n_blocks) * block_len, L - 1)
        return np.array(self.targets[rows, :], dtype=float, copy=True)

    def as_plan_fn(self, cfg: ExecutorConfig) -> Callable[[int, np.ndarray], np.ndarray]:
        """Return ``plan_fn(t, s)`` for ``rhplan.rollout.rollout``: ignores ``s`` and returns ``plan_at(t, cfg)``."""
        _cfg_blocks(cfg)  # fail early on an invalid config

        def plan_fn(t: int, s: np.ndarray) -> np.ndarray:
            return self.plan_at(t, cfg)

        return plan_fn


def constant_schedule(level: np.ndarray, length: int) -> PlanSchedule:
    """Family "constant". ``level`` shape (n_regions,), finite, >= 0; ``length`` >= 1. Else ValueError."""
    level = _level_vector("level", level)
    L = _as_int("length", length, minimum=1)
    targets = np.tile(level, (L, 1))
    return PlanSchedule(targets=targets, family="constant", params={"level": _frozen(level)})


def step_schedule(before: np.ndarray, after: np.ndarray, step_time: int, length: int) -> PlanSchedule:
    """Family "step". ``before``/``after`` same shape (n_regions,), finite, >= 0; 0 <= step_time <= length;
    ``length`` >= 1. Else ValueError."""
    before = _level_vector("before", before)
    after = _level_vector("after", after)
    if before.shape != after.shape:
        raise ValueError(f"before and after must have the same shape, got {before.shape} and {after.shape}")
    L = _as_int("length", length, minimum=1)
    st = _as_int("step_time", step_time, minimum=0)
    if st > L:
        raise ValueError(f"step_time must be in [0, length={L}], got {st}")
    targets = np.where((np.arange(L) < st)[:, None], before[None, :], after[None, :])
    return PlanSchedule(targets=targets, family="step",
                        params={"before": _frozen(before), "after": _frozen(after), "step_time": st})


def event_response_schedule(inst: Instance, base: np.ndarray, events: tuple, lead: int, depth: float,
                            length: int) -> PlanSchedule:
    """Family "event_response". ``base`` shape (inst.n_regions,), finite, >= 0; ``events`` a tuple of
    ``rhplan.rollout.EventSpec`` (may be empty: then the schedule equals ``base`` throughout); ``lead`` >= 0;
    0 <= depth < 1; ``length`` >= 1. Region membership comes from ``inst.region``. Else ValueError."""
    R = int(inst.n_regions)
    base = _level_vector("base", base)
    if base.shape != (R,):
        raise ValueError(f"base must have shape ({R},), got {base.shape}")
    evs = _validate_events(events, int(inst.n_nodes))
    lead = _as_int("lead", lead, minimum=0)
    depth = _as_real("depth", depth)
    if not 0.0 <= depth < 1.0:
        raise ValueError(f"depth must be in [0, 1), got {depth}")
    L = _as_int("length", length, minimum=1)
    region = np.asarray(inst.region, dtype=np.int64)
    low = np.zeros((L, R), dtype=bool)
    for start, end, idx, _mult in evs:
        lo, hi = max(start - lead, 0), min(end, L)
        if lo < hi:
            low[lo:hi, np.unique(region[idx])] = True
    targets = np.where(low, base[None, :] * (1.0 - depth), base[None, :])
    return PlanSchedule(targets=targets, family="event_response",
                        params={"base": _frozen(base), "lead": lead, "depth": depth})


def sample_schedule(inst: Instance, family: str, length: int, rng: np.random.Generator,
                    events: tuple = ()) -> PlanSchedule:
    """Draw a random schedule of the given family, using only ``rng`` for randomness.

    Reference level ``ref = inst.Phi @ inst.s0`` (region totals of the initial levels). Draws:
    * every level-type parameter (level, before, after, base) is ``ref * f`` with each factor
      f ~ Uniform[0.5, 1.5] drawn independently per region;
    * step_time ~ integer uniform on [1, length - 1] when length >= 2, else 0;
    * lead ~ integer uniform on [0, 4];  depth ~ Uniform[0.2, 0.8].
    Same ``rng`` state gives the same schedule. Raise ValueError for an unknown family or length < 1.
    """
    if not isinstance(family, str) or family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    L = _as_int("length", length, minimum=1)
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy.random.Generator")
    ref = np.asarray(inst.Phi, dtype=float) @ np.asarray(inst.s0, dtype=float)
    R = ref.shape[0]

    def level() -> np.ndarray:
        return ref * rng.uniform(0.5, 1.5, size=R)

    if family == "constant":
        return constant_schedule(level(), L)
    if family == "step":
        before = level()
        after = level()
        st = int(rng.integers(1, L)) if L >= 2 else 0  # integers' upper bound is exclusive: [1, L-1]
        return step_schedule(before, after, st, L)
    base = level()
    lead = int(rng.integers(0, 5))  # [0, 4]
    depth = float(rng.uniform(0.2, 0.8))
    return event_response_schedule(inst, base, events, lead, depth, L)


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


def _as_real(name: str, value) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _as_float_array(name: str, value) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype == bool or not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise ValueError(f"{name} must be a real numeric array, got dtype {arr.dtype}")
    return np.array(arr, dtype=float, copy=True)


def _check_nonneg_finite(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if np.any(arr < 0):
        raise ValueError(f"{name} must be >= 0")


def _level_vector(name: str, value) -> np.ndarray:
    arr = _as_float_array(name, value)
    if arr.ndim != 1 or arr.shape[0] < 1:
        raise ValueError(f"{name} must have shape (n_regions,) with n_regions >= 1, got {arr.shape}")
    _check_nonneg_finite(name, arr)
    return arr


def _frozen(arr: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(arr)
    arr.setflags(write=False)
    return arr


def _cfg_blocks(cfg: ExecutorConfig) -> tuple:
    if not isinstance(cfg, ExecutorConfig):
        raise ValueError(f"cfg must be an ExecutorConfig, got {type(cfg).__name__}")
    n_blocks = int(cfg.n_blocks)  # validates horizon and block_len
    return n_blocks, int(cfg.block_len)
