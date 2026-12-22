import numpy as np
import pytest

from rhplan.executor import ExecutorConfig
from rhplan.instance import generate_instance
from rhplan.plans import (PlanSchedule, constant_schedule, event_response_schedule, sample_schedule,
                       step_schedule)
from rhplan.rollout import EventSpec, RolloutConfig, rollout

CFG = ExecutorConfig(horizon=5, block_len=2, mode="tracking")  # n_blocks = 3


def test_targets_read_only_and_input_not_aliased():
    lvl = np.array([1.0, 2.0])
    sch = constant_schedule(lvl, 3)
    assert not sch.targets.flags.writeable
    lvl[0] = 99.0
    assert sch.targets[0, 0] == 1.0 and sch.params["level"][0] == 1.0
    assert lvl.flags.writeable


def test_plan_at_new_array_and_errors():
    sch = constant_schedule(np.array([1.0]), 4)
    p = sch.plan_at(0, CFG)
    assert p.shape == (3, 1) and p.flags.writeable
    p[:] = -1
    assert sch.plan_at(0, CFG)[0, 0] == 1.0
    with pytest.raises(ValueError):
        sch.plan_at(-1, CFG)
    assert sch.as_plan_fn(CFG)(2, np.zeros(5)).shape == (3, 1)


@pytest.mark.parametrize("bad", [
    lambda: constant_schedule(np.array([-1.0]), 3),
    lambda: constant_schedule(np.array([np.nan]), 3),
    lambda: constant_schedule(np.array([1.0]), 0),
    lambda: constant_schedule(np.ones((2, 2)), 3),
    lambda: step_schedule(np.ones(2), np.ones(3), 1, 3),
    lambda: step_schedule(np.ones(2), np.ones(2), 4, 3),
    lambda: step_schedule(np.ones(2), np.ones(2), -1, 3),
])
def test_validation(bad):
    with pytest.raises(ValueError):
        bad()


def test_step_edges():
    assert np.all(step_schedule(np.ones(1), 2 * np.ones(1), 0, 3).targets == 2)
    assert np.all(step_schedule(np.ones(1), 2 * np.ones(1), 3, 3).targets == 1)


def test_event_response():
    inst = generate_instance(8, 3, seed=0)
    base = np.array([1.0, 2.0, 3.0])
    node = 0
    r = int(inst.region[node])
    ev = EventSpec(start=5, duration=2, nodes=(node,), multiplier=3.0)
    sch = event_response_schedule(inst, base, (ev,), lead=2, depth=0.5, length=10)
    expect = np.tile(base, (10, 1))
    expect[3:7, r] *= 0.5
    assert np.allclose(sch.targets, expect)
    assert np.array_equal(event_response_schedule(inst, base, (), 2, 0.5, 4).targets, np.tile(base, (4, 1)))
    # lead reaching before 0 and event past the end are clipped
    ev2 = EventSpec(start=1, duration=20, nodes=(node,), multiplier=2.0)
    t2 = event_response_schedule(inst, base, (ev2,), 3, 0.25, 5).targets
    assert np.allclose(t2[:, r], base[r] * 0.75)
    for bad in [dict(depth=1.0), dict(depth=-0.1), dict(lead=-1), dict(length=0)]:
        kw = dict(lead=0, depth=0.5, length=5) | bad
        with pytest.raises(ValueError):
            event_response_schedule(inst, base, (ev,), **kw)
    with pytest.raises(ValueError):
        event_response_schedule(inst, np.ones(2), (ev,), 0, 0.5, 5)
    with pytest.raises(ValueError):
        event_response_schedule(inst, base, (EventSpec(0, 1, (99,), 2.0),), 0, 0.5, 5)


def test_sample_ranges_and_rollout():
    inst = generate_instance(8, 3, seed=1)
    ref = inst.Phi @ inst.s0
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = sample_schedule(inst, "step", 6, rng)
        assert 1 <= s.params["step_time"] <= 5
        assert np.all(s.params["before"] >= 0.5 * ref) and np.all(s.params["before"] <= 1.5 * ref)
        e = sample_schedule(inst, "event_response", 6, rng, events=(EventSpec(2, 1, (0,), 2.0),))
        assert 0 <= e.params["lead"] <= 4 and 0.2 <= e.params["depth"] <= 0.8
    assert sample_schedule(inst, "step", 1, rng).params["step_time"] == 0
    with pytest.raises(ValueError):
        sample_schedule(inst, "nope", 5, rng)
    with pytest.raises(ValueError):
        sample_schedule(inst, "constant", 0, rng)
    sch = sample_schedule(inst, "constant", 4, np.random.default_rng(1))
    ep = rollout(inst, sch.as_plan_fn(CFG), RolloutConfig(n_steps=3, executor=CFG), seed=0)
    assert ep.plans.shape[1:] == (3, 3)
