import numpy as np
import pytest

from rhplan.executor import ExecutorConfig, execute, first_action
from rhplan.instance import generate_instance
from rhplan.rollout import (LOG_FILE, ORACLE_FILE, EventSpec, RolloutConfig, event_multiplier, forecast,
                         load_log, load_oracle, rollout, save_episode)


def const_plan(inst, ecfg, calls=None):
    u = np.tile(inst.Phi @ inst.s0, (ecfg.n_blocks, 1))

    def f(t, s):
        if calls is not None:
            calls.append((t, s.copy()))
        s[:] = -1.0  # mutating the copy must not affect the rollout
        return u.copy()
    return f


def test_overlapping_events_multiply_and_forecast_rows():
    inst = generate_instance(6, 2, seed=0)
    ev = (EventSpec(0, 3, (1, 2), 2.0), EventSpec(2, 2, (2,), 5.0))
    assert np.allclose(event_multiplier(inst, 2, ev), [1, 2, 10, 1, 1, 1])
    assert np.allclose(event_multiplier(inst, 3, ev), [1, 1, 5, 1, 1, 1])
    assert np.allclose(event_multiplier(inst, 4, ev), np.ones(6))
    f = forecast(inst, 1, 4, ev)
    for k in range(4):
        assert np.allclose(f[k], inst.inflow_mean * event_multiplier(inst, 1 + k, ev))


@pytest.mark.parametrize("ev", [
    EventSpec(-1, 1, (0,), 2.0), EventSpec(0, 0, (0,), 2.0), EventSpec(0, 1, (), 2.0),
    EventSpec(0, 1, (6,), 2.0), EventSpec(0, 1, (0,), 0.0), EventSpec(0, 1, (0,), -1.0),
])
def test_bad_events_raise(ev):
    inst = generate_instance(6, 2, seed=0)
    ecfg = ExecutorConfig(horizon=2, block_len=1, mode="tracking")
    with pytest.raises(ValueError):
        event_multiplier(inst, 0, (ev,))
    with pytest.raises(ValueError):
        rollout(inst, const_plan(inst, ecfg), RolloutConfig(2, ecfg, events=(ev,)))


def test_validation():
    inst = generate_instance(6, 2, seed=0)
    ecfg = ExecutorConfig(horizon=2, block_len=1, mode="tracking")
    with pytest.raises(ValueError):
        rollout(inst, const_plan(inst, ecfg), RolloutConfig(0, ecfg))
    for bad in (np.zeros(5), -np.ones(6), np.asarray(inst.storage) + 1.0):
        with pytest.raises(ValueError):
            rollout(inst, const_plan(inst, ecfg), RolloutConfig(2, ecfg), s0=bad)
    with pytest.raises(ValueError):
        rollout(inst, lambda t, s: np.zeros((3, 2)), RolloutConfig(2, ecfg))


def test_matches_manual_loop_with_noise_and_events():
    inst = generate_instance(8, 3, seed=3)
    ecfg = ExecutorConfig(horizon=4, block_len=2, mode="bands")
    ev = (EventSpec(1, 2, (0, 4), 2.5),)
    cfg = RolloutConfig(n_steps=4, executor=ecfg, noise=True, events=ev)
    calls = []
    s0 = np.asarray(inst.s0, dtype=float).copy()
    s0_keep = s0.copy()
    ep = rollout(inst, const_plan(inst, ecfg, calls), cfg, seed=11, s0=s0)
    assert np.array_equal(s0, s0_keep)
    assert [c[0] for c in calls] == [0, 1, 2, 3]
    rng = np.random.default_rng(11)
    s = s0.copy()
    u = np.tile(inst.Phi @ inst.s0, (ecfg.n_blocks, 1))
    for t in range(4):
        assert np.array_equal(calls[t][1], s)
        res = execute(inst, s, forecast(inst, t, 4, ev), u, ecfg)
        a = first_action(res)
        m = event_multiplier(inst, t, ev)
        x = np.maximum(inst.inflow_mean * m + inst.inflow_std * m * rng.standard_normal(8), 0)
        z = s + inst.B @ a + x
        assert np.allclose(ep.actions[t], a) and np.allclose(ep.inflows[t], x)
        assert np.allclose(ep.inflow_means[t], inst.inflow_mean * m)
        assert np.allclose(ep.overflow[t], np.maximum(z - inst.storage, 0))
        assert np.allclose(ep.shortfall[t], np.maximum(-z, 0))
        assert np.isclose(ep.exec_objective[t], res.objective)
        assert ep.n_active[t] == sum(int(v.sum()) for v in res.active.values())
        s = np.clip(z, 0, inst.storage)
        assert np.allclose(ep.states[t + 1], s)


def test_termination_and_files(tmp_path):
    inst = generate_instance(6, 2, seed=4, capacity_scale=0.3)
    ecfg = ExecutorConfig(horizon=3, block_len=1, mode="tracking")
    calls = []
    s0 = 0.6 * np.asarray(inst.storage)
    ep = rollout(inst, const_plan(inst, ecfg, calls), RolloutConfig(30, ecfg, noise=True), s0=s0)
    assert ep.terminated_at == 9
    assert ep.terminated_at is not None
    T = ep.terminated_at
    assert len(calls) == T + 1
    assert ep.states.shape == (T + 1, 6) and ep.actions.shape == (T, inst.n_actions)
    assert ep.plans.shape == (T, 3, 2) and ep.exec_objective.shape == (T,) and ep.n_active.shape == (T,)
    save_episode(ep, tmp_path / "sub")
    log = np.load(tmp_path / "sub" / LOG_FILE)
    assert sorted(log.files) == sorted(["states", "actions", "inflows", "inflow_means", "overflow",
                                        "shortfall", "terminated_at", "seed"])
    assert int(log["terminated_at"]) == T
    assert sorted(np.load(tmp_path / "sub" / ORACLE_FILE).files) == ["exec_objective", "n_active", "plans"]
    (tmp_path / "sub" / ORACLE_FILE).unlink()
    out = load_log(tmp_path / "sub")
    assert out["terminated_at"] == T and isinstance(out["terminated_at"], int)


def test_none_roundtrip(tmp_path):
    inst = generate_instance(6, 2, seed=0)
    ecfg = ExecutorConfig(horizon=2, block_len=1, mode="tracking")
    ep = rollout(inst, const_plan(inst, ecfg), RolloutConfig(2, ecfg), seed=3)
    save_episode(ep, tmp_path)
    assert load_log(tmp_path)["terminated_at"] is None
    o = load_oracle(tmp_path)
    assert np.array_equal(o["n_active"], ep.n_active) and np.array_equal(o["exec_objective"], ep.exec_objective)
