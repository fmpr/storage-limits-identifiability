import numpy as np

from rhplan.executor import ExecutorConfig
from rhplan.instance import generate_instance
from rhplan.rollout import (LOG_FILE, ORACLE_FILE, EventSpec, RolloutConfig, event_multiplier, forecast,
                         load_log, load_oracle, rollout, save_episode)


def const_plan(inst, cfg):
    u = np.tile(inst.Phi @ inst.s0, (cfg.n_blocks, 1))
    return lambda t, s: u.copy()


def test_event_multiplier_and_forecast():
    inst = generate_instance(6, 2, seed=0)
    ev = (EventSpec(start=2, duration=2, nodes=(1, 3), multiplier=3.0),)
    assert np.array_equal(event_multiplier(inst, 1, ev), np.ones(6))
    m = event_multiplier(inst, 2, ev)
    assert m[1] == 3.0 and m[3] == 3.0 and m[0] == 1.0
    f = forecast(inst, 1, 4, ev)
    assert f.shape == (4, 6)
    assert np.allclose(f[1], inst.inflow_mean * m) and np.allclose(f[0], inst.inflow_mean)


def test_rollout_shapes_and_split(tmp_path):
    inst = generate_instance(8, 2, seed=1)
    ecfg = ExecutorConfig(horizon=3, block_len=2, mode="tracking")
    cfg = RolloutConfig(n_steps=5, executor=ecfg, noise=False)
    ep = rollout(inst, const_plan(inst, ecfg), cfg, seed=0)
    assert ep.states.shape == (6, 8) and ep.actions.shape == (5, inst.n_actions)
    assert ep.plans.shape == (5, ecfg.n_blocks, 2) and ep.terminated_at is None
    save_episode(ep, tmp_path)
    log = load_log(tmp_path)
    assert "plans" not in log and np.array_equal(log["states"], ep.states)
    assert np.array_equal(load_oracle(tmp_path)["plans"], ep.plans)
    assert (tmp_path / LOG_FILE).exists() and (tmp_path / ORACLE_FILE).exists()


def test_deterministic_with_noise():
    inst = generate_instance(8, 2, seed=2)
    ecfg = ExecutorConfig(horizon=3, block_len=1, mode="bands")
    cfg = RolloutConfig(n_steps=4, executor=ecfg, noise=True)
    a = rollout(inst, const_plan(inst, ecfg), cfg, seed=5)
    b = rollout(inst, const_plan(inst, ecfg), cfg, seed=5)
    assert np.array_equal(a.states, b.states) and np.array_equal(a.inflows, b.inflows)
