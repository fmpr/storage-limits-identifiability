import numpy as np
import pytest

from rhplan.executor import ExecutorConfig, execute, expand_plan, first_action
from rhplan.instance import generate_instance


def test_expand_plan():
    cfg = ExecutorConfig(horizon=5, block_len=2, mode="tracking")
    assert cfg.n_blocks == 3
    u = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    t = expand_plan(u, cfg, 2)
    assert np.array_equal(t, u[[0, 0, 1, 1, 2]])
    with pytest.raises(ValueError):
        expand_plan(u[:2], cfg, 2)


@pytest.mark.parametrize("mode", ["tracking", "bands"])
def test_shapes_and_feasibility(mode):
    inst = generate_instance(10, 3, seed=2)
    cfg = ExecutorConfig(horizon=4, block_len=2, mode=mode)
    x = np.tile(inst.inflow_mean, (4, 1))
    u = np.tile(inst.Phi @ inst.s0, (cfg.n_blocks, 1))
    res = execute(inst, inst.s0, x, u, cfg)
    assert res.status == "optimal"
    assert res.a.shape == (4, inst.n_actions) and res.s.shape == (4, inst.n_nodes)
    assert np.all(res.a >= -1e-7) and np.all(res.a <= inst.capacity + 1e-7)
    assert res.certificate["primal_residual"] < 1e-6
    assert np.array_equal(first_action(res), res.a[0])


def test_infeasible_status():
    inst = generate_instance(8, 2, seed=1, capacity_scale=0.01)
    cfg = ExecutorConfig(horizon=3, block_len=1, mode="tracking")
    x = np.full((3, inst.n_nodes), 1e3)
    res = execute(inst, inst.s0, x, np.zeros((3, 2)), cfg)
    assert res.status == "infeasible" and res.a is None
    with pytest.raises(ValueError):
        first_action(res)
