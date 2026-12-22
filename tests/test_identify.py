import numpy as np

from rhplan.executor import ExecutorConfig
from rhplan.identify import flatten_plan, identify, numerical_rank, unflatten_plan
from rhplan.instance import Instance, generate_instance


def chain():
    B = np.array([[-1.0, 0.0], [1.0, -1.0]])
    return Instance(n_nodes=2, n_regions=2, edges=np.array([[0, 1]]), outlet_nodes=np.array([1]), B=B,
                    capacity=np.array([1.0, 1.0]), storage=np.array([10.0, 10.0]), region=np.array([0, 1]),
                    Phi=np.eye(2), inflow_mean=np.array([0.5, 0.0]), inflow_std=np.zeros(2),
                    s0=np.array([3.0, 3.0]), capacity_scale=1.0, seed=0)


def test_flatten_and_rank():
    cfg = ExecutorConfig(horizon=3, block_len=2, mode="tracking")
    u = np.arange(4.0).reshape(2, 2)
    assert np.array_equal(unflatten_plan(flatten_plan(u), cfg, 2), u)
    assert numerical_rank(np.diag([1.0, 1e-9]), 1e-6) == 1


def test_lock_in_both_flows_at_capacity():
    # Both flows pinned at capacity with positive multipliers: the action does not move with the plan.
    rep = identify(chain(), np.array([3.0, 3.0]), np.zeros((1, 2)), np.array([[0.0, 2.0]]),
                   ExecutorConfig(horizon=1, block_len=1, mode="tracking", rho=0.01))
    assert rep.status == "ok" and rep.N == 4 and rep.r == 4 and rep.rank_m == 0


def test_report_shapes_on_random_instance():
    inst = generate_instance(8, 2, seed=0)
    cfg = ExecutorConfig(horizon=3, block_len=2, mode="tracking")
    u = np.tile(inst.Phi @ inst.s0, (cfg.n_blocks, 1))
    rep = identify(inst, inst.s0, np.tile(inst.inflow_mean, (3, 1)), u, cfg)
    assert rep.d_u == 4 and rep.N == 3 * (inst.n_actions + 8)
    if rep.status == "ok":
        assert rep.J_m.shape == (inst.n_actions, 4) and rep.J_z.shape == (rep.N, 4)
        assert rep.kernel_m.shape == (4, 4 - rep.rank_m)
