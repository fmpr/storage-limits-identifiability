import numpy as np

from rhplan.executor import ExecutorConfig
from rhplan.instance import generate_instance
from rhplan.plans import constant_schedule, sample_schedule, step_schedule


def test_constant_and_plan_at():
    sch = constant_schedule(np.array([1.0, 2.0]), length=10)
    cfg = ExecutorConfig(horizon=4, block_len=2, mode="tracking")
    assert sch.length == 10 and sch.family == "constant"
    assert np.array_equal(sch.plan_at(3, cfg), np.array([[1.0, 2.0], [1.0, 2.0]]))


def test_step_plan_reads_block_starts():
    sch = step_schedule(np.array([1.0]), np.array([5.0]), step_time=4, length=8)
    cfg = ExecutorConfig(horizon=6, block_len=2, mode="tracking")
    # t=1: blocks start at 1, 3, 5 -> 1, 1, 5
    assert np.array_equal(sch.plan_at(1, cfg)[:, 0], [1.0, 1.0, 5.0])
    # past the end the last value is held
    assert np.array_equal(sch.plan_at(20, cfg)[:, 0], [5.0, 5.0, 5.0])


def test_sample_is_deterministic():
    inst = generate_instance(8, 3, seed=0)
    a = sample_schedule(inst, "step", 12, np.random.default_rng(4))
    b = sample_schedule(inst, "step", 12, np.random.default_rng(4))
    assert np.array_equal(a.targets, b.targets) and a.params["step_time"] == b.params["step_time"]
