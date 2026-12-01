"""Interface checks for timing and transport helpers."""
import numpy as np
from stable_baselines3.common.envs import IdentityEnvBox

from timing_utils import StepTimer, train_timed


def test_timer_reports_counts():
    env = StepTimer(IdentityEnvBox(-1.0, 1.0))
    env.reset(seed=123)
    for _ in range(3):
        env.step(np.array([0.0], dtype=np.float32))
    assert env.stats()["steps"] == 3
    env.close()


def test_timing_benchmark_records_rollout_and_update():
    env = StepTimer(IdentityEnvBox(-1.0, 1.0))
    try:
        model, metrics = train_timed(env, steps=128, seed=5)
        assert metrics["actual_steps"] == 128
        assert metrics["policy_update"]["count"] >= 1
        assert metrics["rollout"]["count"] >= 1
        assert metrics["policy_forward"]["count"] >= 128
        assert metrics["train_wall_s"] >= metrics["env"]["step_total_s"]
    finally:
        env.close()


def test_transport_noop_measures_all_three_paths():
    from transport_benchmark import measure_transport
    result = measure_transport(3)
    assert result["in_process_function"]["count"] == 3
    assert result["json_encode_decode"]["count"] == 3
    assert result["persistent_subprocess_roundtrip"]["count"] == 3


def test_fixed_external_callable_and_command():
    import sys
    from benchmark_external import bench_callable, bench_command
    c = bench_callable("time:time_ns", warmup=1, repeats=2)
    assert c["timings"]["count"] == 2
    p = bench_command([sys.executable, "-c", "print('ok')"], repeats=2, timeout=10)
    assert p["timeouts_or_failures"] == 0
    assert p["timings"]["count"] == 2


def test_transport_variable_observation_size():
    from transport_benchmark import measure_transport
    r = measure_transport(2, payload_floats=256)
    assert r['payload_floats'] == 256
    assert r['response_bytes'] > 500
    assert r['persistent_subprocess_roundtrip']['count'] == 2
