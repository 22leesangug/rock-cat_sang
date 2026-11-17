"""Basic interface checks; these do not establish training convergence."""
import numpy as np
import torch
from gymnasium.utils.env_checker import check_env

from world_model_poc import (
    DynamicsModel,
    LearnedPendulumEnv,
    StepTimer,
    collect_transitions,
    make_real_env,
    train_dynamics,
)


def test_pendulum_data_shapes():
    x, y, stats = collect_transitions(40, seed=7)
    assert x.shape == (40, 4)
    assert y.shape == (40, 4)
    assert stats["steps"] == 40
    assert np.all(np.isfinite(y))


def test_world_model_predicts_finite():
    torch.set_num_threads(1)
    x, y, _ = collect_transitions(60, seed=7)
    model, stats = train_dynamics(x, y, seed=7, epochs=1)
    assert stats["test_count"] > 0
    with torch.no_grad():
        pred = model(torch.from_numpy(x[:4]))
    assert pred.shape == (4, 4)
    assert torch.isfinite(pred).all()


def test_learned_env_gymnasium_compatible():
    torch.set_num_threads(1)
    model = DynamicsModel()
    env = LearnedPendulumEnv(model, max_steps=4)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=123)
    for i in range(4):
        obs, reward, terminated, truncated, info = env.step(
            np.array([0.1], dtype=np.float32)
        )
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        assert terminated is False
        assert truncated is (i == 3)
    env.close()


def test_timer_reports_counts():
    env = StepTimer(make_real_env())
    env.reset(seed=123)
    for _ in range(3):
        env.step(np.array([0.0], dtype=np.float32))
    assert env.stats()["steps"] == 3
    env.close()
