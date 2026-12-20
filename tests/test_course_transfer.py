"""Exercise BC transfer and checkpoint selection without running PPO updates."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from gymnasium.spaces import Box
from stable_baselines3.common.policies import ActorCriticPolicy

from gym_pybullet_drones.course.advanced.train import initialize, rank
from gym_pybullet_drones.course.training import Validation


@pytest.mark.parametrize("profile", ["original", "optimized"])
def test_transfer_preserves_actions(profile):
    def model(size):
        policy = ActorCriticPolicy(Box(-1, 1, (size,)), Box(-1, 1, (4,)), lambda _: 1e-5)
        return SimpleNamespace(policy=policy, gamma=.99)

    source, target = model(12), model(15)
    metadata = initialize(target, source, None, SimpleNamespace(tracking_profile=profile), None)
    obs = torch.rand(8, 15)
    action, value, _ = source.policy(obs[:, :12], deterministic=True)
    transferred, estimate, _ = target.policy(obs, deterministic=True)
    torch.testing.assert_close(transferred, action)
    assert metadata["include_initial"] == (profile == "optimized")
    expected = torch.full_like(value, 100) if profile == "optimized" else value
    torch.testing.assert_close(estimate, expected)


@pytest.mark.parametrize("include_initial", [True, False])
def test_checkpoint_retains_earliest_equal_result(tmp_path, include_initial):
    scores = iter([(0, .2), (1, .1), (0, .2), (0, .15)])

    def measure(model):
        failures, iae = next(scores)
        return dict(failures=failures, iae_ms=iae)

    callback = Validation(tmp_path, 10, measure, rank, False, include_initial=include_initial)
    callback.model = Mock()
    for step in (0, 10, 20, 30):
        callback.num_timesteps = step
        callback.after_update()
        path = tmp_path / "best_validation.json"
        if not include_initial and step == 0:
            assert not path.exists()
        else:
            expected = 0 if include_initial and step < 30 else step
            assert json.loads(path.read_text())["steps"] == expected
    callback.model.save.assert_any_call(tmp_path / "initial_model")
    callback.model.save.assert_any_call(tmp_path / "best_model")
