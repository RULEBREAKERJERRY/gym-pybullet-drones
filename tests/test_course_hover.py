"""Hover reward terms, dynamics and BC fine-tuning options."""
import numpy as np
import pytest

from gym_pybullet_drones.course.basic.env import CourseHover, hover_reward
from gym_pybullet_drones.course.basic.train import parse_args


@pytest.mark.parametrize(
    "velocity, attitude, penalty",
    [(0, 0, 0), (1, 0, .6), (0, 1, 1.56), (1, 1, 2.16), (.5, 2, 3.42)],
)
def test_hover_terms(velocity, attitude, penalty):
    x = np.ones(12)
    kwargs = dict(velocity_scale=velocity, attitude_scale=attitude)
    assert hover_reward(x, False, **kwargs) == pytest.approx(-14-penalty)
    assert hover_reward(x, True, **kwargs) == pytest.approx(-24-penalty)


def test_default_and_position_only_share_dynamics():
    default, a = CourseHover(), CourseHover(velocity_scale=0, attitude_scale=0)
    try:
        assert default.velocity_scale == default.attitude_scale == 1
        np.testing.assert_array_equal(default.reset(seed=11)[0], a.reset(seed=11)[0])
        for _ in range(4):
            obs, full, *_ = default.step(np.zeros(4))
            obs_a, simple, *_ = a.step(np.zeros(4))
            np.testing.assert_array_equal(obs_a, obs)
            pos, angles, vel, rates = obs.reshape(4, 3)
            assert full == float(1-5*(pos@pos)-.2*(vel@vel)-.5*(angles@angles)-.02*(rates@rates))
            assert simple == float(1-5*(pos@pos))
    finally:
        default.close()
        a.close()


def test_tuning_cli():
    args = ["--output", "hover", "--seed", "11", "--source", "bc",
            "--learning-rate", "3e-6", "--log-std-init", "-4.5", "--velocity-scale", "0",
            "--steps", "262144"]
    opts, params = parse_args(args)
    assert opts.velocity_scale == 0 and opts.attitude_scale == 1
    assert params["policy_kwargs"]["log_std_init"] == -4.5
    assert params["learning_rate"] == 3e-6
    assert opts.steps == 262144
