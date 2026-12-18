"""Reward terms, checkpoint selection and reproducibility for BC fine-tuning."""
import json
import sys

import numpy as np
import pytest

from gym_pybullet_drones.course.basic.env import CourseHover, hover_reward
from gym_pybullet_drones.course.basic.train import parse_args
from gym_pybullet_drones.course.training import Validation


@pytest.mark.parametrize("group, penalty", [("A", 0), ("B", .6), ("C", 1.56), ("D", 2.16)])
def test_hover_terms(group, penalty):
    x = np.ones(12)
    assert hover_reward(x, group, False) == pytest.approx(-14-penalty)
    assert hover_reward(x, group, True) == pytest.approx(-24-penalty)


def test_default_and_position_only_share_dynamics():
    default, a = CourseHover(), CourseHover(reward_group="A")
    try:
        assert default.reward_group == "D"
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


def test_tuning_cli(monkeypatch):
    args = ["train", "--experiment", "lr", "--seed", "11", "--source", "bc",
            "--learning-rate", "3e-6", "--log-std-init", "-4.5", "--reward-group", "C",
            "--steps", "262144", "--save-half"]
    monkeypatch.setattr(sys, "argv", args)
    opts, params = parse_args()
    assert opts.reward_group == "C" and opts.save_half
    assert params["policy_kwargs"]["log_std_init"] == -4.5
    assert params["learning_rate"] == 3e-6
    monkeypatch.setattr(sys, "argv", args+["--steps", "16384"])
    with pytest.raises(SystemExit):
        parse_args()


def test_midpoint_freezes_prior_best(tmp_path):
    class Model:
        def save(self, path):
            path.with_suffix(".zip").write_text(str(callback.num_timesteps))

        class logger:
            @staticmethod
            def record(*args):
                pass

            @staticmethod
            def dump(*args):
                pass

    errors = iter([0, 2, 4, 1, 3])
    callback = Validation(tmp_path, 1, lambda _: {"err": next(errors)},
                          lambda row: row["err"], False, midpoint=2)
    callback.model = Model()
    for i in range(5):
        callback.num_timesteps = i
        callback.after_update(final=i == 4)
    assert (tmp_path/"half_best_model.zip").read_text() == "1"
    assert (tmp_path/"half_final_model.zip").read_text() == "2"
    assert json.loads((tmp_path/"half_best_validation.json").read_text())["steps"] == 1
    assert (tmp_path/"best_model.zip").read_text() == "3"
