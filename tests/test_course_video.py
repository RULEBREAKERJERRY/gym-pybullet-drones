"""Check video replay against the course evaluators without needing FFmpeg."""

from contextlib import closing

import numpy as np
import pytest

from gym_pybullet_drones.course.advanced import evaluate as tracking
from gym_pybullet_drones.course.advanced.env import CourseTracking, TrackingPID
from gym_pybullet_drones.course.basic.env import CourseHover, PIDPolicy
from gym_pybullet_drones.course.basic.evaluate import evaluate
from gym_pybullet_drones.course.challenge.env import RobustHover
from gym_pybullet_drones.course.common import write_rows
from gym_pybullet_drones.course.recording import Clip, replay


@pytest.mark.parametrize("factory, fps", [(CourseHover, 15), (lambda: RobustHover("stress"), 30)])
def test_hover_replay_matches_evaluation(factory, fps):
    with closing(factory()) as env:
        policy = PIDPolicy(env)
        expected, = evaluate(policy, env, [2000])
        frames = []
        score, passed = replay(Clip(env, policy, "PID", 2000), fps,
                               lambda ref, xyz, failed: frames.append(len(xyz) - 1))
        assert frames == list(range(30 // fps, 241, 30 // fps))
        assert score == pytest.approx(expected["steady_xyz_mae_m"], abs=1e-6)
        assert passed == bool(expected["success"])


def test_tracking_replay_checks_the_selected_path_and_episode(tmp_path):
    with closing(CourseTracking()) as env:
        policy = TrackingPID(env)
        tracking.evaluate(policy, env, [2000, 3000], tmp_path)
        clip = Clip(env, policy, "PID", 3000, path="eight",
                    scores=tmp_path / "episodes.csv", trace=tmp_path / "trajectories.npz")
        score, passed = replay(clip, 15, lambda *_: None)
        assert passed
        write_rows(clip.scores, [dict(path="eight", episode_seed=3000, steps=240, iae_ms=score + 1)])
        with pytest.raises(ValueError, match="Replay disagrees"):
            replay(clip, 15, lambda *_: None)


def test_early_termination_holds_position():
    class StopImmediately:
        def predict(self, obs, deterministic):
            return np.zeros(4), None

    with closing(CourseHover()) as env:
        env.failure_reason = lambda: "forced failure"
        frames = []
        _, passed = replay(Clip(env, StopImmediately(), "test", 2000), 15,
                           lambda ref, xyz, failed: frames.append((xyz[-1].copy(), failed)))
        assert not passed
        assert len(frames) == 120
        assert all(step == 1 and np.array_equal(pos, frames[0][0]) for pos, step in frames)
