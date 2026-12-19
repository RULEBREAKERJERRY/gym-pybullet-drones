import numpy as np
import pytest

from gym_pybullet_drones.course.advanced.env import (
    PATHS,
    CourseTracking,
    reference,
    tracking_reward,
)
from gym_pybullet_drones.course.advanced.metrics import mean_after_2s_cm, tracking_success


def test_tracking_success_window_and_threshold():
    # Large initial errors are allowed while catching up. All 180 later samples count.
    distances = np.full(240, 0.1)
    distances[:60] = 0.5
    distances[60] = 0.2
    distances[-1] = 0.0
    assert mean_after_2s_cm(distances) == pytest.approx(10.0)
    assert tracking_success(False, 240, 10.0)
    assert not tracking_success(False, 240, 10.001)
    assert not tracking_success(False, 239, 0.0)
    assert not tracking_success(True, 240, 0.0)


@pytest.mark.parametrize("path", PATHS)
def test_reference(path):
    for theta in np.linspace(0, 2 * np.pi, 17):
        ref = reference(path, theta)
        np.testing.assert_allclose(ref, reference(path, theta + 2 * np.pi), atol=1e-12)
        dt = 1e-5
        delta = dt * 2 * np.pi / 8
        derivative = (reference(path, theta + delta) - reference(path, theta - delta)) / (2 * dt)
        np.testing.assert_allclose(derivative[:6], ref[6:12], atol=1e-9)
        np.testing.assert_allclose(derivative[6:8], 9.8 * np.array([ref[4], -ref[3]]), atol=1e-9)


@pytest.mark.parametrize("path", PATHS)
def test_tracking_clock(path):
    env = CourseTracking()
    try:
        obs, _ = env.reset(seed=37, options={"path": path})
        original, start = env.target.copy(), env.start
        np.testing.assert_array_equal(obs, env.reset(seed=37, options={"path": path})[0])
        assert env.observation_space.contains(obs)
        for step in range(1, 241):
            obs, reward, failed, truncated, _ = env.step(np.zeros(4))
            assert env.index == (start + step) % 240
            assert bool(truncated) == (step == 240)
            np.testing.assert_allclose(obs[:3], env.pos[0] - env.target[:3], atol=1e-6)
            assert reward == tracking_reward(obs, failed)
            if failed:
                break
        # Replay a full period with closed-loop control even if open loop terminated.
        from gym_pybullet_drones.course.advanced.env import TrackingPID

        policy = TrackingPID(env)
        obs, _ = env.reset(seed=37, options={"path": path})
        policy.reset()
        for step in range(1, 241):
            obs, _, failed, truncated, _ = env.step(policy.predict(obs)[0])
            assert not failed and bool(truncated) == (step == 240)
        np.testing.assert_array_equal(env.target, original)
    finally:
        env.close()


def test_reward_terms():
    obs = np.ones(15)
    assert tracking_reward(obs, False, velocity_scale=0, attitude_scale=0) == -29
    assert tracking_reward(obs, False, attitude_scale=0) == -32
    assert tracking_reward(obs, False, velocity_scale=0) == pytest.approx(-35.15)
    assert tracking_reward(obs, True) == pytest.approx(-48.15)
    assert tracking_reward(obs, False, velocity_scale=0.5, attitude_scale=2) == pytest.approx(-42.8)
