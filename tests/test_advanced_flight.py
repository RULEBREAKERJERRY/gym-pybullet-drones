import numpy as np
import pybullet as p
import pytest

from gym_pybullet_drones.examples.advanced.tasks import (
    EFFORT, TRACKS, WEIGHTS, FormationAviary, TrackingAviary, formation_actions, reference, state12,
)
from gym_pybullet_drones.utils.PettingZooWrapper import PettingZooWrapper


@pytest.mark.parametrize("track", TRACKS)
def test_periodic_reference_velocity(track):
    dt = 1e-5
    x = reference(track, 2., .7)
    dx = (reference(track, 2. + dt, .7) - reference(track, 2. - dt, .7)) / (2 * dt)
    np.testing.assert_allclose(x, reference(track, 10., .7), atol=1e-12)
    np.testing.assert_allclose(x[6:9], dx[:3], atol=1e-9)


def test_rewards_use_paired_starts_and_post_step_reference():
    env = TrackingAviary("eight")
    try:
        rewards = {}
        starts = []
        for name, weights in WEIGHTS.items():
            obs, _ = env.reset(seed=701, options={"reward": name})
            starts.append(obs.copy())
            rpm = np.full((1, 4), env.HOVER_RPM * 1.02)
            obs, rewards[name], *_ = env.step(rpm)
            e = state12(obs[0]) - env.path[1]
            u = (rpm[0] / env.HOVER_RPM)**2 - 1
            assert rewards[name] == pytest.approx(-(weights @ e**2 + EFFORT * (u @ u)))
        np.testing.assert_array_equal(starts[0], starts[1])
        np.testing.assert_array_equal(starts[0], starts[2])
        assert rewards["full"] < min(rewards["no_velocity"], rewards["no_tilt"])
    finally:
        env.close()


def test_two_agents_share_safety_termination_even_when_gap_recovers():
    aviary = FormationAviary((.9, .9))
    env = PettingZooWrapper(aviary)
    try:
        obs, _ = env.reset(seed=83)
        rpm = formation_actions(aviary, obs, np.zeros((4, 12)))
        assert set(rpm) == {"drone_0", "drone_1"}
        # The gap is unsafe before the first substep, safe by the control sample.
        for i, body in enumerate(aviary.DRONE_IDS):
            sign = 2 * i - 1
            p.resetBasePositionAndOrientation(body, [sign * .199, 0, .9], [0, 0, 0, 1], physicsClientId=aviary.CLIENT)
            p.resetBaseVelocity(body, [sign * .5, 0, 0], [0, 0, 0], physicsClientId=aviary.CLIENT)
        _, _, ended, timed_out, _ = env.step(rpm)
        assert all(ended.values()) and not any(timed_out.values()) and not env.agents
        assert aviary.min_distance == pytest.approx(.398)
        assert np.linalg.norm(aviary.pos[1] - aviary.pos[0]) > .4
    finally:
        env.close()
