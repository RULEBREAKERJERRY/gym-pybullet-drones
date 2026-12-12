import numpy as np
import pybullet as p
import pytest

from gym_pybullet_drones.examples.hover_benchmark import BenchmarkHover
from gym_pybullet_drones.examples.robust_hover.task import RandomizedHover, outside_envelope


@pytest.fixture
def env():
    aviary = RandomizedHover()
    try:
        yield aviary
    finally:
        aviary.close()


def test_mass_is_applied_in_physics_and_restored_at_reset(env):
    opts = dict(domain_seed=13, offset=np.zeros(12))
    env.reset(seed=1, options=dict(opts, domain="mass"))
    body = env.DRONE_IDS[0]
    mass, _, inertia, *_ = p.getDynamicsInfo(body, -1, physicsClientId=env.CLIENT)
    assert mass == pytest.approx(env.M * env.mass_scale)
    np.testing.assert_allclose(inertia, np.diag(env.J) * env.mass_scale)
    rpm = np.full((1, 4), env.HOVER_RPM)
    obs, *_ = env.step(rpm)
    expected = env.G * (1 / env.mass_scale - 1) * env.CTRL_TIMESTEP
    assert obs[0, 12] == pytest.approx(expected, rel=.01)
    env.reset(seed=1, options=dict(opts, domain="nominal"))
    obs, *_ = env.step(rpm)
    np.testing.assert_allclose(obs[0, 10:13], 0., atol=1e-12)


def test_wind_is_world_frame_and_starts_are_paired(env):
    offset = np.zeros(12)
    offset[5] = np.pi / 2
    opts = dict(domain_seed=45, offset=offset)
    for mode in ("nominal", "wind", "joint"):
        obs, _ = env.reset(seed=5, options=dict(opts, domain=mode))
        if mode == "nominal":
            start = obs
        else:
            np.testing.assert_array_equal(start, obs)
            gust = env.wind_vector / np.linalg.norm(env.wind_vector)
            new, *_ = env.step(np.full((1, 4), env.HOVER_RPM))
            horizontal = new[0, 10:12]
            assert env.wind_tick == env.PYB_STEPS_PER_CTRL
            np.testing.assert_allclose(horizontal / np.linalg.norm(horizontal), gust[:2], atol=1e-10)


def test_nominal_replays_original_hover(env):
    original = BenchmarkHover()
    try:
        obs, _ = original.reset(seed=25)
        randomized, _ = env.reset(seed=25, options={"domain": "nominal"})
        np.testing.assert_array_equal(obs, randomized)
        rpm = np.full((1, 4), env.HOVER_RPM)
        for _ in range(6):
            obs, *_ = original.step(rpm)
            randomized, *_ = env.step(rpm)
            np.testing.assert_allclose(obs, randomized, atol=1e-12)
    finally:
        original.close()


def test_envelope_includes_tilt_and_altitude(env):
    obs, _ = env.reset(options={"offset": np.zeros(12)})
    state = obs[0]
    assert not outside_envelope(state)
    state[3:7] = p.getQuaternionFromEuler([0, np.deg2rad(21), 0])
    assert outside_envelope(state)
    state[3:7] = [0, 0, 0, 1]
    state[2] = .24
    assert outside_envelope(state)
