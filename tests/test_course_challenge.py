"""Check the actual force, mass and pairing, not just the sampled ranges."""
import numpy as np
import pybullet as p
import pytest

from gym_pybullet_drones.course.basic.env import CourseHover
from gym_pybullet_drones.course.challenge.env import SCENARIOS, RobustHover


def test_no_domain_shift_matches_hover():
    old = CourseHover()
    new = RobustHover()
    try:
        np.testing.assert_array_equal(old.reset(seed=11)[0], new.reset(seed=11)[0])
        for _ in range(10):
            a = old.step(np.zeros(4))
            b = new.step(np.zeros(4))
            np.testing.assert_array_equal(a[0], b[0])
            assert a[1:] == b[1:]
    finally:
        new.close()
        old.close()


def test_domain_pairing():
    env = RobustHover()
    try:
        params = {}
        for d in SCENARIOS:
            env.domain = d
            obs, _ = env.reset(seed=2000)
            if d == "clean":
                start = obs
            np.testing.assert_array_equal(obs, start)
            params[d] = env.conditions
        assert params["wind"]["wind_n"] == params["joint"]["wind_n"]
        assert params["mass"]["mass_kg"] == params["joint"]["mass_kg"]
        assert params["mass"]["wind_n"] == 0
        assert params["wind"]["mass_kg"] == env.M
        assert .1 < abs(params["stress"]["mass_kg"]/env.M-1) <= .2
        assert .012 < params["stress"]["wind_n"] <= .024
        env.reset()
        assert env.conditions != params["stress"]
        env.reset(seed=2000)
        assert env.conditions == params["stress"]
    finally:
        env.close()


def test_custom_disturbance_magnitudes():
    base = RobustHover("joint")
    custom = RobustHover("joint", wind_n=.006, mass_fraction=.04)
    try:
        for env in (base, custom):
            env.reset(seed=11)
        np.testing.assert_allclose(custom.forces, np.array(base.forces) / 2)
        assert custom.mass_ratio - 1 == pytest.approx(.4 * (base.mass_ratio - 1))
    finally:
        custom.close()
        base.close()


@pytest.mark.parametrize("domain", ["wind", "mass", "joint", "stress"])
def test_real_dynamics_at_hover_rpm(domain):
    env = RobustHover(domain)
    try:
        env.reset(seed=23)
        body = int(env.DRONE_IDS[0])
        # Match the analytic impulse equation in this isolated test only.
        p.changeDynamics(body, -1, linearDamping=0, angularDamping=0, physicsClientId=env.CLIENT)
        p.resetBasePositionAndOrientation(body, [0,0,1], [0,0,0,1], physicsClientId=env.CLIENT)
        p.resetBaseVelocity(body, [0,0,0], [0,0,0], physicsClientId=env.CLIENT)
        env.step(np.zeros(4))
        assert env.tick == 8
        mass = p.getDynamicsInfo(body, -1, physicsClientId=env.CLIENT)[0]
        expected = np.array([0., 0., env.G*(env.M/mass-1)*env.CTRL_TIMESTEP])
        if env.wind_n:
            expected += np.sum(env.forces[:8], axis=0)/(mass*env.PYB_FREQ)
        np.testing.assert_allclose(env.vel[0], expected, atol=1e-8)
        np.testing.assert_allclose(env.ang_v[0], np.zeros(3), atol=1e-8)
    finally:
        env.close()


def test_integral_policy_delay_clipping_and_reset():
    from gym_pybullet_drones.course.challenge.integral import IntegralPolicy

    class Echo:
        def predict(self, obs, deterministic):
            return obs, deterministic

    policy = IntegralPolicy(Echo(), 30)
    obs = np.arange(12, dtype=np.float32)
    obs[:3] = [-.5, 0, .5]
    original = obs.copy()
    for _ in range(45):
        np.testing.assert_array_equal(policy.predict(obs)[0], original)
    corrected, deterministic = policy.predict(obs)
    assert deterministic
    np.testing.assert_allclose(corrected[:3], [-.51, 0, .51])
    np.testing.assert_array_equal(corrected[3:], original[3:])
    for _ in range(50):
        corrected, _ = policy.predict(obs)
    np.testing.assert_allclose(corrected[:3], [-.68, 0, .68])
    np.testing.assert_array_equal(obs, original)
    policy.reset()
    np.testing.assert_array_equal(policy.predict(obs)[0], original)


def test_integral_observations_preserve_physics_and_reward():
    from gym_pybullet_drones.course.challenge.env import IntegralHover
    base, history = RobustHover("joint"), IntegralHover("joint")
    try:
        obs, _ = history.reset(seed=11)
        assert history.observation_space.contains(obs)
        np.testing.assert_array_equal(obs[:12], base.reset(seed=11)[0])
        np.testing.assert_array_equal(obs[12:], 0)
        for step in range(1, 47):
            original = base.step(np.zeros(4))
            augmented = history.step(np.zeros(4))
            np.testing.assert_array_equal(augmented[0][:12], original[0])
            assert augmented[1:] == original[1:]
            if step < 45:
                np.testing.assert_array_equal(augmented[0][12:], 0)
            elif step == 45:
                np.testing.assert_allclose(augmented[0][12:], original[0][:3] / 9, rtol=1e-6)
        np.testing.assert_array_equal(history.reset(seed=23)[0][12:], 0)
    finally:
        base.close()
        history.close()


def test_integral_obs_cli():
    from scripts.run import parse_args, training_flags
    args = parse_args(["--task", "challenge", "--integral-obs", "--source", "source", "--output", "out"])
    assert "--integral-obs" in training_flags(args)
    with pytest.raises(SystemExit):
        parse_args(["--task", "hover", "--integral-obs", "--output", "out"])
