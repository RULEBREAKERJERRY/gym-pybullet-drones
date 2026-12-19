import numpy as np
import pytest

from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.envs.MultiHoverAviary import MultiHoverAviary
from gym_pybullet_drones.utils.enums import ActionType


@pytest.mark.parametrize("env_class", [HoverAviary, MultiHoverAviary])
@pytest.mark.parametrize("act", [ActionType.ONE_D_RPM, ActionType.RPM])
def test_kinematic_observation_matches_space(env_class, act):
    env = env_class(gui=False, act=act)
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        # Float64 actions must not promote the next observation's dtype.
        obs, *_ = env.step(np.zeros(env.action_space.shape, dtype=np.float64))
        assert env.observation_space.contains(obs)
    finally:
        env.close()
