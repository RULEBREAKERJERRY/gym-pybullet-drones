"""Single-drone, four-motor hover task for the course baseline."""

import gymnasium as gym
import numpy as np
import pybullet as p

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import ActionType


def hover_reward(obs, failed, *, velocity_scale=1.0, attitude_scale=1.0):
    """Switch velocity and attitude costs independently, preserving hover weights."""
    pos, angles, velocity, rates = obs.reshape(4, 3)
    return float(
        1
        - 5 * (pos @ pos)
        - (0.2 * velocity_scale) * (velocity @ velocity)
        - (0.5 * attitude_scale) * (angles @ angles)
        - (0.02 * attitude_scale) * (rates @ rates)
        - 10 * failed
    )


class CourseHover(HoverAviary):
    """Expose target-relative state and configurable flight commands."""

    RPM_RANGE = 0.25
    INITIAL_POSITION = np.array([0.25, 0.25, 0.30])
    INITIAL_ANGLES = np.array([0.12, 0.12, 0.20])
    INITIAL_VELOCITY = 0.15
    INITIAL_ANGULAR_VELOCITY = 0.20
    # Rows correspond to the four CF2X motors. Columns are collective,
    # roll, pitch and yaw; values are fractional changes to hover RPM.
    MIXER = np.array(
        [
            [0.15, -0.015, -0.015, -0.04],
            [0.15, -0.015, +0.015, +0.04],
            [0.15, +0.015, +0.015, -0.04],
            [0.15, +0.015, -0.015, +0.04],
        ]
    )

    def __init__(self, action_layout="motor", *, velocity_scale=1.0, attitude_scale=1.0):
        self.velocity_scale = velocity_scale
        self.attitude_scale = attitude_scale
        self.action_layout = action_layout
        super().__init__(act=ActionType.RPM, gui=False)

    def _actionSpace(self):
        return gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def _observationSpace(self):
        return gym.spaces.Box(-np.inf, np.inf, shape=(12,), dtype=np.float32)

    def _computeObs(self):
        return np.concatenate(
            (
                self.pos[0] - self.TARGET_POS,
                self.rpy[0],
                self.vel[0],
                self.ang_v[0],
            )
        ).astype(np.float32)

    def _preprocessAction(self, action):
        action = np.clip(action, -1, 1)
        if self.action_layout == "attitude":
            # Let PPO learn position control with a fixed inner attitude loop.
            desired_angles = np.array([0.18, 0.18, 0.35]) * action[1:]
            angle_error = (desired_angles - self.rpy[0] + np.pi) % (2 * np.pi) - np.pi
            corrections = 6 * angle_error - 0.65 * self.ang_v[0]
            action = np.concatenate((action[:1], np.clip(corrections, -1, 1)))
        if self.action_layout == "motor":
            offset = self.RPM_RANGE * action
        else:
            offset = self.MIXER @ action
        rpm = self.HOVER_RPM * (1 + offset)
        return np.minimum(rpm, self.MAX_RPM).reshape(1, 4)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self.INIT_XYZS = (
            self.TARGET_POS
            + self.np_random.uniform(
                -self.INITIAL_POSITION,
                self.INITIAL_POSITION,
            )
        ).reshape(1, 3)
        self.INIT_RPYS = self.np_random.uniform(
            -self.INITIAL_ANGLES,
            self.INITIAL_ANGLES,
        ).reshape(1, 3)
        _, info = super().reset(options=options)
        p.resetBaseVelocity(
            int(self.DRONE_IDS[0]),
            linearVelocity=self.np_random.uniform(
                -self.INITIAL_VELOCITY,
                self.INITIAL_VELOCITY,
                size=3,
            ),
            angularVelocity=self.np_random.uniform(
                -self.INITIAL_ANGULAR_VELOCITY,
                self.INITIAL_ANGULAR_VELOCITY,
                size=3,
            ),
            physicsClientId=self.CLIENT,
        )
        self._updateAndStoreKinematicInformation()
        return self._computeObs(), info

    def failure_reason(self):
        x, y, z = self.pos[0]
        roll, pitch, _ = self.rpy[0]
        if abs(x) > 1.5 or abs(y) > 1.5:
            return "horizontal_boundary"
        if z < 0.06 or z > 2:
            return "height_boundary"
        if abs(roll) > 0.65 or abs(pitch) > 0.65:
            return "tilt_boundary"
        return None

    def _computeTerminated(self):
        return self.failure_reason() is not None

    def _computeTruncated(self):
        return self.step_counter + self.PYB_STEPS_PER_CTRL >= self.EPISODE_LEN_SEC * self.PYB_FREQ

    def _computeReward(self):
        return hover_reward(
            self._computeObs(), self._computeTerminated(),
            velocity_scale=self.velocity_scale, attitude_scale=self.attitude_scale,
        )

    def _computeInfo(self):
        return {}


class PIDPolicy:
    """Apply the upstream PID through the same motor action limits as PPO."""

    def __init__(self, env):
        self.env = env
        self.controller = DSLPIDControl(drone_model=env.DRONE_MODEL)

    def reset(self):
        self.controller.reset()

    def predict(self, obs, deterministic=True):
        state = self.env._getDroneStateVector(0)
        rpm, _, _ = self.controller.computeControlFromState(
            self.env.CTRL_TIMESTEP,
            state,
            target_pos=self.env.TARGET_POS,
        )
        action = (rpm / self.env.HOVER_RPM - 1) / self.env.RPM_RANGE
        return np.clip(action, -1, 1).astype(np.float32), None
