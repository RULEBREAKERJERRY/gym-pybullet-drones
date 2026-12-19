"""Periodic reference tracking on the course CF2X motor interface."""

import gymnasium as gym
import numpy as np

from ..basic.env import CourseHover, PIDPolicy
from ..common import PATHS


def reference(path, phase, period=8.0, gravity=9.8):
    """Position, velocity, small-angle attitude and rates, and phase context."""
    w = 2 * np.pi / period
    s, c = np.sin(phase), np.cos(phase)
    x, vx = 0.5 * c, -0.5 * w * s
    if path == "circle":
        y, vy, k = 0.5 * s, 0.5 * w * c, w
    elif path == "eight":
        y, vy, k = 0.25 * np.sin(2 * phase), 0.5 * w * np.cos(2 * phase), 2 * w
    else:
        raise ValueError(path)
    # At yaw zero, ax ~ g*pitch and ay ~ -g*roll.
    return np.array(
        [
            x,
            y,
            1.0,
            k * k * y / gravity,
            -w * w * x / gravity,
            0.0,
            vx,
            vy,
            0.0,
            k * k * vy / gravity,
            -w * w * vx / gravity,
            0.0,
            s,
            c,
            float(path == "eight"),
        ]
    )


def tracking_reward(obs, failed, *, velocity_scale=1.0, attitude_scale=1.0):
    p, angles, v, rates = obs[:12].reshape(4, 3)
    return float(
        1
        - 10 * (p @ p)
        - velocity_scale * (v @ v)
        - attitude_scale * (2 * (angles @ angles) + 0.05 * (rates @ rates))
        - 10 * failed
    )


class CourseTracking(CourseHover):
    """Train on a uniform mixture. Pass options={'path': ...} for paired evaluation."""

    def __init__(self, *, velocity_scale=1.0, attitude_scale=1.0):
        super().__init__(velocity_scale=velocity_scale, attitude_scale=attitude_scale)
        self.horizon = self.CTRL_FREQ * self.EPISODE_LEN_SEC
        phases = np.arange(self.horizon) * (2 * np.pi / self.horizon)
        self.tables = {
            p: np.stack([reference(p, t, self.EPISODE_LEN_SEC, self.G) for t in phases]) for p in PATHS
        }

    def _observationSpace(self):
        return gym.spaces.Box(-np.inf, np.inf, shape=(15,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        # Draw both even when path is forced so starts match across trajectories.
        choice = PATHS[self.np_random.integers(2)]
        self.path = (options or {}).get("path", choice)
        self.start = int(self.np_random.integers(self.horizon))
        self.index = self.start
        self.TARGET_POS = self.target[:3].copy()
        return super().reset(options=options)

    @property
    def target(self):
        return self.tables[self.path][self.index]

    def _preprocessAction(self, action):
        # BaseAviary reads obs/reward after physics but before advancing step_counter.
        self.index = (self.index + 1) % self.horizon
        self.TARGET_POS = self.target[:3]
        return super()._preprocessAction(action)

    def _computeObs(self):
        r = self.target
        return np.concatenate(
            (
                self.pos[0] - r[:3],
                self.rpy[0] - r[3:6],
                self.vel[0] - r[6:9],
                self.ang_v[0] - r[9:12],
                r[12:],
            )
        ).astype(np.float32)

    def _computeReward(self):
        return tracking_reward(
            self._computeObs(), self._computeTerminated(),
            velocity_scale=self.velocity_scale, attitude_scale=self.attitude_scale,
        )


class TrackingPID(PIDPolicy):
    """Give the upstream PID the instantaneous reference position and velocity."""

    def predict(self, obs, deterministic=True):
        env = self.env
        ref = env.target
        rpm, _, _ = self.controller.computeControlFromState(
            env.CTRL_TIMESTEP, env._getDroneStateVector(0), target_pos=ref[:3], target_vel=ref[6:9]
        )
        return np.clip((rpm / env.HOVER_RPM - 1) / env.RPM_RANGE, -1, 1).astype(np.float32), None
