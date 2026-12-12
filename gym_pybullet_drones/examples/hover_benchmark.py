"""Learn a local hover model from PyBullet transitions and compare it with DSLPID."""

import csv
from pathlib import Path

import numpy as np
import pybullet as p
from scipy.linalg import solve_discrete_are

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.envs.HoverAviary import HoverAviary


# Position offset, Euler angles, world linear velocity, world angular velocity.
START_RANGE = np.array([.5, .5, .6, .18, .18, .6, .25, .25, .25, .4, .4, .4])
CHECKPOINTS = (0, 16, 24, 32, 64, 128, 256)
FAILURE_COST = 16.0
ATTITUDE_WEIGHT = 1.0
DEFAULT_OUTPUT = Path("results/hover_benchmark")


def sample_offset(rng, height, scale=1.):
    high = START_RANGE * scale
    low = -high
    low[2] = max(low[2], .05 - height)
    high[2] = min(high[2], 2. - height)
    return rng.uniform(low, high)


class BenchmarkHover(HoverAviary):
    """Fixed-duration hover with the full motor RPM interface used by the PID example."""

    _actionSpace = CtrlAviary._actionSpace
    _observationSpace = CtrlAviary._observationSpace
    _computeObs = CtrlAviary._computeObs
    _preprocessAction = CtrlAviary._preprocessAction

    def __init__(self, height=1.0):
        if not .05 < height < 2.:
            raise ValueError("Target height must be within (.05, 2) metres")
        super().__init__(ctrl_freq=48)
        self.TARGET_POS = np.array([0., 0., height])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        offset = (options or {}).get("offset")
        if offset is None:
            offset = sample_offset(self.np_random, self.TARGET_POS[2])
        offset = np.asarray(offset, dtype=float)
        if offset.shape != (12,) or not np.all(np.isfinite(offset)):
            raise ValueError("Expected 12 finite initial position/attitude offsets and velocities")
        body = self.DRONE_IDS[0]
        p.resetBasePositionAndOrientation(body, self.TARGET_POS + offset[:3],
                                          p.getQuaternionFromEuler(offset[3:6]), physicsClientId=self.CLIENT)
        p.resetBaseVelocity(body, offset[6:9], offset[9:12], physicsClientId=self.CLIENT)
        self._updateAndStoreKinematicInformation()
        return self._computeObs(), self._computeInfo()

    def _computeReward(self):
        error = self.pos[0] - self.TARGET_POS
        angles = self.rpy[0]
        return -float(error @ error + ATTITUDE_WEIGHT * (angles @ angles))

    def _computeTerminated(self):
        # A crossing of the target is part of the trajectory. Ground contact is a failure.
        ground_contact = p.getContactPoints(self.DRONE_IDS[0], self.PLANE_ID, physicsClientId=self.CLIENT)
        return bool(ground_contact or super()._computeTruncated())

    def _computeTruncated(self):
        # BaseAviary advances step_counter after calling this method.
        return self.step_counter + self.PYB_STEPS_PER_CTRL >= self.EPISODE_LEN_SEC * self.PYB_FREQ


def features(state, target):
    """12-state displacement about level hover, in world coordinates near yaw zero."""
    return np.concatenate((state[:3] - target, state[7:16]))


def identify(env, rng, count):
    """Sample independent one-step transitions around trim, with known hover thrust."""
    inputs, changes = [], []
    for _ in range(count):
        offset = sample_offset(rng, env.TARGET_POS[2], scale=.2)
        obs, _ = env.reset(options={"offset": offset})
        x = features(obs[0], env.TARGET_POS)
        thrust_delta = rng.uniform(-.08, .08, size=4)
        rpm = env.HOVER_RPM * np.sqrt(1 + thrust_delta)
        obs, *_ = env.step(rpm[None, :])
        inputs.append(np.r_[x, thrust_delta])
        changes.append(features(obs[0], env.TARGET_POS) - x)
    return np.array(inputs), np.array(changes)


def fit_gain(inputs, changes, state_weights=None, effort_weight=10.):
    # Regress delta-x, so the known identity part of a discrete transition is exact.
    model = np.linalg.lstsq(inputs, changes, rcond=None)[0].T
    a = np.eye(12) + model[:, :12]
    b = model[:, 12:]
    # Quadratic hover error plus a control-effort regularizer for the LQR design.
    if state_weights is None:
        state_weights = [1.] * 3 + [ATTITUDE_WEIGHT] * 3 + [0.] * 6
    q = np.diag(state_weights)
    r = np.eye(4) * effort_weight
    value = solve_discrete_are(a, b, q, r)
    return np.linalg.solve(r + b.T @ value @ b, b.T @ value @ a)


def evaluate(env, gain, seeds):
    """Use gain=None for stock PID. Keep early failures in the score and success rate."""
    pid = DSLPIDControl(env.DRONE_MODEL) if gain is None else None
    rows = []
    horizon = env.EPISODE_LEN_SEC * env.CTRL_FREQ
    window = 2 * env.CTRL_FREQ
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        if pid is not None:
            pid.reset()
        errors = []
        raw_return = 0.
        for step in range(1, horizon + 1):
            state = obs[0]
            if pid is not None:
                rpm, _, _ = pid.computeControlFromState(env.CTRL_TIMESTEP, state, env.TARGET_POS)
            else:
                delta = -gain @ features(state, env.TARGET_POS)
                rpm = env.HOVER_RPM * np.sqrt(np.maximum(0., 1 + delta))
            obs, reward, failed, timed_out, _ = env.step(rpm[None, :])
            x = features(obs[0], env.TARGET_POS)
            errors.append([abs(x[2]), np.linalg.norm(x[:3]), np.linalg.norm(x[3:6]),
                           np.linalg.norm(x[6:9])])
            raw_return += reward
            if failed or timed_out:
                break
        tail = np.asarray(errors[-window:])
        stable = not failed and np.all(tail[:, 1:] < [.05, np.deg2rad(5), .1])
        rms = np.sqrt(np.mean(tail[:, :3] ** 2, axis=0)) if not failed else [np.nan] * 3
        rows.append(dict(seed=seed, steps=step, failed=int(failed), stable=int(stable),
                         raw_return=raw_return, score=raw_return - FAILURE_COST * (horizon - step),
                         height_rmse_m=rms[0], position_rmse_m=rms[1], attitude_rmse_rad=rms[2]))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
