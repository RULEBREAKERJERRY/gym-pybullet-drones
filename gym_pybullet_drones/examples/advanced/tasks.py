"""Reference trajectories and two-agent formation tasks in the PyBullet aviaries."""

from pathlib import Path

import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.envs.MultiHoverAviary import MultiHoverAviary
from gym_pybullet_drones.examples.hover_benchmark import BenchmarkHover, features

OUTPUT = Path("results/advanced_flight")
TRACKS = ("circle", "eight")
EFFORT = .8
# State order: position, attitude, linear velocity, angular velocity.
FULL = np.array([8., 8., 8., .6, .6, .6, 1., 1., 1., 0., 0., 0.])
WEIGHTS = {"full": FULL, "no_velocity": FULL.copy(), "no_tilt": FULL.copy()}
WEIGHTS["no_velocity"][6:9] = 0.
WEIGHTS["no_tilt"][3:5] = 0.
SAFE_DISTANCE = .4


def reference(track, time, phase):
    """One 8 s cycle of position, small-angle acceleration feedforward, and velocity."""
    omega = 2 * np.pi / 8
    angle = omega * np.asarray(time) + phase
    if track == "circle":
        x, y = .45 * np.cos(angle), .45 * np.sin(angle)
        vx, vy = -.45 * omega * np.sin(angle), .45 * omega * np.cos(angle)
        ax, ay = -omega**2 * x, -omega**2 * y
    elif track == "eight":
        x, y = .5 * np.sin(angle), .28 * np.sin(2 * angle)
        vx, vy = .5 * omega * np.cos(angle), .56 * omega * np.cos(2 * angle)
        ax, ay = -omega**2 * x, -4 * omega**2 * y
    else:
        raise ValueError(f"Unknown track {track}")
    zero = np.zeros_like(angle)
    return np.stack([x, y, zero + 1, -ay / 9.8, ax / 9.8, zero,
                     vx, vy, zero, zero, zero, zero], axis=-1)


def state12(obs):
    return np.concatenate((obs[:3], obs[7:16]))


def place(env, i, state):
    body = env.DRONE_IDS[i]
    p.resetBasePositionAndOrientation(body, state[:3], p.getQuaternionFromEuler(state[3:6]),
                                      physicsClientId=env.CLIENT)
    p.resetBaseVelocity(body, state[6:9], state[9:], physicsClientId=env.CLIENT)


def motor_rpm(hover_rpm, gain, error):
    return hover_rpm * np.sqrt(np.maximum(0., 1 - gain @ error))


class TrackingAviary(BenchmarkHover):
    def __init__(self, track):
        super().__init__()
        self.track = track
        self.weights = FULL

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options={"offset": np.zeros(12)})
        self.weights = WEIGHTS[(options or {}).get("reward", "full")]
        phase = self.np_random.uniform(0, 2 * np.pi)
        times = np.arange(self.EPISODE_LEN_SEC * self.CTRL_FREQ + 1) / self.CTRL_FREQ
        self.path = reference(self.track, times, phase)
        perturb = self.np_random.uniform(-1, 1, 12)
        scales = np.repeat([.1, .05, .08, .1], 3)
        place(self, 0, self.path[0] + perturb * scales)
        self._updateAndStoreKinematicInformation()
        return self._computeObs(), info

    def _computeReward(self):
        # step_counter is advanced after the environment scores the new state.
        k = self.step_counter // self.PYB_STEPS_PER_CTRL + 1
        error = state12(self._getDroneStateVector(0)) - self.path[k]
        thrust = (self.last_clipped_action[0] / self.HOVER_RPM)**2 - 1
        return -float(self.weights @ (error**2) + EFFORT * (thrust @ thrust))


class FormationAviary(MultiHoverAviary):
    _actionSpace = CtrlAviary._actionSpace
    _observationSpace = CtrlAviary._observationSpace
    _computeObs = CtrlAviary._computeObs
    _preprocessAction = CtrlAviary._preprocessAction

    def __init__(self, heights=(1., 1.2)):
        if len(heights) != 2 or not np.all((np.asarray(heights) >= .5) & (np.asarray(heights) <= 1.5)):
            raise ValueError("Specify two heights between 0.5 and 1.5 m")
        slots = np.array([[-.4, 0., heights[0]], [.4, 0., heights[1]]])
        super().__init__(num_drones=2, initial_xyzs=slots.copy(), ctrl_freq=48)
        self.TARGET_POS = slots

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        for i, slot in enumerate(self.TARGET_POS):
            delta = self.np_random.uniform(-1, 1, 12)
            delta *= [.12, .18, .32, .08, .08, .18, .22, .18, .18, .2, .2, .2]
            delta[:3] += slot
            if (options or {}).get("close_approach"):
                sign = 2 * i - 1
                delta = np.zeros(12)
                delta[[0, 2, 6]] = [sign * .25, np.mean(self.TARGET_POS[:, 2]), -sign * .18]
            place(self, i, delta)
        self._updateAndStoreKinematicInformation()
        self.min_distance = np.linalg.norm(self.pos[1] - self.pos[0])
        return self._computeObs(), info

    def _physics(self, rpm, nth_drone):
        # Observe the start of each 240 Hz substep, even between control updates.
        if nth_drone == 0:
            xyz = [p.getBasePositionAndOrientation(body, physicsClientId=self.CLIENT)[0] for body in self.DRONE_IDS]
            self.min_distance = min(self.min_distance, np.linalg.norm(np.subtract(*xyz)))
        super()._physics(rpm, nth_drone)

    def _computeReward(self):
        separation = np.linalg.norm(self.pos[1] - self.pos[0])
        self.min_distance = min(self.min_distance, separation)
        return -float(np.sum((self.pos - self.TARGET_POS)**2) + 8 * max(0., .6 - separation)**2)

    def _computeTerminated(self):
        grounded = any(p.getContactPoints(body, self.PLANE_ID, physicsClientId=self.CLIENT)
                       for body in self.DRONE_IDS)
        return bool(self.min_distance < SAFE_DISTANCE or grounded or super()._computeTruncated())

    _computeTruncated = BenchmarkHover._computeTruncated


def formation_actions(aviary, observations, gain):
    """Increase the target gap if the two agents are approaching along the slot axis."""
    left, right = observations["drone_0"], observations["drone_1"]
    projected_gap = right[0] - left[0] + .35 * min(right[10] - left[10], 0.)
    targets = aviary.TARGET_POS.copy()
    targets[:, 0] += np.array([-1., 1.]) * .5 * max(0., .65 - projected_gap)
    return {f"drone_{i}": motor_rpm(aviary.HOVER_RPM, gain, features(observations[f"drone_{i}"], goal))
            for i, goal in enumerate(targets)}
