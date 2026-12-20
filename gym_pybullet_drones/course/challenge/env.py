"""CF2X hover with independently switchable horizontal force and mass uncertainty."""
import numpy as np
import pybullet as p

from ..basic.env import CourseHover
from ..common import DOMAINS, MASS_SPAN, WIND_N

SCENARIOS = (*DOMAINS, "stress")
GUST = 0.35
FREQ_HZ = (0.5, 1.0)


class RobustHover(CourseHover):
    """Keep nominal motor calibration and 12 observations for every domain."""

    def __init__(self, domain="clean", *, wind_n=WIND_N, mass_fraction=MASS_SPAN,
                 velocity_scale=1.0, attitude_scale=1.0):
        if domain not in SCENARIOS:
            raise ValueError(domain)
        if not np.isfinite(wind_n) or wind_n < 0 or not 0 <= mass_fraction < 1:
            raise ValueError("Invalid wind or mass range")
        if domain == "stress" and mass_fraction >= 0.5:
            raise ValueError("Stress testing doubles the mass range and requires mass_fraction < 0.5")
        self.max_wind_n = wind_n
        self.mass_fraction = mass_fraction
        self.domain = domain
        super().__init__(velocity_scale=velocity_scale, attitude_scale=attitude_scale)
        self.times = np.arange(self.PYB_FREQ * self.EPISODE_LEN_SEC) / self.PYB_FREQ

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        # Independent stream for disturbances, preserving the base hover reset sequence.
        if seed is not None or not hasattr(self, "disturbance_rng"):
            self.disturbance_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(81,)))
        rng = self.disturbance_rng
        # Always sample the same variables to pair the marginal and joint experiments.
        offset = float(rng.uniform(-1, 1))
        force = float(rng.uniform())
        theta, phase = rng.uniform(0, 2*np.pi, 2)
        freq = float(rng.uniform(*FREQ_HZ))
        if self.domain == "stress":
            offset += 1 if offset >= 0 else -1
            force += 1
        self.mass_ratio = 1 + (self.mass_fraction*offset if self.domain in ("mass", "joint", "stress") else 0)
        self.wind_n = self.max_wind_n*force if self.domain in ("wind", "joint", "stress") else 0.
        body = int(self.DRONE_IDS[0])
        nominal = p.getDynamicsInfo(body, -1, physicsClientId=self.CLIENT)
        if self.mass_ratio != 1:
            # Isolate mass. Bullet may recompute inertia if not specified explicitly.
            p.changeDynamics(body, -1, mass=self.M*self.mass_ratio, localInertiaDiagonal=nominal[2],
                             physicsClientId=self.CLIENT)
        actual = p.getDynamicsInfo(body, -1, physicsClientId=self.CLIENT)
        if abs(actual[0] - self.M*self.mass_ratio) > 1e-10 or nominal[2] != actual[2]:
            raise ValueError("Unexpected mass or inertia in simulator")
        self.conditions = dict(mass_kg=actual[0], wind_n=self.wind_n, direction_rad=float(theta),
                               frequency_hz=freq, phase_rad=float(phase))
        self.tick = 0
        if self.wind_n:
            magnitudes = self.wind_n * (1 + GUST*np.sin(2*np.pi*freq*self.times + phase))
            self.forces = (magnitudes[:, None]*[np.cos(theta), np.sin(theta), 0.]).tolist()
        return obs, info

    def _physics(self, rpm, nth_drone):
        super()._physics(rpm, nth_drone)
        if self.wind_n:
            body = int(self.DRONE_IDS[nth_drone])
            xyz, _ = p.getBasePositionAndOrientation(body, physicsClientId=self.CLIENT)
            p.applyExternalForce(body, -1, self.forces[self.tick], xyz, p.WORLD_FRAME,
                                 physicsClientId=self.CLIENT)
        self.tick += 1


class IntegralHover(RobustHover):
    """Append bounded error history once per control step, outside reward computation."""

    def _observationSpace(self):
        from gymnasium.spaces import Box
        return Box(-np.inf, np.inf, shape=(15,), dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.integral = np.zeros(3)
        return self.augment(obs), info

    def augment(self, obs):
        # Match the 1.5 s delay of the fixed controller. Units before scaling: m*s.
        if self.tick >= round(1.5 * self.PYB_FREQ):
            self.integral = np.clip(self.integral + self.CTRL_TIMESTEP * obs[:3], -.30, .30)
        return np.concatenate((obs, (self.integral / .30).astype(np.float32)))

    def step(self, action):
        obs, *rest = super().step(action)
        return (self.augment(obs), *rest)
