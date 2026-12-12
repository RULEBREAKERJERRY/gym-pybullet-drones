"""Randomized CF2X hover with fixed motor limits and a motion-based disturbance estimate."""

from pathlib import Path

import numpy as np
import pybullet as p

from gym_pybullet_drones.examples.hover_benchmark import BenchmarkHover, FAILURE_COST, features

OUTPUT = Path("results/robust_hover")
BASE_POLICIES = Path(__file__).resolve().parents[3] / "experiments/hover/policy.npz"
DOMAINS = ("nominal", "wind", "mass", "joint", "stress")


class RandomizedHover(BenchmarkHover):
    def reset(self, *, seed=None, options=None):
        options = options or {}
        obs, info = super().reset(seed=seed, options=options)
        domain = options.get("domain", "joint")
        if domain not in DOMAINS:
            raise ValueError(f"Unknown domain {domain!r}")
        rng = np.random.default_rng(options["domain_seed"]) if "domain_seed" in options else self.np_random
        # Draw the same underlying numbers for every domain to pair the single-factor controls.
        mass_draw, wind_draw, direction, phase, frequency = rng.uniform(size=5)
        mass = .8 + .4 * mass_draw
        peak = .06 * wind_draw
        if domain == "stress":
            # Equal chance of a light/heavy vehicle, outside the training range.
            mass = .65 + .20 * mass_draw if mass_draw < .5 else 1.15 + .20 * mass_draw
            peak = .09 + .03 * wind_draw
        self.mass_scale = mass if domain in ("mass", "joint", "stress") else 1.
        self.peak_force = self.M * self.G * peak if domain in ("wind", "joint", "stress") else 0.
        self.direction = 2 * np.pi * direction
        self.phase = 2 * np.pi * phase
        self.frequency = .18 + .27 * frequency
        body = self.DRONE_IDS[0]
        # reset() has just reloaded the URDF. Scale its base mass and inertia together.
        p.changeDynamics(body, -1, mass=self.M * self.mass_scale,
                         localInertiaDiagonal=np.diag(self.J) * self.mass_scale, physicsClientId=self.CLIENT)
        self.wind_tick = 0
        self.wind_vector = self.peak_force * np.array([np.cos(self.direction), np.sin(self.direction), 0.])
        return obs, info

    def _physics(self, rpm, nth_drone):
        super()._physics(rpm, nth_drone)
        if self.peak_force:
            body = self.DRONE_IDS[nth_drone]
            pos, _ = p.getBasePositionAndOrientation(body, physicsClientId=self.CLIENT)
            angle = 2 * np.pi * self.frequency * self.wind_tick * self.PYB_TIMESTEP + self.phase
            force = self.wind_vector * (.7 + .3 * np.sin(angle))
            p.applyExternalForce(body, -1, force, pos, p.WORLD_FRAME, physicsClientId=self.CLIENT)
        self.wind_tick += 1


def thrust_axis(state):
    return np.asarray(p.getMatrixFromQuaternion(state[3:7])).reshape(3, 3)[:, 2]


def outside_envelope(state):
    return bool(not .25 <= state[2] <= 1.75 or thrust_axis(state)[2] < np.cos(np.deg2rad(20.)))


def rollout(env, gain, strength, start, domain_seed, domain):
    obs, _ = env.reset(seed=start, options={"domain": domain, "domain_seed": domain_seed})
    bias = np.zeros(3)
    tail = []
    total = 0.
    violations = int(outside_envelope(obs[0]))
    horizon = env.CTRL_FREQ * env.EPISODE_LEN_SEC
    for step in range(1, horizon + 1):
        state = obs[0]
        error = features(state, env.TARGET_POS)
        # With yaw zero, horizontal disturbance requires a non-level equilibrium.
        error[3:5] -= strength * np.array([bias[1], -bias[0]]) / env.G
        delta = -gain @ error - strength * bias[2] / env.G
        rpm = np.clip(env.HOVER_RPM * np.sqrt(np.maximum(0., 1 + delta)), 0., env.MAX_RPM)
        obs, reward, failed, timed_out, _ = env.step(rpm[None])
        new = obs[0]
        if strength:
            mean_axis = .5 * (thrust_axis(state) + thrust_axis(new))
            expected = env.G * np.mean((rpm / env.HOVER_RPM)**2) * mean_axis
            expected[2] -= env.G
            residual = (new[10:13] - state[10:13]) / env.CTRL_TIMESTEP - expected
            bias += .15 * (residual - bias)
        violations += int(outside_envelope(new))
        x = features(new, env.TARGET_POS)
        tail.append([np.linalg.norm(x[:3]), abs(x[2]), np.linalg.norm(x[3:6]), np.linalg.norm(x[6:9])])
        total += reward
        if failed or timed_out:
            break
    last = np.asarray(tail[-2 * env.CTRL_FREQ:])
    success = not failed and np.all(last[:, [0, 2, 3]] < [.05, np.deg2rad(5), .1])
    rms = np.sqrt(np.mean(last[:, :2]**2, axis=0)) if not failed else [np.nan, np.nan]
    return dict(start_seed=start, domain_seed=domain_seed, mass_ratio=env.mass_scale,
                wind_peak_n=env.peak_force, wind_direction_rad=env.direction, phase_rad=env.phase,
                frequency_hz=env.frequency, steps=step, success=int(success), completed=int(not failed),
                violated=int(violations > 0), violating_samples=violations, position_rmse_m=rms[0],
                height_rmse_m=rms[1], score=total - FAILURE_COST * (horizon - step))
