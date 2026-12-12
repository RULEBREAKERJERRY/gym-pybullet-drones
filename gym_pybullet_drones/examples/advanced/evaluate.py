"""Evaluate saved tracking and formation policies on independent, paired starts."""

import argparse
from pathlib import Path

import numpy as np

from gym_pybullet_drones.examples.advanced.tasks import (
    OUTPUT, TRACKS, FormationAviary, TrackingAviary, formation_actions, motor_rpm, state12,
)
from gym_pybullet_drones.examples.hover_benchmark import write_csv
from gym_pybullet_drones.utils.PettingZooWrapper import PettingZooWrapper


def track_episode(env, gain, variant, seed, trace=None):
    obs, _ = env.reset(seed=seed, options={"reward": variant})
    distances, velocity_errors = [], []
    total = 0.
    for k, goal in enumerate(env.path[:-1]):
        rpm = motor_rpm(env.HOVER_RPM, gain, state12(obs[0]) - goal)
        obs, reward, failed, timed_out, _ = env.step(rpm[None])
        ref = env.path[k + 1]
        err = state12(obs[0]) - ref
        distances.append(np.linalg.norm(err[:3]))
        velocity_errors.append(np.linalg.norm(err[6:9]))
        total += reward
        if trace is not None:
            trace.append(dict(track=env.track, time=(k + 1) / env.CTRL_FREQ, x=obs[0, 0], y=obs[0, 1],
                              z=obs[0, 2], ref_x=ref[0], ref_y=ref[1], ref_z=ref[2]))
        if failed or timed_out:
            break
    return dict(episode_seed=seed, steps=len(distances), completed=int(not failed), reward_sum=total,
                position_rmse_m=np.sqrt(np.mean(np.square(distances))) if not failed else np.nan,
                velocity_rmse_mps=np.sqrt(np.mean(np.square(velocity_errors))) if not failed else np.nan)


def formation_episode(env, gain, seed, trace=None, close_approach=False):
    obs, _ = env.reset(seed=seed, options={"close_approach": close_approach})
    aviary = env.aviary
    errors, hold = [], []
    total = 0.
    while env.agents:
        actions = formation_actions(aviary, obs, gain)
        obs, rewards, terminated, _, _ = env.step(actions)
        total += rewards["drone_0"]
        delta = aviary.pos - aviary.TARGET_POS
        errors.append(delta[:, 2].copy())
        hold.append(np.all(np.linalg.norm(delta, axis=1) < .05)
                    and np.all(np.linalg.norm(aviary.vel, axis=1) < .1)
                    and np.all(np.linalg.norm(aviary.rpy, axis=1) < np.deg2rad(5)))
        if trace is not None:
            trace.append(dict(time=len(errors) / aviary.CTRL_FREQ, height_0=aviary.pos[0, 2],
                              height_1=aviary.pos[1, 2], distance=np.linalg.norm(aviary.pos[0] - aviary.pos[1]),
                              target_0=aviary.TARGET_POS[0, 2], target_1=aviary.TARGET_POS[1, 2]))
    window = 2 * aviary.CTRL_FREQ
    completed = not any(terminated.values())
    rms = np.sqrt(np.mean(np.square(errors[-window:]), axis=0)) if completed else (np.nan, np.nan)
    return dict(episode_seed=seed, steps=len(errors), completed=int(completed),
                success=int(completed and all(hold[-window:])), min_distance_m=aviary.min_distance,
                height_0_rmse_m=rms[0], height_1_rmse_m=rms[1], reward_sum=total)


def evaluate(output, episodes, heights):
    tracking, formation, stress, track_trace, formation_trace = [], [], [], [], []
    starts = range(60000, 60000 + episodes)
    with np.load(output / "policies.npz", allow_pickle=False) as policies:
        seeds, variants = policies["seeds"], policies["variants"]
        gains = policies["tracking"]
        for track in TRACKS:
            env = TrackingAviary(track)
            try:
                for i, seed in enumerate(seeds):
                    for j, variant in enumerate(variants):
                        for start in starts:
                            trace = track_trace if i == 0 and variant == "full" and start == starts[0] else None
                            row = track_episode(env, gains[i, j], variant, start, trace)
                            tracking.append(dict(track=track, variant=variant, train_seed=seed, **row))
            finally:
                env.close()
        env = PettingZooWrapper(FormationAviary(heights))
        try:
            for seed, gain in zip(seeds, policies["formation"]):
                for start in starts:
                    row = formation_episode(env, gain, start)
                    formation.append(dict(train_seed=seed, **row))
                row = formation_episode(env, gain, 0, formation_trace if seed == seeds[0] else None,
                                        close_approach=True)
                stress.append(dict(train_seed=seed, **row))
        finally:
            env.close()
    for name, rows in [("tracking", tracking), ("formation", formation), ("close_approach", stress),
                       ("tracking_trace", track_trace), ("formation_trace", formation_trace)]:
        write_csv(output / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--heights", type=float, nargs=2, default=[1., 1.2])
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    evaluate(args.output, args.episodes, args.heights)
