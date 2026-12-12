"""Fit task-specific controllers from matched data and log validation in TensorBoard."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from gym_pybullet_drones.examples.advanced.evaluate import formation_episode, track_episode
from gym_pybullet_drones.examples.advanced.tasks import EFFORT, OUTPUT, TRACKS, WEIGHTS, FormationAviary, TrackingAviary
from gym_pybullet_drones.examples.hover_benchmark import BenchmarkHover, fit_gain, identify, write_csv
from gym_pybullet_drones.utils.PettingZooWrapper import PettingZooWrapper


def train(output, seeds):
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = (24, 64, 256)
    starts = range(50000, 50003)
    curves, tracking, formation = [], [], []
    with ExitStack() as stack:
        sampler = BenchmarkHover()
        stack.callback(sampler.close)
        environments = {}
        for name in TRACKS:
            environments[name] = TrackingAviary(name)
            stack.callback(environments[name].close)
        team = PettingZooWrapper(FormationAviary())
        stack.callback(team.close)
        for seed in seeds:
            x, dx = identify(sampler, np.random.default_rng(seed), checkpoints[-1])
            with SummaryWriter(str(output / "tensorboard" / f"seed_{seed}"), purge_step=0,
                               filename_suffix=".advanced") as writer:
                for n in checkpoints:
                    metrics = {}
                    gains = []
                    for variant, weights in WEIGHTS.items():
                        gain = fit_gain(x[:n], dx[:n], weights, EFFORT)
                        gains.append(gain)
                        for name, env in environments.items():
                            runs = [track_episode(env, gain, variant, s) for s in starts]
                            tag = f"{name}/{variant}"
                            metrics[tag + "/completion"] = np.mean([r["completed"] for r in runs])
                            metrics[tag + "/reward"] = np.mean([r["reward_sum"] for r in runs])
                            completed = [r["position_rmse_m"] for r in runs if r["completed"]]
                            metrics[tag + "/rmse_m"] = np.mean(completed) if completed else np.nan
                    shared_gain = fit_gain(x[:n], dx[:n])
                    runs = [formation_episode(team, shared_gain, s) for s in starts]
                    metrics["formation/success"] = np.mean([r["success"] for r in runs])
                    metrics["formation/min_distance_m"] = min(r["min_distance_m"] for r in runs)
                    for tag, val in metrics.items():
                        writer.add_scalar(tag, val, n)
                    curves.append(dict(train_seed=seed, transitions=n, **metrics))
            tracking.append(gains)
            formation.append(shared_gain)
    np.savez(output / "policies.npz", seeds=seeds, variants=list(WEIGHTS), tracking=tracking, formation=formation)
    write_csv(output / "validation.csv", curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 43])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2 or min(args.seeds) < 0:
        parser.error("Specify at least two distinct nonnegative training seeds")
    train(args.output, args.seeds)
