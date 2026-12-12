"""Identify hover dynamics, fit feedback gains and log held-out learning curves."""

import argparse
from pathlib import Path

import numpy as np

from gym_pybullet_drones.examples.hover_benchmark import (
    BenchmarkHover, CHECKPOINTS, DEFAULT_OUTPUT, evaluate, fit_gain, identify, write_csv,
)


def train(output, height, seeds):
    from torch.utils.tensorboard import SummaryWriter

    output.mkdir(parents=True, exist_ok=True)
    validation = range(10000, 10012)
    env = BenchmarkHover(height)
    curves, gains, seed_metrics = [], [], []
    tags = ["validation/fixed_horizon_score", "validation/stable_fraction", "validation/raw_return"]
    keys = ["score", "stable", "raw_return"]
    try:
        for seed in seeds:
            inputs, changes = identify(env, np.random.default_rng(seed), CHECKPOINTS[-1])
            metrics = []
            with SummaryWriter(str(output / "tensorboard" / f"seed_{seed}"), purge_step=0) as writer:
                for n in CHECKPOINTS:
                    gain = fit_gain(inputs[:n], changes[:n]) if n else np.zeros((4, 12))
                    rows = evaluate(env, gain, validation)
                    curves.extend(dict(controller="learned", train_seed=seed, training_steps=n, **r) for r in rows)
                    means = [np.mean([row[key] for row in rows]) for key in keys]
                    metrics.append(means)
                    for tag, mean in zip(tags, means):
                        writer.add_scalar(tag, mean, n)
            gains.append(gain)
            seed_metrics.append(metrics)
        pid_rows = evaluate(env, None, validation)
        curves.extend(dict(controller="PID", train_seed="", training_steps=0, **r) for r in pid_rows)
        spread = np.std(seed_metrics, axis=0, ddof=1)
        averages = np.mean(seed_metrics, axis=0)
        with SummaryWriter(str(output / "tensorboard" / "aggregate"), purge_step=0) as writer:
            for i, n in enumerate(CHECKPOINTS):
                for j, (tag, key) in enumerate(zip(tags, keys)):
                    writer.add_scalar(tag + "_mean", averages[i, j], n)
                    writer.add_scalar(tag + "_std", spread[i, j], n)
                    writer.add_scalar(tag + "_pid", np.mean([r[key] for r in pid_rows]), n)
        np.savez(output / "policy.npz", gains=gains, train_seeds=seeds, height=height,
                 ctrl_freq=env.CTRL_FREQ, training_steps=CHECKPOINTS[-1])
        write_csv(output / "learning.csv", curves)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--height", type=float, default=1.)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 43])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2 or min(args.seeds) < 0:
        parser.error("Use at least two distinct nonnegative training seeds to estimate sample SD")
    train(args.output, args.height, args.seeds)
