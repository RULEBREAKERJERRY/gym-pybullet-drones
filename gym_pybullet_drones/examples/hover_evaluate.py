"""Evaluate saved hover gains and stock PID on paired, held-out starting states."""

import argparse
from pathlib import Path

import numpy as np

from gym_pybullet_drones.examples.hover_benchmark import BenchmarkHover, DEFAULT_OUTPUT, evaluate, write_csv


def test_policies(output, episodes):
    with np.load(output / "policy.npz") as policy:
        gains, seeds = policy["gains"], policy["train_seeds"]
        env = BenchmarkHover(height=policy["height"].item())
    starts = range(30000, 30000 + episodes)
    final = []
    try:
        for train_seed, gain in zip(seeds, gains):
            final.extend(dict(controller="learned", train_seed=train_seed, **r) for r in evaluate(env, gain, starts))
        final.extend(dict(controller="PID", train_seed="", **r) for r in evaluate(env, None, starts))
        write_csv(output / "test.csv", final)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--test-episodes", type=int, default=64)
    args = parser.parse_args()
    if args.test_episodes < 1:
        parser.error("--test-episodes must be positive")
    test_policies(args.output, args.test_episodes)
