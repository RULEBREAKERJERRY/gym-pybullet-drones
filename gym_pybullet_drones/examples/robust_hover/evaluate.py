"""Pair three controllers on identical starts, masses and gusts in five domains."""

import argparse
from pathlib import Path

import numpy as np

from gym_pybullet_drones.examples.hover_benchmark import write_csv
from gym_pybullet_drones.examples.robust_hover.task import DOMAINS, OUTPUT, RandomizedHover, rollout


def evaluate(output, episodes):
    with np.load(output / "policies.npz") as saved:
        seeds, gains, strengths = saved["seeds"], saved["gains"], saved["strengths"]
        domains = list(saved["train_domains"])
    env = RandomizedHover()
    rows = []
    try:
        for seed, gain, fitted in zip(seeds, gains, strengths):
            policies = {"baseline": 0., "nominal_fit": fitted[domains.index("nominal")],
                        "randomized_fit": fitted[domains.index("joint")]}
            for domain in DOMAINS:
                for i in range(episodes):
                    # Identical fitted gains represent the same deterministic trajectory.
                    trials = {k: rollout(env, gain, k, 81000 + i, 91000 + i, domain)
                              for k in sorted(set(policies.values()))}
                    for name, strength in policies.items():
                        rows.append(dict(train_seed=seed, policy=name, strength=strength,
                                         domain=domain, **trials[strength]))
    finally:
        env.close()
    write_csv(output / "test.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--episodes", type=int, default=16)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    evaluate(args.output, args.episodes)
