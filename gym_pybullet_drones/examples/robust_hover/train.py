"""Fit disturbance compensation on nominal or randomized rollouts with matched budgets."""

import argparse
from pathlib import Path

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from gym_pybullet_drones.examples.hover_benchmark import write_csv
from gym_pybullet_drones.examples.robust_hover.task import BASE_POLICIES, OUTPUT, RandomizedHover, rollout

STRENGTHS = np.array([0., .5, 1., 1.25])
TRAIN_DOMAINS = ("nominal", "joint")


def train(output, base):
    output.mkdir(parents=True, exist_ok=True)
    with np.load(base) as saved:
        gains, seeds = saved["gains"], saved["train_seeds"]
    env = RandomizedHover()
    selected, curves = [], []
    try:
        for seed, gain in zip(seeds, gains):
            rng = np.random.default_rng(seed)
            # Use disjoint seed intervals for training, validation and test.
            pairs = rng.integers(0, 40000, size=(8, 2))
            fitted = []
            with SummaryWriter(str(output / "tensorboard" / f"seed_{seed}"), purge_step=0,
                               filename_suffix=".robust") as writer:
                for domain in TRAIN_DOMAINS:
                    totals = np.zeros(len(STRENGTHS))
                    for n, (start, disturbance) in enumerate(pairs, start=1):
                        for j, strength in enumerate(STRENGTHS):
                            totals[j] += rollout(env, gain, strength, int(start), int(disturbance), domain)["score"]
                        if n in (1, 2, 4, 8):
                            chosen = STRENGTHS[np.argmax(totals)]
                            val = [rollout(env, gain, chosen, k, k + 100, "joint") for k in range(71000, 71004)]
                            row = dict(train_seed=seed, train_domain=domain, training_rollouts=n * len(STRENGTHS),
                                       strength=chosen, train_score=max(totals) / n,
                                       validation_score=np.mean([r["score"] for r in val]),
                                       validation_success=np.mean([r["success"] for r in val]))
                            curves.append(row)
                            for key in ("strength", "train_score", "validation_score", "validation_success"):
                                writer.add_scalar(f"{domain}/{key}", row[key], n * len(STRENGTHS))
                    fitted.append(chosen)
            selected.append(fitted)
    finally:
        env.close()
    write_csv(output / "training.csv", curves)
    np.savez(output / "policies.npz", gains=gains, seeds=seeds, strengths=selected, train_domains=TRAIN_DOMAINS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--base", type=Path, default=BASE_POLICIES)
    args = parser.parse_args()
    train(args.output, args.base)
