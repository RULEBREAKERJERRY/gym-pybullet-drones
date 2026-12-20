"""Reproduce gain selection and check generalization on the report's extra starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from gym_pybullet_drones.course.basic.evaluate import evaluate, summarize
from gym_pybullet_drones.course.challenge.env import RobustHover
from gym_pybullet_drones.course.challenge.integral import IntegralPolicy
from gym_pybullet_drones.course.common import SEEDS, VALIDATION_SEEDS, write_rows

FRESH = [base + i for base in range(7000, 11001, 1000) for i in range(20)]


def check(task):
    root, seed, gain, scenario = task
    torch.set_num_threads(1)
    model = PPO.load(root / f"seed_{seed}" / "best_model.zip", device="cpu")
    env = RobustHover(scenario)
    try:
        policy = IntegralPolicy(model, env.CTRL_FREQ, gain)
        seeds = FRESH if scenario == "stress" else VALIDATION_SEEDS
        rows = evaluate(policy, env, seeds)
        return dict(seed=seed, gain=gain, scenario=scenario, **summarize(rows))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", default=4, type=int)
    args = parser.parse_args()
    root = args.output
    dest = root / "integral"
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        grid = [(root, 11, k, "joint") for k in (.6, 1., 1.4, 1.8, 2.2)]
        tuning = list(pool.map(check, grid))
        write_rows(dest / "gain_validation.csv", tuning)
        best = min(tuning, key=lambda r: (-r["success_rate"], r["steady_xyz_mae_m"]))
        print("Validation choice", best)
        if best["gain"] != 0.6:
            print("Keeping the preset gain of 0.6 for cross-run comparison.")
        rows = list(pool.map(check, [(root, seed, .6, "stress") for seed in SEEDS]))
        write_rows(dest / "fresh_stress.csv", rows)
        for key in ("steady_xyz_mae_m", "success_rate"):
            values = [r[key] for r in rows]
            print(key, np.mean(values), np.std(values, ddof=1))


if __name__ == "__main__":
    main()
