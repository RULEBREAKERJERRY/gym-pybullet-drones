"""Paired evaluation of PID, unchanged source, and four fine-tuning treatments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from ..basic.env import PIDPolicy
from ..basic.evaluate import evaluate
from ..common import SEEDS, STEPS, TEST, write_rows
from .env import DOMAINS, SCENARIOS, RobustHover

METHODS = ("pid", "source", *DOMAINS)


def cases():
    # Fixed-budget comparisons on the joint test complement validation-selected checkpoints.
    for scenario in SCENARIOS:
        for method in METHODS:
            for seed in ([0] if method == "pid" else SEEDS):
                yield method, seed, "best", scenario
    for method in DOMAINS:
        for seed in SEEDS:
            yield method, seed, "final", "joint"


class TraceHover(RobustHover):
    """Collect positions without changing the base hover evaluation or observations."""
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.initial = obs.copy()
        self.positions = [obs[:3].copy()]
        return obs, info

    def step(self, action):
        obs, *rest = super().step(action)
        self.positions.append(obs[:3].copy())
        return (obs, *rest)


def test_case(args):
    root, (method, seed, stage, scenario) = args
    torch.set_num_threads(1)
    folder = root/method/f"seed_{seed}"
    output = folder/f"test_{stage}"
    output.mkdir(parents=True, exist_ok=True)
    env = TraceHover(scenario)
    try:
        if method == "pid":
            policy = PIDPolicy(env)
        else:
            policy = PPO.load(folder/f"{stage}_model.zip", device="cpu")
            expected = STEPS if stage == "final" else json.loads((folder/"best_validation.json").read_text())["steps"]
            if expected != policy.num_timesteps or seed != policy.seed:
                raise ValueError(folder)
        rows, traces, initial = [], [], []
        for episode_seed in TEST:
            row, = evaluate(policy, env, [episode_seed])
            path = np.pad(np.asarray(env.positions), ((0, 240-row["steps"]), (0, 0)), mode="edge")
            tail = path[-60:]
            rows.append(dict(method=method, seed=seed, stage=stage, scenario=scenario,
                             **env.conditions, **row, steady_xy_mae_m=float(np.abs(tail[:, :2]).mean()),
                             steady_z_bias_m=float(tail[:, 2].mean()),
                             max_tail_distance_m=float(np.linalg.norm(tail, axis=1).max())))
            traces.append(path)
            initial.append(env.initial)
        np.savez_compressed(output/f"{scenario}.npz", errors=traces, initial=initial)
        write_rows(output/f"{scenario}.csv", rows)
    finally:
        env.close()
    return method, seed, stage, scenario


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        for item in pool.map(test_case, [(args.output, case) for case in cases()]):
            print(item, flush=True)
