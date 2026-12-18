"""Continue the paired best hover policies with a 2 x 2 domain ablation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from ..basic.evaluate import evaluate, rank, summarize
from ..common import INTERVAL, SEEDS, STEPS, VALIDATION_SEEDS
from ..training import WORKERS, fit
from .env import DOMAINS, FREQ_HZ, GUST, MASS_SPAN, WIND_N, RobustHover


def measure(policy, env):
    metrics = {}
    for scenario in DOMAINS:
        env.domain = scenario
        scores = summarize(evaluate(policy, env, VALIDATION_SEEDS))
        metrics[scenario + "_mae_m"] = scores["steady_xyz_mae_m"]
        metrics[scenario + "_success"] = scores["success_rate"]
    metrics["steady_xyz_mae_m"] = float(np.mean([metrics[d+"_mae_m"] for d in DOMAINS]))
    metrics["success_rate"] = float(np.mean([metrics[d+"_success"] for d in DOMAINS]))
    return metrics


def train(root, domain, seed):
    source = root / "source" / f"seed_{seed}"
    path = source / "best_model.zip"
    config = json.loads((source / "config.json").read_text())
    chosen = json.loads((source / "best_validation.json").read_text())
    if config["reward_group"] != "A" or config["seed"] != seed or config["action_layout"] != "motor":
        raise ValueError(source)
    run = root / domain / source.name
    run.mkdir(parents=True, exist_ok=False)
    vec = make_vec_env(RobustHover, n_envs=WORKERS, seed=seed, env_kwargs={"domain": domain})
    validation = RobustHover()
    try:
        model = PPO.load(path, env=vec, device="cpu", tensorboard_log=str(run/"tensorboard"), verbose=0)
        if (model.num_timesteps != chosen["steps"] or model.seed != seed or model.learning_rate != 1e-5
                or (model.n_steps, model.batch_size, model.n_epochs) != (512, 256, 5)):
            raise ValueError(path)
        # Continue both networks, learned exploration and Adam state. Only reset the step counter.
        params = dict(seed=seed, domain=domain, source_steps=model.num_timesteps,
                      source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      reward_group="A", n_envs=WORKERS, steps=STEPS, eval_every=INTERVAL,
                      validation_seeds=VALIDATION_SEEDS, validation_domains=DOMAINS,
                      initial_log_std=model.policy.log_std.detach().tolist(), learning_rate=model.learning_rate,
                      mass_fraction=MASS_SPAN, wind_n=WIND_N, frequency_hz=FREQ_HZ, gust=GUST)
        fit(model, run, params, lambda policy: measure(policy, validation), rank, diagnostics=True)
    finally:
        validation.close()
        vec.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--domain", required=True, choices=DOMAINS)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.output, args.domain, args.seed)
