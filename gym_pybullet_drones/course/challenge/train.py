"""Continue the best hover checkpoint under configurable wind and mass variation."""

import hashlib
import json

import numpy as np
from stable_baselines3 import PPO

from ..basic.evaluate import evaluate, rank, summarize
from ..common import DOMAINS, domain_name
from ..training import parse_training, train
from .env import FREQ_HZ, GUST, RobustHover


def measure(policy, env, seeds):
    metrics = {}
    for scenario in DOMAINS:
        env.domain = scenario
        scores = summarize(evaluate(policy, env, seeds))
        metrics[scenario + "_mae_m"] = scores["steady_xyz_mae_m"]
        metrics[scenario + "_success"] = scores["success_rate"]
    metrics["steady_xyz_mae_m"] = float(np.mean([metrics[d + "_mae_m"] for d in DOMAINS]))
    metrics["success_rate"] = float(np.mean([metrics[d + "_success"] for d in DOMAINS]))
    return metrics


def resume(args, vec, logs, config):
    """Restore the selected hover policy, including the Adam moments and learned exploration."""
    folder = args.source / f"seed_{args.seed}"
    path = folder / "best_model.zip"
    source = json.loads((folder / "config.json").read_text())
    chosen = json.loads((folder / "best_validation.json").read_text())
    if (source.get("task", "hover") != "hover" or source["seed"] != args.seed
            or source["action_layout"] != "motor"):
        raise ValueError(f"Expected a motor hover checkpoint in {folder}")
    model = PPO.load(path, env=vec, device="cpu", tensorboard_log=logs,
                     learning_rate=args.learning_rate, verbose=0)
    if (model.num_timesteps != chosen["steps"] or model.seed != args.seed
            or any(getattr(model, k) != config[k] for k in ("n_steps", "batch_size", "n_epochs"))):
        raise ValueError(f"Incompatible hover checkpoint: {path}")
    for group in model.policy.optimizer.param_groups:
        group["lr"] = args.learning_rate
    config.update(
        domain=domain_name(args.wind_n, args.mass_fraction),
        source_model=str(path), source_steps=model.num_timesteps,
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        validation_domains=DOMAINS,
        mass_fraction=args.mass_fraction, wind_n=args.wind_n, frequency_hz=FREQ_HZ, gust=GUST,
    )
    return model


def parse_args(argv=None):
    return parse_training("challenge", __doc__, argv)


def main():
    args, params = parse_args()
    train(args, params, RobustHover, measure, rank, resume=resume, env_options={
        "domain": domain_name(args.wind_n, args.mass_fraction),
        "wind_n": args.wind_n, "mass_fraction": args.mass_fraction,
    })


if __name__ == "__main__":
    main()
