"""Shared CPU PPO training and post-update validation for both tasks."""

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from .common import INTERVAL, STEPS, result_parser, write_rows

WORKERS = 4
PPO_KWARGS = {
    "n_steps": 512,
    "batch_size": 256,
    "n_epochs": 5,
    "learning_rate": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "policy_kwargs": {
        "net_arch": {"pi": [64, 64], "vf": [64, 64]},
        "log_std_init": -1.5,
    },
}


def train_parser(description, *, advanced=False):
    parser = result_parser(
        description, advanced=advanced, default=None if advanced else Path("results/ppo_hover")
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--source", type=Path, help="parent of BC seed directories")
    return parser


def training_params(parser, args, rate, log_std):
    hover = args.experiment == "hover"
    if args.steps is None:
        args.steps = 524288 if hover else STEPS
    if args.eval_every is None:
        args.eval_every = 32768 if hover else INTERVAL
    rollout = WORKERS * PPO_KWARGS["n_steps"]
    if any(n <= 0 or n % rollout for n in (args.steps, args.eval_every)):
        parser.error(f"--steps and --eval-every must be positive multiples of {rollout}")
    rate = args.learning_rate if args.learning_rate is not None else rate
    if not np.isfinite(rate) or rate <= 0 or not np.isfinite(log_std):
        parser.error("expected finite hyperparameters and a positive learning rate")
    torch.set_num_threads(1)
    return dict(
        PPO_KWARGS,
        learning_rate=rate,
        policy_kwargs=dict(PPO_KWARGS["policy_kwargs"], log_std_init=log_std),
    )


def load_bc(source, seed, **kwargs):
    """Verify the pre-PPO hover checkpoint and return it with its provenance."""
    folder = source / f"seed_{seed}"
    path = folder / "initial_model.zip"
    config = json.loads((folder / "config.json").read_text())
    if not config["pid_warm_start"] or config["seed"] != seed or config["action_layout"] != "motor":
        raise ValueError(f"Expected the motor BC baseline for seed {seed}")
    model = PPO.load(path, device="cpu", **kwargs)
    if (
        model.seed != seed
        or model.num_timesteps
        or model.observation_space.shape != (12,)
        or model.policy.optimizer.state
        or not torch.all(model.policy.log_std == -3.5)
        or (model.n_steps, model.batch_size, model.n_epochs) != (512, 256, 5)
    ):
        raise ValueError(f"Unexpected initial state: {path}")
    return model, {
        "source_model": str(path),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


class Validation(BaseCallback):
    """Minimize the task's lexicographic key, excluding the step-zero control."""

    def __init__(self, output, interval, measure, rank, diagnostics, midpoint=None):
        super().__init__()
        self.output, self.interval = output, interval
        self.measure, self.rank = measure, rank
        self.midpoint = midpoint
        self.best = None
        self.history = []
        self.updates = [] if diagnostics else None

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        self.after_update()

    def _on_training_end(self):
        self.after_update(final=True)
        if self.updates is not None:
            write_rows(self.output / "updates.csv", self.updates)

    def after_update(self, final=False):
        # SB3 has finished training the previous rollout before this callback.
        if self.num_timesteps and self.updates is not None:
            values = self.logger.name_to_value
            fields = ("learning_rate", "approx_kl", "clip_fraction", "std", "value_loss", "entropy_loss")
            row = {key: float(values["train/" + key]) for key in fields}
            row["steps"] = self.num_timesteps
            row["optimizer_lr"] = self.model.policy.optimizer.param_groups[0]["lr"]
            if (
                row["optimizer_lr"] != self.model.learning_rate
                or not np.isfinite(list(row.values())).all()
            ):
                raise ValueError(f"Invalid update: {row}")
            self.updates.append(row)
        if not final and self.num_timesteps % self.interval:
            return
        metrics = self.measure(self.model)
        entry = dict(steps=self.num_timesteps, **metrics)
        self.history.append(entry)
        key = self.rank(metrics)
        if not self.num_timesteps:
            self.model.save(self.output / "initial_model")
        elif self.best is None or key < self.best:
            self.best = key
            self.model.save(self.output / "best_model")
            (self.output / "best_validation.json").write_text(json.dumps(entry, indent=2) + "\n")
        if self.num_timesteps == self.midpoint:
            self.model.save(self.output / "half_final_model")
            shutil.copyfile(self.output / "best_model.zip", self.output / "half_best_model.zip")
            shutil.copyfile(self.output / "best_validation.json", self.output / "half_best_validation.json")
        for name, value in metrics.items():
            self.logger.record("validation/" + name, value)
        self.logger.dump(self.num_timesteps)
        write_rows(self.output / "validation.csv", self.history)
        print(entry, flush=True)


def fit(model, output, config, measure, rank, *, diagnostics=False):
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    midpoint = config["steps"] // 2 if config.get("save_half") else None
    callback = Validation(output, config["eval_every"], measure, rank, diagnostics, midpoint)
    start = time.perf_counter()
    model.learn(config["steps"], callback=callback, log_interval=8)
    timing = {"seconds": time.perf_counter() - start, "completed_steps": model.num_timesteps}
    model.save(output / "final_model")
    (output / "runtime.json").write_text(json.dumps(timing, indent=2) + "\n")
