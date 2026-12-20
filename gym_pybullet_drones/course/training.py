"""Shared CPU PPO training and post-update validation for all course tasks."""

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from importlib.util import find_spec

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env

from .common import (
    ROLLOUT_STEPS, VALIDATION_SEEDS, WORKERS, training_options, validate_training, write_rows,
)

PPO_KWARGS = {
    "n_steps": ROLLOUT_STEPS,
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


def parse_training(task, description, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.set_defaults(task=task)
    training_options(parser, task=task)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    validate_training(parser, args)
    if args.learning_rate is None:
        args.learning_rate = 1e-5 if args.source else 3e-4
    if args.log_std_init is None and task != "challenge":
        args.log_std_init = -3.5 if args.source or args.bc else -1.5
    params = dict(
        PPO_KWARGS,
        learning_rate=args.learning_rate,
        policy_kwargs=dict(PPO_KWARGS["policy_kwargs"], log_std_init=args.log_std_init),
    )
    return args, params


def load_bc(source, seed):
    """Verify the pre-PPO hover checkpoint and return it with its provenance."""
    folder = source / f"seed_{seed}"
    path = folder / "initial_model.zip"
    config = json.loads((folder / "config.json").read_text())
    if config.get("task", "hover") != "hover" or config["steps"] != 0 or config["seed"] != seed or config["action_layout"] != "motor":
        raise ValueError(f"Expected the motor BC baseline for seed {seed}")
    model = PPO.load(path, device="cpu")
    if (
        model.seed != seed
        or model.num_timesteps
        or model.observation_space.shape != (12,)
        or model.policy.optimizer.state
        or not torch.isfinite(model.policy.log_std).all()
        or not torch.all(model.policy.log_std == config["policy_kwargs"]["log_std_init"])
        or (model.n_steps, model.batch_size, model.n_epochs) != (512, 256, 5)
    ):
        raise ValueError(f"Unexpected initial state: {path}")
    return model, {
        "source_model": str(path),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


class Validation(BaseCallback):
    """Minimize the task's lexicographic key, optionally including step zero."""

    def __init__(self, output, interval, measure, rank, diagnostics, *, include_initial=False):
        super().__init__()
        self.output, self.interval = output, interval
        self.measure, self.rank = measure, rank
        self.include_initial = include_initial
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
        if (self.num_timesteps or self.include_initial) and (self.best is None or key < self.best):
            self.best = key
            self.model.save(self.output / "best_model")
            (self.output / "best_validation.json").write_text(json.dumps(entry, indent=2) + "\n")
        for name, value in metrics.items():
            self.logger.record("validation/" + name, value)
        self.logger.dump(self.num_timesteps)
        write_rows(self.output / "validation.csv", self.history)
        print(entry, flush=True)


def fit(model, output, config, measure, rank, *, diagnostics=False):
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    callback = Validation(output, config["eval_every"], measure, rank, diagnostics,
                          include_initial=config.get("include_initial", False))
    start = time.perf_counter()
    model.learn(config["steps"], callback=callback, log_interval=8)
    timing = {"seconds": time.perf_counter() - start, "completed_steps": model.num_timesteps}
    model.save(output / "final_model")
    (output / "runtime.json").write_text(json.dumps(timing, indent=2) + "\n")


def train(args, params, env_class, measure, rank, initialize=None, *, resume=None, env_options=None):
    """Create one seed directory, initialize the policy and run the shared PPO loop."""
    torch.set_num_threads(1)
    output = args.output / f"seed_{args.seed}"
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    config = dict(
        task=args.task, algorithm="SB3 PPO", policy="MlpPolicy", device="cpu",
        seed=args.seed, steps=args.steps or 0, eval_every=args.eval_every,
        validation_seeds=VALIDATION_SEEDS, n_envs=WORKERS, torch_threads=1,
        action_layout=args.action_layout, bc=args.bc,
        velocity_scale=args.velocity_scale, attitude_scale=args.attitude_scale,
        python=platform.python_version(), platform=platform.platform(),
        versions={name: version(name) for name in
                  ("numpy", "torch", "gymnasium", "pybullet", "stable-baselines3")},
        **params,
    )
    options = dict(velocity_scale=args.velocity_scale, attitude_scale=args.attitude_scale)
    if args.task == "hover":
        options["action_layout"] = args.action_layout
    # Keep validation conditions identical across disturbance ablations.
    env = env_class(**options)
    vec = make_vec_env(env_class, n_envs=WORKERS, seed=args.seed, env_kwargs={**options, **(env_options or {})})
    try:
        check_env(env)
        logs = str(output / "tensorboard") if find_spec("tensorboard") else None
        source = None
        if resume is not None:
            model = resume(args, vec, logs, config)
        else:
            if args.source:
                source, provenance = load_bc(args.source, args.seed)
                config.update(provenance)
            model = PPO("MlpPolicy", vec, seed=args.seed, device="cpu", tensorboard_log=logs, **params)
        output.mkdir(parents=True, exist_ok=False)
        if initialize is not None:
            config.update(initialize(model, source, env, args, output) or {})
        if args.source and args.log_std_init is not None:
            with torch.no_grad():
                model.policy.log_std.fill_(args.log_std_init)
            model.policy_kwargs["log_std_init"] = args.log_std_init
            model.policy.log_std_init = args.log_std_init
        if resume is not None:
            config["initial_log_std"] = model.policy.log_std.detach().tolist()
        if args.bc:
            model.save(output / "initial_model")
            (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        else:
            fit(model, output, config, lambda policy: measure(policy, env, VALIDATION_SEEDS),
                rank, diagnostics=bool(args.source))
    finally:
        vec.close()
        env.close()
