"""Train a reproducible CPU PPO baseline for single-drone hover."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env

from gym_pybullet_drones.course.evaluate import VALIDATION_SEEDS, evaluate, summarize, write_rows
from gym_pybullet_drones.course.hover import CourseHover, PIDPolicy


PPO_KWARGS = dict(
    n_steps=512, batch_size=256, n_epochs=5, learning_rate=0.0003,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
    vf_coef=0.5, max_grad_norm=0.5, policy_kwargs=dict(
        net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=-1.5,
    ),
)


def warm_start_from_pid(model, env, seed, output):
    """Fit the actor mean to successful PID trajectories before PPO updates."""
    rng = np.random.default_rng(seed)
    pid = PIDPolicy(env)
    states, targets = [], []
    episode_seeds = rng.integers(100_000, 2**31, size=64)
    for episode_seed in episode_seeds:
        obs, _ = env.reset(seed=int(episode_seed))
        pid.reset()
        for step in range(env.CTRL_FREQ * env.EPISODE_LEN_SEC):
            action, _ = pid.predict(obs)
            # Keep each transient step and subsample the long settled portion.
            if step < 60 or step % 6 == 0:
                states.append(obs)
                targets.append(action)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    x, y = torch.as_tensor(np.array(states)), torch.as_tensor(np.array(targets))
    actor = model.policy
    optimizer = torch.optim.Adam(
        list(actor.mlp_extractor.policy_net.parameters()) + list(actor.action_net.parameters()),
        lr=0.001,
    )
    history = []
    for _ in range(60):
        error_sum = 0.0
        for batch in np.array_split(
            rng.permutation(len(x)), (len(x) + 255) // 256,
        ):
            predicted = actor.action_net(actor.mlp_extractor.forward_actor(x[batch]))
            error = torch.nn.functional.mse_loss(predicted, y[batch])
            optimizer.zero_grad()
            error.backward()
            optimizer.step()
            error_sum += float(error.detach()) * len(batch)
        history.append(error_sum / len(x))
    (output / "warm_start.json").write_text(json.dumps({
        "episodes": len(episode_seeds), "samples": len(x), "epochs": len(history),
        "episode_seeds": episode_seeds.tolist(), "actor_mse": history,
    }, indent=2) + "\n")


class HoverValidation(BaseCallback):
    def __init__(self, env, output, interval):
        super().__init__()
        self.env = env
        self.output = output
        self.interval = interval
        self.history = []
        self.best_key = None

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        # Rollout boundaries occur after the preceding PPO update.
        if self.num_timesteps % self.interval == 0:
            self.validate()

    def _on_training_end(self):
        if self.history[-1]["steps"] != self.num_timesteps:
            self.validate()
        self.logger.dump(self.num_timesteps)

    def validate(self):
        metrics = summarize(evaluate(self.model, self.env, VALIDATION_SEEDS))
        entry = {"steps": self.num_timesteps, **metrics}
        self.history.append(entry)
        key = (metrics["success_rate"], -metrics["steady_xyz_mae_m"])
        if self.num_timesteps == 0:
            self.model.save(self.output / "initial_model")
        elif self.best_key is None or key > self.best_key:
            self.best_key = key
            self.model.save(self.output / "best_model")
            (self.output / "best_validation.json").write_text(json.dumps(entry, indent=2) + "\n")
        for key, value in metrics.items():
            self.logger.record(f"validation/{key}", value)
        write_rows(self.output / "validation.csv", self.history)
        print(f"Validation {self.num_timesteps}: success={metrics['success_rate']:.0%}, "
              f"XYZ MAE={metrics['steady_xyz_mae_m']:.4f} m", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=524288)
    parser.add_argument("--eval-every", type=int, default=32768)
    parser.add_argument("--action-layout", choices=("motor", "mixed", "attitude"), default="motor")
    parser.add_argument("--pid-warm-start", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/ppo_hover"))
    args = parser.parse_args()
    workers = 4
    rollout = workers * PPO_KWARGS["n_steps"]
    if args.steps <= 0 or args.steps % rollout or args.eval_every <= 0 or args.eval_every % rollout:
        parser.error(f"--steps and --eval-every must be positive multiples of {rollout}")
    if args.pid_warm_start and args.action_layout != "motor":
        parser.error("--pid-warm-start requires --action-layout motor")
    ppo_kwargs = PPO_KWARGS
    if args.pid_warm_start:
        policy_kwargs = dict(PPO_KWARGS["policy_kwargs"], log_std_init=-3.5)
        ppo_kwargs = dict(PPO_KWARGS, learning_rate=0.0001, policy_kwargs=policy_kwargs)
    torch.set_num_threads(1)
    output = args.output / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=False)
    config = {
        "algorithm": "SB3 PPO", "policy": "MlpPolicy", "device": "cpu",
        "seed": args.seed, "steps": args.steps, "n_envs": workers, "torch_threads": 1,
        "action_layout": args.action_layout, "pid_warm_start": args.pid_warm_start,
        "eval_every": args.eval_every, "validation_seeds": VALIDATION_SEEDS,
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {name: version(name) for name in (
            "numpy", "torch", "gymnasium", "pybullet", "stable-baselines3",
        )},
        **ppo_kwargs,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    env_kwargs = {"action_layout": args.action_layout}
    eval_env = CourseHover(**env_kwargs)
    train_env = make_vec_env(CourseHover, n_envs=workers, seed=args.seed, env_kwargs=env_kwargs)
    try:
        check_env(eval_env)
        model = PPO("MlpPolicy", train_env, seed=args.seed, device="cpu",
                    tensorboard_log=str(output / "tensorboard"), verbose=1, **ppo_kwargs)
        model.hover_action_layout = args.action_layout
        start = time.perf_counter()
        if args.pid_warm_start:
            warm_start_from_pid(model, eval_env, args.seed, output)
        model.learn(args.steps, callback=HoverValidation(eval_env, output, args.eval_every),
                    log_interval=8)
        elapsed = time.perf_counter() - start
        model.save(output / "final_model")
        (output / "runtime.json").write_text(json.dumps(
            {"seconds": elapsed, "completed_steps": model.num_timesteps}, indent=2,
        ) + "\n")
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
