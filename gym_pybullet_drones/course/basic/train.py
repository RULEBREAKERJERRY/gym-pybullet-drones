"""Train hover PPO, with optional PID imitation, BC ablation or BC fine-tuning."""

import json
import platform
from importlib.metadata import version

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env

from ..common import BC_GROUPS, REWARDS, VALIDATION_SEEDS
from ..training import WORKERS, fit, load_bc, train_parser, training_params
from .env import CourseHover, PIDPolicy
from .evaluate import evaluate, rank, summarize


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
            rng.permutation(len(x)),
            (len(x) + 255) // 256,
        ):
            predicted = actor.action_net(actor.mlp_extractor.forward_actor(x[batch]))
            error = torch.nn.functional.mse_loss(predicted, y[batch])
            optimizer.zero_grad()
            error.backward()
            optimizer.step()
            error_sum += float(error.detach()) * len(batch)
        history.append(error_sum / len(x))
    (output / "warm_start.json").write_text(
        json.dumps(
            {
                "episodes": len(episode_seeds),
                "samples": len(x),
                "epochs": len(history),
                "episode_seeds": episode_seeds.tolist(),
                "actor_mse": history,
            },
            indent=2,
        )
        + "\n"
    )


def parse_args():
    parser = train_parser(__doc__)
    parser.add_argument("--group", choices=BC_GROUPS, help="BC ablation group A-D")
    parser.add_argument("--action-layout", choices=("motor", "mixed", "attitude"), default="motor")
    parser.add_argument("--pid-warm-start", action="store_true")
    parser.add_argument("--log-std-init", type=float)
    parser.add_argument(
        "--reward-group", choices=REWARDS, default="D",
        help="A position, B +velocity, C +attitude/rates, D full",
    )
    parser.add_argument("--save-half", action="store_true", help="also save best and last at half budget")
    args = parser.parse_args()
    if (args.group is not None) != (args.experiment == "bc"):
        parser.error("--group is required for bc and only valid for bc")
    if (args.source is not None) != (args.experiment == "lr"):
        parser.error("--source is required for lr and only valid for lr")
    if args.experiment != "hover" and args.pid_warm_start:
        parser.error("--pid-warm-start is only supported for hover")
    if args.experiment == "bc" and args.log_std_init is not None:
        parser.error("bc presets determine --log-std-init")
    if (args.pid_warm_start or args.experiment != "hover") and args.action_layout != "motor":
        parser.error("BC experiments require --action-layout motor")
    if args.experiment == "bc":
        args.pid_warm_start, args.log_std_init = BC_GROUPS[args.group]
        rate = 1e-4
    elif args.experiment == "lr":
        if args.learning_rate is None:
            parser.error("lr requires --learning-rate")
        rate = args.learning_rate
        if args.log_std_init is None:
            args.log_std_init = -3.5
    else:
        rate = 1e-4 if args.pid_warm_start else 3e-4
        if args.log_std_init is None:
            args.log_std_init = -3.5 if args.pid_warm_start else -1.5
    params = training_params(parser, args, rate, args.log_std_init)
    if args.save_half and args.steps % (2 * args.eval_every):
        parser.error("--save-half needs a validation checkpoint at the midpoint")
    return args, params


def main():
    args, params = parse_args()
    output = args.output
    if args.group:
        output /= args.group
    if args.source:
        output /= np.format_float_scientific(args.learning_rate, trim="-", exp_digits=1)
    output /= f"seed_{args.seed}"
    config = {
        "algorithm": "SB3 PPO",
        "policy": "MlpPolicy",
        "device": "cpu",
        "seed": args.seed,
        "steps": args.steps,
        "n_envs": WORKERS,
        "torch_threads": 1,
        "action_layout": args.action_layout,
        "reward_group": args.reward_group,
        "save_half": args.save_half,
        "pid_warm_start": args.pid_warm_start or bool(args.source),
        "eval_every": args.eval_every,
        "validation_seeds": VALIDATION_SEEDS,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            name: version(name)
            for name in (
                "numpy",
                "torch",
                "gymnasium",
                "pybullet",
                "stable-baselines3",
            )
        },
        **params,
    }
    env_kwargs = {"action_layout": args.action_layout, "reward_group": args.reward_group}
    env = CourseHover(**env_kwargs)
    vec = make_vec_env(CourseHover, n_envs=WORKERS, seed=args.seed, env_kwargs=env_kwargs)
    try:
        check_env(env)
        logs = str(output / "tensorboard")
        if args.source:
            model, provenance = load_bc(
                args.source,
                args.seed,
                env=vec,
                tensorboard_log=logs,
                learning_rate=args.learning_rate,
                verbose=0,
            )
            config.update(provenance)
            # Changing policy_kwargs alone does not change a loaded Gaussian policy.
            with torch.no_grad():
                model.policy.log_std.fill_(args.log_std_init)
            model.policy.log_std_init = args.log_std_init
            model.policy_kwargs["log_std_init"] = args.log_std_init
            for group in model.policy.optimizer.param_groups:
                group["lr"] = args.learning_rate
        else:
            model = PPO(
                "MlpPolicy", vec, seed=args.seed, device="cpu", tensorboard_log=logs, verbose=1, **params
            )
            model.hover_action_layout = args.action_layout
        output.mkdir(parents=True, exist_ok=False)
        if args.pid_warm_start:
            warm_start_from_pid(model, env, args.seed, output)
        fit(
            model,
            output,
            config,
            lambda policy: summarize(evaluate(policy, env, VALIDATION_SEEDS)),
            rank,
            diagnostics=args.experiment == "lr",
        )
    finally:
        vec.close()
        env.close()


if __name__ == "__main__":
    main()
