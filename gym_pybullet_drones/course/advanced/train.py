"""Transfer a hover BC policy and optionally fine-tune it on both reference paths."""

import json

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from ..common import REWARDS, TEST, VALIDATION_SEEDS
from ..training import WORKERS, fit, load_bc, train_parser, training_params
from .env import CourseTracking
from .evaluate import evaluate, rank


def transfer(source, model):
    """Keep the 12 error channels and start the three new inputs at zero."""
    state = source.policy.state_dict()
    for name in ("policy_net", "value_net"):
        key = f"mlp_extractor.{name}.0.weight"
        state[key] = torch.nn.functional.pad(state[key], (0, 3))
    model.policy.load_state_dict(state)


def parse_args():
    parser = train_parser(__doc__, advanced=True)
    parser.add_argument(
        "--group",
        choices=("BC", *REWARDS),
        required=True,
        help="BC transfers only, A-D train the corresponding reward",
    )
    args = parser.parse_args()
    if args.group == "BC" and any(
        x is not None for x in (args.steps, args.eval_every, args.learning_rate)
    ):
        parser.error("BC only transfers weights; omit PPO training options")
    return args, training_params(parser, args, 1e-5, -3.5)


def main():
    args, params = parse_args()
    output = args.output / args.group / f"seed_{args.seed}"
    source, provenance = load_bc(args.source or args.output / "sources", args.seed)
    config = dict(
        group=args.group,
        seed=args.seed,
        n_envs=WORKERS,
        **params,
        steps=0 if args.group == "BC" else args.steps,
        eval_every=args.eval_every,
        validation=list(VALIDATION_SEEDS),
        test=TEST,
        **provenance,
    )
    env = CourseTracking()
    vec = make_vec_env(
        CourseTracking,
        n_envs=WORKERS,
        seed=args.seed,
        env_kwargs={"group": args.group if args.group in REWARDS else "D"},
    )
    try:
        model = PPO(
            "MlpPolicy", vec, seed=args.seed, device="cpu", tensorboard_log=str(output / "tb"), **params
        )
        transfer(source, model)
        output.mkdir(parents=True, exist_ok=False)
        if args.group == "BC":
            model.save(output / "initial_model")
            (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        else:
            fit(model, output, config, lambda policy: evaluate(policy, env, VALIDATION_SEEDS), rank)
    finally:
        vec.close()
        env.close()


if __name__ == "__main__":
    main()
