"""Compare hover PPO against PID and, when present, the initial BC policy."""

import json
from statistics import mean, stdev

from ..common import SEEDS, VALIDATION_SEEDS, result_parser
from .env import CourseHover, PIDPolicy
from .evaluate import evaluate, load_and_eval, rank, summarize

HOVER_METRICS = ("steady_xyz_mae_m", "steady_z_mae_m", "success_rate", "failure_rate", "mean_return")


def compare_hover(output, seeds):
    configs = {
        seed: json.loads((output / f"seed_{seed}" / "config.json").read_text())
        for seed in seeds
    }
    reward_options = {
        key: configs[seeds[0]].get(key, 1.0)
        for key in ("velocity_scale", "attitude_scale")
    }
    if any(
        cfg.get(key, 1.0) != value
        for cfg in configs.values()
        for key, value in reward_options.items()
    ):
        raise ValueError("Hover learning curves require the same reward weights for all training seeds")

    validations = {
        seed: json.loads((output / f"seed_{seed}" / "best_validation.json").read_text())
        for seed in seeds
    }
    candidate = min(seeds, key=lambda seed: rank(validations[seed]))
    pid = load_and_eval("pid", output / "pid")
    ppo = {}
    initialized = {}
    for seed in seeds:
        run = output / f"seed_{seed}"
        ppo[seed] = load_and_eval(run / "best_model.zip", run / "evaluation")
        if configs[seed].get("source_model"):
            initialized[seed] = load_and_eval(
                run / "initial_model.zip",
                run / "imitation_evaluation",
            )
    result = {
        "protocol": "local_holdout",
        "candidate_seed_chosen_on_validation": candidate,
        "candidate_checkpoint_steps": validations[candidate]["steps"],
        "candidate_checkpoint_path": f"seed_{candidate}/best_model.zip",
        "best_validation_by_training_seed": validations,
        "heldout_pid": pid,
        "heldout_ppo_by_training_seed": ppo,
        "heldout_imitation_only_by_training_seed": initialized,
        "heldout_ppo_across_training_seeds": {
            metric: {
                "mean": mean(ppo[seed][metric] for seed in seeds),
                "sample_std": stdev(ppo[seed][metric] for seed in seeds),
            }
            for metric in HOVER_METRICS
        },
    }
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")

    env = CourseHover(**reward_options)
    try:
        pid_validation = summarize(evaluate(PIDPolicy(env), env, VALIDATION_SEEDS))
    finally:
        env.close()
    (output / "pid_validation.json").write_text(json.dumps(pid_validation, indent=2) + "\n")
    print(f"Local evaluation complete. Candidate from training seed {candidate}.")


def main():
    parser = result_parser(__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("provide at least two distinct training seeds")
    compare_hover(args.output, args.seeds)


if __name__ == "__main__":
    main()
