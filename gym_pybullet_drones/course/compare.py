"""Evaluate PPO seeds against PID and plot local validation curves."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

from gym_pybullet_drones.course.evaluate import VALIDATION_SEEDS, evaluate, load_and_eval, summarize
from gym_pybullet_drones.course.hover import CourseHover, PIDPolicy


METRICS = ("steady_xyz_mae_m", "steady_z_mae_m", "success_rate", "failure_rate", "mean_return")


def plot_validation(output, seeds, pid):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    fig.suptitle("PPO single-drone hover | Local validation (10 fixed starts)")
    columns = ("mean_return", "steady_xyz_mae_m", "success_rate")
    labels = ("Mean episode return", "Steady XYZ MAE (cm)", "Success rate (%)")
    scales = (1, 100, 100)
    for seed in seeds:
        with (output / f"seed_{seed}" / "validation.csv").open() as file:
            rows = list(csv.DictReader(file))
        steps = np.array([int(row["steps"]) for row in rows]) / 1000
        for ax, column, scale in zip(axes, columns, scales):
            ax.plot(steps, [float(row[column]) * scale for row in rows],
                    marker="o", ms=3, label=f"PPO seed {seed}")
    for ax, column, label, scale in zip(axes, columns, labels, scales):
        ax.axhline(pid[column] * scale, color="0.25", ls="--", lw=1,
                   label="PID (validation)")
        ax.set(xlabel="Environment interactions (thousands)", ylabel=label)
        ax.grid(alpha=0.2)
    axes[1].set_yscale("log")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.savefig(output / "learning_curves.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/ppo_hover"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    args = parser.parse_args()
    if len(set(args.seeds)) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("provide at least two distinct training seeds")

    validations = {
        seed: json.loads((args.output / f"seed_{seed}" / "best_validation.json").read_text())
        for seed in args.seeds
    }
    candidate = max(args.seeds, key=lambda seed: (
        validations[seed]["success_rate"], -validations[seed]["steady_xyz_mae_m"],
    ))
    pid = load_and_eval("pid", args.output / "pid")
    ppo = {}
    initialized = {}
    for seed in args.seeds:
        run = args.output / f"seed_{seed}"
        ppo[seed] = load_and_eval(run / "best_model.zip", run / "evaluation")
        config = json.loads((run / "config.json").read_text())
        if config.get("pid_warm_start"):
            initialized[seed] = load_and_eval(
                run / "initial_model.zip", run / "imitation_evaluation",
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
                "mean": mean(ppo[seed][metric] for seed in args.seeds),
                "sample_std": stdev(ppo[seed][metric] for seed in args.seeds),
            }
            for metric in METRICS
        },
    }
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")

    env = CourseHover()
    try:
        pid_validation = summarize(evaluate(PIDPolicy(env), env, VALIDATION_SEEDS))
    finally:
        env.close()
    (args.output / "pid_validation.json").write_text(json.dumps(pid_validation, indent=2) + "\n")
    plot_validation(args.output, args.seeds, pid_validation)
    print(f"Local evaluation complete. Candidate from training seed {candidate}.")


if __name__ == "__main__":
    main()
