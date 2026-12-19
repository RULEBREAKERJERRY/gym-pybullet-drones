"""Plot validation curves for hover PPO and the PID reference."""

import json

import matplotlib.pyplot as plt
import numpy as np

from gym_pybullet_drones.course.common import read_rows, result_parser


def plot_validation(output, seeds, pid):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    fig.suptitle("PPO single-drone hover | Local validation (10 fixed starts)")
    columns = ("mean_return", "steady_xyz_mae_m", "success_rate")
    labels = ("Mean episode return", "Steady XYZ MAE (cm)", "Success rate (%)")
    scales = (1, 100, 100)
    for seed in seeds:
        rows = read_rows(output / f"seed_{seed}" / "validation.csv")
        steps = np.array([int(row["steps"]) for row in rows]) / 1000
        for ax, column, scale in zip(axes, columns, scales):
            ax.plot(
                steps,
                [float(row[column]) * scale for row in rows],
                marker="o",
                ms=3,
                label=f"PPO seed {seed}",
            )
    for ax, column, label, scale in zip(axes, columns, labels, scales):
        ax.axhline(pid[column] * scale, color="0.25", ls="--", lw=1, label="PID (validation)")
        ax.set(xlabel="Environment interactions (thousands)", ylabel=label)
        ax.grid(alpha=0.2)
    axes[1].set_yscale("log")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.savefig(output / "learning_curves.png", dpi=180)
    plt.close(fig)


def main():
    root = result_parser(__doc__).parse_args().output
    scores = json.loads((root / "comparison.json").read_text())
    pid = json.loads((root / "pid_validation.json").read_text())
    plot_validation(root, scores["best_validation_by_training_seed"], pid)


if __name__ == "__main__":
    main()
