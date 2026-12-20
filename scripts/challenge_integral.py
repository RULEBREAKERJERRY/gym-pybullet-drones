"""Paired evaluation of frozen PPO with and without integral compensation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gym_pybullet_drones.course.challenge.compare import check_pairing, scores
from gym_pybullet_drones.course.challenge.evaluate import SCENARIOS, test_case, training_domain
from gym_pybullet_drones.course.common import SEEDS, read_rows, write_rows


def run(task):
    root, dest, seed, scenario = task
    folder = f"seed_{seed}"
    case = ("integral", seed, "best", scenario)
    return test_case((root / folder, case), integral_output=dest / folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="evaluated challenge run")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--tensorboard", action="store_true", help="export existing PPO CSV logs")
    args = parser.parse_args()
    root = args.output
    dest = root / "integral"
    tasks = [(root, dest, seed, scenario) for scenario in SCENARIOS for seed in SEEDS]
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(run, tasks):
            print(result, flush=True)
    summarize(root, dest)
    if args.tensorboard:
        export_logs(root, dest)


def export_logs(root, dest):
    from torch.utils.tensorboard import SummaryWriter

    for seed in SEEDS:
        folder = f"seed_{seed}"
        with SummaryWriter(str(dest / "tensorboard" / folder)) as writer:
            for name in ("updates", "validation"):
                for row in read_rows(root / folder / f"{name}.csv"):
                    step = int(row.pop("steps"))
                    for key, value in row.items():
                        writer.add_scalar(f"{name}/{key}", float(value), step)


def summarize(root, dest):
    import matplotlib.pyplot as plt

    paired, details, summary = {}, [], []
    methods = {"PID": root / "pid", training_domain(root): root, "PPO + I": dest}
    for method, folder in methods.items():
        for scenario in SCENARIOS:
            group = []
            for seed in ([0] if method == "PID" else SEEDS):
                test = folder / f"seed_{seed}" / "test_best"
                rows = read_rows(test / f"{scenario}.csv")
                with np.load(test / f"{scenario}.npz") as data:
                    check_pairing(rows, data["errors"], data["initial"], scenario, paired)
                group.append(scores(rows))
                details.append(dict(method=method, scenario=scenario, seed=seed, **group[-1]))
            row = dict(method=method, scenario=scenario, models=len(group))
            for key in group[0]:
                values = [r[key] for r in group]
                row[key] = np.mean(values)
                row[key + "_sd"] = np.std(values, ddof=1) if len(group) > 1 else None
            summary.append(row)
    write_rows(dest / "summary.csv", summary)
    write_rows(dest / "by_seed.csv", details)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, key, title in zip(axes, ("xyz_cm", "success_pct"), ("Steady XYZ MAE (cm)", "Success (%)")):
        for i, method in enumerate(methods):
            rows = [r for r in summary if r["method"] == method]
            ax.bar(np.arange(len(rows)) + (i-1)*.25, [r[key] for r in rows], .25,
                   yerr=[r[key+"_sd"] or 0 for r in rows], label=method, capsize=3,
                   color=["#778899", "#d87830", "#008575"][i])
        ax.set_xticks(range(len(SCENARIOS)), SCENARIOS)
        ax.set_title(title)
    axes[0].legend()
    fig.savefig(dest / "overview.png", dpi=180)
    plt.close(fig)

    # These are the frozen policy's original training logs, before compensation.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, name, key, title in (
        (axes[0], "updates", "value_loss", "PPO value loss"),
        (axes[1], "validation", "joint_mae_m", "Joint validation MAE (cm)"),
    ):
        curves = []
        for seed in SEEDS:
            rows = read_rows(root / f"seed_{seed}" / f"{name}.csv")
            steps = [int(r["steps"]) for r in rows]
            if curves and steps != grid:
                raise ValueError(f"Unaligned {name} steps for seed {seed}")
            grid = steps
            values = np.array([float(r[key]) for r in rows]) * (100 if name == "validation" else 1)
            curves.append(values)
            ax.plot(grid, values, alpha=.5, lw=1, label=str(seed))
        mean = np.mean(curves, axis=0)
        sd = np.std(curves, axis=0, ddof=1)
        ax.fill_between(grid, mean-sd, mean+sd, color="#008575", alpha=.15)
        ax.plot(grid, mean, color="#122e48", label="Mean ± SD")
        ax.set(xlabel="PPO steps", title=title)
        ax.legend()
    fig.suptitle("PPO before integral compensation")
    fig.savefig(dest / "training.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
