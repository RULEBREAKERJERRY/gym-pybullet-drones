"""Summarize independent runs and plot the ablation, trajectories and formation."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from gym_pybullet_drones.examples.advanced.tasks import OUTPUT, SAFE_DISTANCE, TRACKS, WEIGHTS
from gym_pybullet_drones.examples.hover_benchmark import write_csv
from gym_pybullet_drones.examples.hover_plot import read_rows

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def values(rows, column):
    return np.array([float(r[column]) for r in rows])


def summarize(task, variant, rows, metrics, common):
    seeds = sorted({r["train_seed"] for r in rows}, key=int)
    summary = []
    for metric in metrics:
        by_seed = []
        for seed in seeds:
            selected = [r for r in rows if r["train_seed"] == seed]
            if "rmse" in metric:
                selected = [r for r in selected if r["episode_seed"] in common]
            data = values(selected, metric)
            reduce = np.min if metric == "min_distance_m" else np.mean
            by_seed.append(reduce(data) if len(data) else np.nan)
        summary.append(dict(task=task, variant=variant, metric=metric, seeds=len(seeds), paired_starts=len(common),
                            mean=np.mean(by_seed), sample_sd=np.std(by_seed, ddof=1), worst_min=min(by_seed)
                            if metric == "min_distance_m" else ""))
    return summary


def completed_by_all(rows):
    return {r["episode_seed"] for r in rows} - {r["episode_seed"] for r in rows if not int(r["completed"])}


def plot(output):
    tracking = read_rows(output / "tracking.csv")
    formation = read_rows(output / "formation.csv")
    trace = read_rows(output / "tracking_trace.csv")
    team_trace = read_rows(output / "formation_trace.csv")
    validation = read_rows(output / "validation.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    summary = []
    bar = axes[0, 2]
    for i, name in enumerate(TRACKS):
        rows = [r for r in tracking if r["track"] == name]
        common = completed_by_all(rows)
        for j, variant in enumerate(WEIGHTS):
            selected = [r for r in rows if r["variant"] == variant]
            stats = summarize(name, variant, selected, ["completed", "position_rmse_m", "velocity_rmse_mps"], common)
            summary.extend(stats)
            pos = next(r for r in stats if r["metric"] == "position_rmse_m")
            bar.bar(j + (i - .5) * .36, pos["mean"] * 100, yerr=pos["sample_sd"] * 100,
                    width=.35, capsize=3, color=["#176782", "#d98246"][i], label=name if j == 0 else None)
        scene = [r for r in trace if r["track"] == name]
        ax = axes[0, i]
        ax.plot(values(scene, "ref_x"), values(scene, "ref_y"), "--", color="#303030", label="Reference")
        ax.plot(values(scene, "x"), values(scene, "y"), color="#137e8d", label="Full controller")
        ax.set(aspect="equal", title=f"{name.title()} tracking", xlabel="x (m)", ylabel="y (m)")
        ax.legend(fontsize=8)
        steps = sorted({int(r["transitions"]) for r in validation})
        series = [values([r for r in validation if int(r["transitions"]) == n], f"{name}/full/rmse_m") * 100
                  for n in steps]
        axes[1, 0].errorbar(steps, [np.mean(v) for v in series], yerr=[np.std(v, ddof=1) for v in series],
                            marker="o", capsize=3, label=name)
    bar.set(xticks=range(len(WEIGHTS)), xticklabels=["Full", "No velocity", "No tilt"],
            title="Reward ablation", ylabel="Paired 3D position RMSE (cm)")
    bar.legend(fontsize=8)
    axes[1, 0].set(title="Full reward · validation", xlabel="Training transitions", ylabel="3D position RMSE (cm)")
    axes[1, 0].legend(fontsize=8)
    stress = read_rows(output / "close_approach.csv")
    for task, rows in [("formation", formation), ("close_approach", stress)]:
        summary += summarize(task, "shared", rows,
                             ["completed", "success", "height_0_rmse_m", "height_1_rmse_m", "min_distance_m"],
                             completed_by_all(rows))
    t = values(team_trace, "time")
    for i, color in enumerate(("#176782", "#d98246")):
        axes[1, 1].plot(t, values(team_trace, f"height_{i}"), color=color, label=f"Drone {i}")
        axes[1, 1].axhline(float(team_trace[0][f"target_{i}"]), color=color, linestyle="--")
    axes[1, 1].set(title="Formation altitude", xlabel="Time (s)", ylabel="z (m)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 2].plot(t, values(team_trace, "distance"), label="Centre distance", color="#176782")
    axes[1, 2].axhline(SAFE_DISTANCE, color="#bb4738", linestyle="--", label="Minimum allowed")
    axes[1, 2].set(title="Close-approach separation", xlabel="Time (s)", ylabel="Distance (m)")
    axes[1, 2].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    write_csv(output / "summary.csv", summary)
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    plot(parser.parse_args().output)
