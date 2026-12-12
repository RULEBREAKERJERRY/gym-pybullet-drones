"""Plot learning curves and report across-training-seed mean and sample SD."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

from gym_pybullet_drones.examples.hover_benchmark import DEFAULT_OUTPUT, write_csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def mean(rows, key):
    return np.mean([float(r[key]) for r in rows]) if rows else np.nan


def summarize_test(test, seeds):
    # Compare steady-state errors only on starts completed by every controller.
    common = {r["seed"] for r in test} - {r["seed"] for r in test if int(r["failed"])}
    summaries = []
    for seed in [*seeds, ""]:
        rows = [r for r in test if r["train_seed"] == seed]
        paired = [r for r in rows if r["seed"] in common]
        summaries.append(dict(
            controller=rows[0]["controller"], statistic="run", train_seed=seed,
            stable_pct=100 * mean(rows, "stable"), score=mean(rows, "score"), common_starts=len(paired),
            height_mm=1000 * mean(paired, "height_rmse_m"), position_mm=1000 * mean(paired, "position_rmse_m"),
            attitude_deg=np.rad2deg(mean(paired, "attitude_rmse_rad")),
        ))
    runs = summaries[:-1]
    for stat in ("mean", "sample_sd"):
        aggregate = dict(controller="learned", statistic=stat, train_seed="", common_starts=len(common))
        for key in ("stable_pct", "score", "height_mm", "position_mm", "attitude_deg"):
            values = [r[key] for r in runs]
            aggregate[key] = np.mean(values) if stat == "mean" else np.std(values, ddof=1)
        summaries.append(aggregate)
    return summaries


def plot(output):
    curve = read_rows(output / "learning.csv")
    learned = [r for r in curve if r["controller"] == "learned"]
    pid = [r for r in curve if r["controller"] == "PID"]
    seeds = sorted({r["train_seed"] for r in learned}, key=int)
    steps = sorted({int(r["training_steps"]) for r in learned})
    summary = summarize_test(read_rows(output / "test.csv"), seeds)
    write_csv(output / "test_summary.csv", summary)
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1), layout="constrained")
    curve_stats = [dict(training_steps=n) for n in steps]
    for ax, key, title, ylabel, scale in zip(
        axes[:2], ("score", "stable"), ("Validation return", "Validation hover success"),
        ("Fixed-horizon score", "Stable episodes (%)"), (1., 100.),
    ):
        series = np.array([[mean([r for r in learned if r["train_seed"] == seed
                                  and int(r["training_steps"]) == n], key)
                            for n in steps] for seed in seeds]) * scale
        means, sd = series.mean(axis=0), series.std(axis=0, ddof=1)
        baseline = mean(pid, key) * scale
        for i, row in enumerate(curve_stats):
            row.update({key + "_mean": means[i], key + "_sd": sd[i], key + "_pid": baseline})
        ax.plot(steps, means, "o-", color="#176782", label=f"Learned ({len(seeds)} seeds)")
        ax.fill_between(steps, means - sd, means + sd, alpha=.22, color="#176782", label="±1 sample SD")
        ax.axhline(baseline, linestyle="--", color="#b25829", label="Stock PID")
        ax.set(title=title, xlabel="Training transitions", ylabel=ylabel)
        ax.legend(fontsize=8)
    write_csv(output / "learning_summary.csv", curve_stats)

    avg, sd = summary[-2:]
    pid_result = next(r for r in summary if r["controller"] == "PID")
    ax = axes[2]
    if avg["common_starts"]:
        bars = ax.bar(["Learned LQR", "Stock PID"], [avg["height_mm"], pid_result["height_mm"]],
                      color=["#176782", "#b25829"], width=.55)
        ax.errorbar(0, avg["height_mm"], yerr=sd["height_mm"], color="black", capsize=5)
        ax.bar_label(bars, fmt="%.3f", padding=5)
        ax.margins(y=.18)
    else:
        ax.text(.5, .5, "No jointly completed starts", ha="center", transform=ax.transAxes)
    ax.set(title="Test steady-state altitude", ylabel="Final 2 s altitude RMSE (mm)",
           xlabel=f"Jointly completed starts (n={avg['common_starts']})")
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    plot(parser.parse_args().output)
