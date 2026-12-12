"""Summarize robustness over training seeds and plot paired held-out domain tests."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from gym_pybullet_drones.examples.hover_benchmark import write_csv
from gym_pybullet_drones.examples.hover_plot import read_rows
from gym_pybullet_drones.examples.robust_hover.task import DOMAINS, OUTPUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

POLICIES = {"baseline": "Original LQR", "nominal_fit": "Nominal fit", "randomized_fit": "Randomized fit"}


def summarize(rows):
    per_seed, summary = [], []
    for domain in DOMAINS:
        group = [r for r in rows if r["domain"] == domain]
        common = {r["start_seed"] for r in group} - {r["start_seed"] for r in group if not int(r["completed"])}
        for policy in POLICIES:
            runs = []
            for seed in sorted({r["train_seed"] for r in group}, key=int):
                selected = [r for r in group if r["policy"] == policy and r["train_seed"] == seed]
                paired = [r for r in selected if r["start_seed"] in common]
                stats = {k: np.mean([float(r[k]) for r in selected])
                         for k in ("success", "violated", "completed", "score")}
                for k in ("position_rmse_m", "height_rmse_m"):
                    stats[k] = np.mean([float(r[k]) for r in paired]) if paired else np.nan
                finished = [float(r["position_rmse_m"]) for r in selected if int(r["completed"])]
                stats["own_completed_position_rmse_m"] = np.mean(finished) if finished else np.nan
                runs.append(stats)
                per_seed.append(dict(domain=domain, policy=policy, train_seed=seed, paired_starts=len(common), **stats))
            for metric in runs[0]:
                vals = [r[metric] for r in runs]
                summary.append(dict(domain=domain, policy=policy, metric=metric, paired_starts=len(common),
                                    mean=np.mean(vals), sample_sd=np.std(vals, ddof=1)))
    return per_seed, summary


def plot(output):
    runs, summary = summarize(read_rows(output / "test.csv"))
    write_csv(output / "by_seed.csv", runs)
    write_csv(output / "summary.csv", summary)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, metric, label in zip(axes, ("success", "position_rmse_m", "violated"),
                                 ("Stable hover (%)", "Final 2 s position RMSE (cm)", "Envelope violations (%)")):
        for i, (policy, legend) in enumerate(POLICIES.items()):
            rows = [r for r in summary if r["metric"] == metric and r["policy"] == policy]
            x = np.arange(len(DOMAINS)) + (i - 1) * .25
            ax.bar(x, [r["mean"] * 100 for r in rows], yerr=[r["sample_sd"] * 100 for r in rows],
                   width=.24, capsize=2, color=["#526677", "#d48345", "#16867e"][i], label=legend)
        ax.set(xticks=np.arange(len(DOMAINS)), xticklabels=DOMAINS, ylabel=label,
               xlim=(-.55, len(DOMAINS) - .45))
        if metric == "position_rmse_m":
            for i, row in enumerate(rows):
                if not row["paired_starts"]:
                    ax.text(i, .03, "N/A", transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    plot(parser.parse_args().output)
