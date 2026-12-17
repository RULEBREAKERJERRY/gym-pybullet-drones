"""Plot saved trajectory comparisons and validation curves."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from gym_pybullet_drones.course.common import (
    PATHS,
    SEEDS,
    TRACKING_GROUPS,
    read_rows,
    result_parser,
)
from scripts.plotting import GRAY, INK, panels, save, style

LABELS = ("PID", "BC 基础", "BC", "A", "B", "C", "D")
COLORS = dict(
    zip(TRACKING_GROUPS, ("#AF5218", "#506883", "#697785", "#1661B1", "#7549AB", "#BD4676", "#007566"))
)


def plot_paths(root, traces):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.25), gridspec_kw={"height_ratios": [1.65, 1]})
    fig.subplots_adjust(left=0.085, right=0.965, top=0.806, bottom=0.135, wspace=0.22, hspace=0.29)
    fig.text(0.035, 0.927, "圆形与 8 字轨迹跟踪", fontsize=20, weight="bold")
    fig.text(0.036, 0.866, "上图为同一初值的水平投影，下图为每一时刻三维距离误差的中位数。", color=GRAY)
    for i, (label, color) in enumerate(
        [("参考", INK), ("PID", COLORS["PID"]), ("BC", COLORS["BC"]), ("A 组", COLORS["A"])]
    ):
        fig.text(0.653 + i * 0.08, 0.866, "● " + label, color=color)
    for j, title in enumerate(["圆形", "8 字"]):
        top, bottom = axes[:, j]
        idx = j * 100
        ref = traces["PID", None][idx]
        top.set_title(title + "  ·  XY（m）")
        top.set_aspect("equal", adjustable="box")
        top.set(
            xlim=(-0.91, 0.91),
            ylim=(-0.67, 0.67),
            xticks=[-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75],
            yticks=[-0.5, -0.25, 0, 0.25, 0.5],
        )
        top.grid(alpha=0.65)
        for group in ("PID", "A"):
            points = traces[group, None if group == "PID" else 11][idx]
            top.plot(*points[:, :2].T, lw=2.3, color=COLORS[group])
        top.plot(*ref[:, 3:5].T, ls=(0, (4, 3)), color=INK, lw=1.25)
        top.scatter(*ref[0, :2], marker="o", color=INK, s=38, zorder=5)
        top.annotate("起点", ref[0, :2], xytext=(7, 12), textcoords="offset points", fontsize=10)
        bottom.set(
            yscale="log", xlim=(0, 8), xticks=range(9), xlabel="时间（秒）", ylabel="距离（cm，对数轴）"
        )
        bottom.grid(axis="y")
        for group in ("PID", "BC", "A"):
            data = np.concatenate([a[idx : idx + 100] for (g, s), a in traces.items() if g == group])
            med = np.median(np.linalg.norm(data[:, :, :3] - data[:, :, 3:], axis=2), axis=0)
            bottom.plot(
                np.arange(241) / 30,
                med * 100,
                color=COLORS[group],
                lw=1.8,
                ls="--" if group == "BC" else "-",
            )
        bottom.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    save(
        fig,
        root / "paths",
        "上图采用测试初值 2000、A 组训练种子 11，虚线为参考轨迹。下图汇总全部初值与训练种子，包含提前终止回合。",
    )


def plot_scores(root, results, history):
    fig, axes = panels(
        "奖励消融  |  全回合跟踪误差积分",
        "数值越低越好。空心圆为单个训练种子，菱形为均值。PID 是确定性控制器，每条轨迹只运行一组。",
    )
    fig.subplots_adjust(left=0.105, right=0.925, wspace=0.27, top=0.66, bottom=0.17)
    for ax, p, title in zip(axes, PATHS, ["圆形", "8 字"]):
        ax.set(title=title + "（m·s）", yticks=range(7), yticklabels=LABELS, ylim=(6.55, -0.55))
        ax.grid(axis="x")
        for i, group in enumerate(TRACKING_GROUPS):
            values = [float(r["iae_ms"]) for r in results if r["group"] == group and r["path"] == p]
            color = COLORS[group]
            if len(values) > 1:
                ax.plot([min(values), max(values)], [i, i], color=color, alpha=0.55)
                ax.scatter(values, [i] * 3, facecolor="white", edgecolors=color, s=47, zorder=3)
            ax.scatter(np.mean(values), i, marker="D", s=37, c=color, zorder=4)
            ax.annotate(
                f"{np.mean(values):.4f}",
                (max(values), i),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                color=color,
            )
        ax.margins(x=0.18)
    save(
        fig,
        root / "ablation",
        "A 位置    B 位置 + 速度    C 位置 + 姿态与角速度    D 全部。每个模型每条轨迹使用相同的 100 个测试初值。",
    )
    fig, axes = panels(
        "验证集上的误差与提前终止", "两条轨迹等权，每个验证点共 3 个训练种子 × 2 条轨迹 × 10 个初值。"
    )
    fig.subplots_adjust(top=0.66)
    for ax, key, title in zip(
        axes, ("iae_ms", "failures"), ("平均误差积分（m·s）", "提前终止回合数（共 60 回合）")
    ):
        ax.set(
            title=title,
            xticks=range(0, 9, 2),
            xticklabels=["0", "32,768", "65,536", "98,304", "131,072"],
        )
        ax.grid(axis="y")
        for group in "ABCD":
            values = np.array([float(r[key]) for r in history if r["group"] == group]).reshape(3, 9)
            curve = values.mean(axis=0) if key == "iae_ms" else values.sum(axis=0)
            if key == "failures":
                i = "ABCD".index(group)
                ax.bar(np.arange(9) + (i - 1.5) * 0.19, curve, width=0.18, color=COLORS[group])
                ax.set_yticks([0, 1])
            else:
                ax.plot(curve, "-o", lw=1.8, ms=4, color=COLORS[group], label=group)
    axes[0].legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(1.35, 1.20))
    save(
        fig,
        root / "learning",
        "横轴为 PPO 环境步数。第 0 步为移植后的悬停 BC 策略，后续每 16,384 步验证一次。",
    )


def main():
    parser = result_parser(__doc__, advanced=True)
    root = parser.parse_args().output
    traces = {}
    for group in ("PID", "BC", "A"):
        for seed in [None] if group == "PID" else SEEDS:
            run = root / group if seed is None else root / group / f"seed_{seed}"
            with np.load(run / "trajectories.npz") as data:
                traces[group, seed] = data["xyz_ref"]
    style()
    plot_paths(root, traces)
    plot_scores(root, read_rows(root / "by_seed.csv"), read_rows(root / "validation.csv"))


if __name__ == "__main__":
    main()
