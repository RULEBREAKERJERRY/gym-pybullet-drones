"""Plot saved trajectory comparisons and validation curves."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullLocator

from gym_pybullet_drones.course.advanced.metrics import TRACKING_TOLERANCE_CM
from gym_pybullet_drones.course.common import (
    PATHS,
    SEEDS,
    tracking_groups,
    tracking_test,
    read_rows,
    result_parser,
)
from scripts.plotting import GRAY, INK, panels, save, style

COLORS = {"PID": "#AF5218", "BC_raw": "#506883", "BC": "#697785", "ppo": "#1661B1"}


def plot_paths(root, traces, labels, selection_note=""):
    groups = [g for g in labels if g != "BC_raw"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.25), gridspec_kw={"height_ratios": [1.65, 1]})
    fig.subplots_adjust(left=0.085, right=0.965, top=0.806, bottom=0.135, wspace=0.22, hspace=0.29)
    fig.text(0.035, 0.927, "圆形与 8 字轨迹跟踪", fontsize=20, weight="bold")
    fig.text(0.036, 0.866, "上图为同一初值的水平投影，下图为每一时刻三维距离误差的中位数。", color=GRAY)
    legend = [("参考", INK)] + [(labels[g], COLORS[g]) for g in groups]
    for i, (label, color) in enumerate(legend):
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
        for group in ("PID", "ppo"):
            points = traces[group, None if group == "PID" else 11][idx]
            top.plot(*points[:, :2].T, lw=2.3, color=COLORS[group])
        top.plot(*ref[:, 3:5].T, ls=(0, (4, 3)), color=INK, lw=1.25)
        top.scatter(*ref[0, :2], marker="o", color=INK, s=38, zorder=5)
        top.annotate("起点", ref[0, :2], xytext=(7, 12), textcoords="offset points", fontsize=10)
        bottom.set(
            yscale="log", xlim=(0, 8), xticks=range(9), xlabel="时间（秒）", ylabel="距离（cm，对数轴）"
        )
        bottom.grid(axis="y")
        for group in groups:
            data = np.concatenate([a[idx : idx + 100] for (g, s), a in traces.items() if g == group])
            med = np.median(np.linalg.norm(data[:, :, :3] - data[:, :, 3:], axis=2), axis=0)
            bottom.plot(
                np.arange(241) / 30,
                med * 100,
                color=COLORS[group],
                lw=1.8,
                ls="--" if group == "BC" else "-",
            )
    # Keep both error plots comparable, including runs with large tracking errors.
    low = min(ax.get_ylim()[0] for ax in axes[1])
    high = max(ax.get_ylim()[1] for ax in axes[1])
    ticks = [factor * 10.0**power for power in range(int(np.floor(np.log10(low))), int(np.ceil(np.log10(high))) + 1)
             for factor in (1, 2, 3, 5) if low <= factor * 10.0**power <= high * 1.05]
    for bottom in axes[1]:
        bottom.set_ylim(low, high * 1.05)
        bottom.set_yticks(ticks)
        bottom.yaxis.set_minor_locator(NullLocator())
        bottom.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    save(
        fig,
        root / "paths",
        "上图为初值 2000、种子 11，虚线为参考轨迹。下图汇总所有回合，含提前终止。"
        + selection_note,
    )


def plot_scores(root, results, history, labels, selection_note=""):
    groups = list(labels)
    rates = (("completion_pct", "完成率", 1.30), ("tracking_success_pct", "达标率", 1.54))
    fig, axes = panels(
        "轨迹跟踪误差、完成率与达标率",
        "全程误差积分（IAE）越低越好。空心圆表示单个训练种子，菱形和百分比表示均值。PID 单独评估。",
    )
    fig.subplots_adjust(left=0.105, right=0.833, wspace=0.88, top=0.66, bottom=0.17)
    for ax, p, title in zip(axes, PATHS, ["圆形", "8 字"]):
        ax.set(title=title + "  ·  IAE（m·s）", yticks=range(len(groups)), yticklabels=[labels[g] for g in groups],
               ylim=(len(groups) - 0.45, -0.55))
        ax.grid(axis="x")
        for _, heading, x in rates:
            ax.annotate(heading, (x, 1), xycoords="axes fraction", xytext=(0, 13),
                        textcoords="offset points", ha="right")
        for i, group in enumerate(groups):
            rows = [r for r in results if r["group"] == group and r["path"] == p]
            values = [float(r["iae_ms"]) for r in rows]
            color = COLORS[group]
            for key, _, x in rates:
                # Older by_seed.csv files only record completion rates.
                rate = "—"
                if all(row.get(key) not in (None, "") for row in rows):
                    rate = f"{np.mean([float(row[key]) for row in rows]):.1f}%"
                ax.text(x, i, rate, transform=ax.get_yaxis_transform(), ha="right", va="center", color=color)
            if len(values) > 1:
                ax.plot([min(values), max(values)], [i, i], color=color, alpha=0.55)
                ax.scatter(values, [i] * len(values), facecolor="white", edgecolors=color, s=47, zorder=3)
            ax.scatter(np.mean(values), i, marker="D", s=37, c=color, zorder=4)
            ax.annotate(
                f"{np.mean(values):.4f}",
                (max(values), i),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                color=color,
            )
        # Leave space for the IAE annotation before the two percentage columns.
        ax.margins(x=0.35)
        ax.set_xlim(left=max(0, ax.get_xlim()[0]))
    save(
        fig,
        root / "scores",
        f"每条轨迹共用 100 个初值。达标要求飞满 8 秒且后 6 秒平均三维误差 ≤ {TRACKING_TOLERANCE_CM:g} cm。"
        + selection_note,
    )
    fig, axes = panels(
        "验证集上的误差与提前终止", "两条轨迹等权，每个验证点共 3 个训练种子 × 2 条轨迹 × 10 个初值。"
    )
    fig.subplots_adjust(top=0.66)
    for ax, key, title in zip(
        axes, ("iae_ms", "failures"), ("平均误差积分（m·s）", "提前终止回合数（共 60 回合）")
    ):
        ax.set(title=title, xlabel="PPO 环境步数")
        ax.grid(axis="y")
        steps = sorted({int(row["steps"]) for row in history})
        values = np.array([[float(r[key]) for r in history if int(r["steps"]) == t] for t in steps])
        curve = values.mean(axis=1) if key == "iae_ms" else values.sum(axis=1)
        ax.plot(steps, curve, "-o", lw=1.8, ms=4, color=COLORS["ppo"], label="BC + PPO" if "BC" in labels else "PPO")
    axes[0].legend(frameon=False, fontsize=9)
    start = "迁移后的悬停 BC 策略" if "BC" in labels else "随机初始化的策略"
    save(fig, root / "learning", f"第 0 步为{start}。" + selection_note)


def main():
    root = result_parser(__doc__).parse_args().output
    groups = tracking_groups(root)
    names = {"PID": "PID", "BC_raw": "原始 BC", "BC": "迁移 BC", "ppo": "BC + PPO" if "BC" in groups else "PPO"}
    labels = {group: names[group] for group in groups}
    results = read_rows(root / "by_seed.csv")
    selection_note = ""
    if "BC" in groups:
        retained = sorted({int(r["seed"]) for r in results if r["group"] == "ppo" and r.get("step") == "0"})
        if retained:
            labels["ppo"] = "验证最优"
            selection_note = f"种子 {'、'.join(map(str, retained))} 选中第 0 步的迁移 BC。"
    traces = {}
    for group in groups:
        if group == "BC_raw":
            continue
        for seed in [None] if group == "PID" else SEEDS:
            run = tracking_test(root, group, seed)
            with np.load(run / "trajectories.npz") as data:
                traces[group, seed] = data["xyz_ref"]
    style()
    plot_paths(root, traces, labels, selection_note)
    plot_scores(root, results, read_rows(root / "validation.csv"), labels, selection_note)


if __name__ == "__main__":
    main()
