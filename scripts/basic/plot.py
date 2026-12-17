"""Plot saved hover comparisons, BC ablations and learning-rate diagnostics."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from gym_pybullet_drones.course.common import SEEDS, read_rows, result_parser
from scripts.plotting import GRAY, panels, save, style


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


BC_COLORS = {"A": "#AD511D", "B": "#6749AA", "C": "#2263C6", "D": "#007766"}
LABELS = ["A   无 BC · 高探索", "B   无 BC · 低探索", "C   有 BC · 高探索", "D   有 BC · 低探索"]


def plot_bc(root, data):
    fig, (left, right) = panels(
        "BC 预训练与探索强度对悬停表现的影响",
        "每个训练种子按验证集选模，再用相同的 100 个初值测试。高、低探索对应初始动作标准差 0.223、0.030。",
    )
    fig.subplots_adjust(left=0.175, right=0.90, wspace=0.20, bottom=0.19)
    for ax in (left, right):
        ax.set_ylim(3.55, -0.55)
        ax.set_yticks(range(4), LABELS if ax is left else [""] * 4)
        ax.grid(axis="x")
    left.set(title="测试成功率（%）", xlim=(-3, 120), xticks=[0, 25, 50, 75, 100])
    right.set_xscale("log")
    right.set(title="XYZ MAE（cm，对数轴）", xlim=(0.045, 40), xticks=[0.05, 0.1, 0.3, 1, 3, 10, 30])
    right.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    right.minorticks_off()
    for i, (g, col) in enumerate(BC_COLORS.items()):
        rows = [r for r in data if r["group"] == g and r["stage"] == "best"]
        success = np.mean([float(r["success_pct"]) for r in rows])
        errors = np.array([float(r["xyz_cm"]) for r in rows])
        left.barh(i, 100, height=0.32, color="#EDF2F7")
        left.barh(i, success, height=0.32, color=col)
        left.scatter(success, i, s=36, color=col)
        left.text(104, i, f"{success:.0f}%", va="center", color=col, weight="bold")
        right.hlines(i, errors.min(), errors.max(), color=col, lw=1.5)
        right.scatter(
            errors,
            i + np.array([-0.16, 0.0, 0.16]),
            s=40,
            facecolor="white",
            edgecolor=col,
            lw=1.5,
            zorder=3,
        )
        right.scatter(errors.mean(), i, color=col, marker="D", s=65, zorder=4)
        right.text(
            1.025,
            i,
            f"{errors.mean():.3f}",
            transform=right.get_yaxis_transform(),
            color=col,
            weight="bold",
            va="center",
        )
    save(
        fig,
        root / "test",
        "各行空心点从上至下为种子 11、23、37，菱形为均值。提前失败时误差按终止位置补齐。",
    )


def curves(root):
    rows = read_rows(root / "validation.csv")
    fig, axes = panels(
        "同一 PPO 预算下的验证误差",
        "每隔 16,384 步验证 10 个固定初值。实线为三个种子的均值，阴影为最小值至最大值。两图纵轴范围不同。",
    )
    for ax, pair, title in zip(axes, ["AB", "CD"], ["随机初始化", "PID 行为克隆初始化"]):
        ax.set_title(title + "   /   XYZ MAE（cm）")
        ax.grid()
        for g in pair:
            group = [r for r in rows if r["group"] == g]
            x = np.array(sorted({int(r["steps"]) for r in group}))
            values = np.array([[float(r["xyz_cm"]) for r in group if int(r["steps"]) == t] for t in x])
            x = x / 10000
            ax.fill_between(x, values.min(1), values.max(1), alpha=0.13, color=BC_COLORS[g])
            ax.plot(
                x,
                values.mean(1),
                "o-",
                lw=2,
                markersize=4,
                color=BC_COLORS[g],
                label=g + ("  高探索" if g in "AC" else "  低探索"),
            )
        ax.set(xlim=(-0.2, 13.4), xticks=np.arange(0, 14, 2))
        ax.set_ylim(bottom=0)
        ax.legend(
            frameon=False, loc="upper right" if pair == "AB" else "upper left", ncol=2, fontsize=10
        )
    save(
        fig,
        root / "learning",
        "横轴为 PPO 交互步数（万步）。右图第 0 步已完成 BC，另用 64 回合 PID 示范。左图提前失败的回合按终止位置补齐。",
    )


def checkpoints(root, data):
    fig, axes = panels(
        "模仿学习之后，微调到哪一步？",
        "在相同的 100 个测试初值上，对比纯 BC、验证集选出的 PPO 模型和训练至 131,072 步的最终模型。",
    )
    seeds = (11, 23, 37)
    colors = [BC_COLORS["A"], BC_COLORS["B"], BC_COLORS["D"]]
    for ax, g, label in zip(axes, "CD", ("高探索", "低探索")):
        ax.set_title(f"{g}   {label}   /   测试 XYZ MAE（cm）")
        ax.grid(axis="y")
        for s, c in zip(seeds, colors):
            v = {r["stage"]: float(r["xyz_cm"]) for r in data if r["group"] == g and int(r["seed"]) == s}
            ax.plot(range(3), [v["initial"], v["best"], v["final"]], "o-", lw=2, color=c, ms=6)
        ax.set(xlim=(-0.25, 2.25), xticks=range(3), xticklabels=["仅 BC", "验证选模", "最终模型"])
        ax.set_ylim(bottom=0)
    handles = [Line2D([], [], color=c, marker="o", label=str(s)) for s, c in zip(seeds, colors)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.966, 0.958), ncol=3, frameon=False)
    save(
        fig,
        root / "checkpoints",
        "连线连接同一种子下的三种模型，横轴为模型类型。两图纵轴范围不同。第 0 步的纯 BC 不参与 PPO 选模。",
    )


LR_COLORS = {"3e-4": "#B44E1E", "1e-4": "#6A4CAF", "3e-5": "#2263C6", "1e-5": "#00796B"}
SEED_COLORS = ["#1464B2", "#00796B", "#B4481B"]


def plot_lr(root, results, summary):
    fig, (left, right) = panels(
        "PPO 微调后，哪个检查点能保留悬停精度？",
        "测试集稳态 XYZ MAE（cm，越低越好）     左图比较三个种子的均值，右图展开学习率 1e-5 的每个种子。",
    )
    fig.subplots_adjust(wspace=0.26, right=0.94, bottom=0.19, top=0.67)
    left.set(
        title="四档学习率  ·  验证选优与训练终点",
        xlim=(0.06, 0.35),
        ylim=(3.5, -0.65),
        yticks=range(4),
        yticklabels=list(LR_COLORS),
        xticks=[0.1, 0.15, 0.20, 0.25, 0.30],
    )
    left.grid(axis="x")
    base = float(summary[0]["initial_xyz_cm"])
    left.axvline(base, ls="--", lw=1.4, color=GRAY)
    for i, row in enumerate(summary):
        xs = [float(row["best_xyz_cm"]), float(row["final_xyz_cm"])]
        left.plot(xs, [i, i], lw=2.5, color="#BDCED9")
        for j, (x, color) in enumerate(zip(xs, ["#00796B", "#B4481B"])):
            left.plot(x, i, "os"[j], ms=8, color=color, mec="white")
            left.annotate(
                f"{x:.3f}",
                (x, i),
                xytext=(9 if j else -9, 0),
                color=color,
                va="center",
                ha="left" if j else "right",
                textcoords="offset points",
            )
    right.set(
        title="学习率 1e-5  ·  各训练种子的误差变化",
        xticks=[0, 1, 2],
        xticklabels=["BC 起点", "验证选优", "训练终点"],
        xlim=(-0.1, 2.6),
        ylim=(0.06, 0.29),
    )
    right.grid(axis="y")
    for seed, color in zip(SEEDS, SEED_COLORS):
        row = next(r for r in results if r["rate"] == "1e-5" and int(r["seed"]) == seed)
        values = [float(row[f"{stage}_xyz_cm"]) for stage in ("initial", "best", "final")]
        right.plot(range(3), values, "-o", color=color, lw=2.2, ms=7, mec="white")
        right.annotate(
            f"种子 {seed}",
            (2, values[-1]),
            xytext=(9, 0),
            color=color,
            va="center",
            textcoords="offset points",
        )
    save(
        fig,
        root / "test",
        f"左图绿色圆点为验证选优，橙色方块为训练终点，虚线为 BC 均值 {base:.3f} cm。每个模型使用相同的 100 个测试初值。",
    )


def validation_plot(root, results, validation):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.79, bottom=0.146, wspace=0.12, hspace=0.34)
    fig.text(0.032, 0.918, "学习率与训练过程中的悬停误差", fontsize=19, weight="semibold")
    fig.text(
        0.033,
        0.855,
        "验证集稳态 XYZ MAE（cm，越低越好）      空心圆标出每个种子选中的检查点。",
        color=GRAY,
    )
    for i, (seed, color) in enumerate(zip(SEEDS, SEED_COLORS)):
        fig.text(0.695 + 0.096 * i, 0.855, f"●  种子 {seed}", color=color)
    for ax, rate in zip(axes.flat, LR_COLORS):
        ax.set(
            title=f"学习率  {rate}",
            ylim=(0, 0.49),
            xlim=(-0.25, 8.25),
            xticks=range(0, 9, 2),
            xticklabels=["0", "32,768", "65,536", "98,304", "131,072"],
        )
        ax.grid(axis="y")
        for seed, color in zip(SEEDS, SEED_COLORS):
            y = [
                100 * float(r["steady_xyz_mae_m"])
                for r in validation
                if r["rate"] == rate and int(r["seed"]) == seed
            ]
            i = (
                next(
                    int(r["best_step"]) for r in results if r["rate"] == rate and int(r["seed"]) == seed
                )
                // 16384
            )
            ax.plot(y, "-o", ms=4, color=color, lw=1.8)
            ax.plot(i, y[i], "o", ms=8, mec=color, mfc="white", mew=2)
    save(
        fig,
        root / "validation",
        "横轴为累计 PPO 环境步数。第 0 步是同种子共享的 BC 模型，此后每 16,384 步在相同的 10 个初值上验证一次。",
    )


def diagnostics_plot(root, updates):
    fig, (left, right) = panels(
        "学习率越低，策略更新幅度和超出裁剪区间的比例越小",
        "每个点对应一轮 PPO 更新后的三个种子均值。横轴为更新轮次，每轮收集 2,048 个环境步。",
    )
    fig.subplots_adjust(top=0.67, bottom=0.21)
    left.set(title="近似 KL 散度（对数轴）", yscale="log")
    right.set(title="概率比超出 [0.8, 1.2] 的样本占比（%）", ylim=(0, 50))
    for ax in (left, right):
        ax.set(xticks=[1, 16, 32, 48, 64], xlim=(0, 65))
        ax.grid(axis="y")
    for i, (rate, color) in enumerate(LR_COLORS.items()):
        fig.text(0.665 + 0.08 * i, 0.802, f"● {rate}", color=color)
        for ax, key, scale in [(left, "approx_kl", 1), (right, "clip_fraction", 100)]:
            x = np.array([float(r[key]) for r in updates if r["rate"] == rate]).reshape(3, 64)
            ax.plot(range(1, 65), x.mean(axis=0) * scale, lw=1.55, color=color)
    save(
        fig,
        root / "diagnostics",
        "SB3 记录最后一个 epoch 的近似 KL，裁剪比例覆盖全部 5 个 epoch。局部尖峰会拉高 KL 均值。",
    )


def main():
    parser = result_parser(__doc__)
    args = parser.parse_args()
    root = args.output
    if args.experiment == "hover":
        scores = json.loads((root / "comparison.json").read_text())
        pid = json.loads((root / "pid_validation.json").read_text())
        plot_validation(root, scores["best_validation_by_training_seed"], pid)
        return
    style()
    results = read_rows(root / "by_seed.csv")
    if args.experiment == "bc":
        plot_bc(root, results)
        curves(root)
        checkpoints(root, results)
    else:
        plot_lr(root, results, read_rows(root / "summary.csv"))
        validation_plot(root, results, read_rows(root / "validation.csv"))
        diagnostics_plot(root, read_rows(root / "updates.csv"))


if __name__ == "__main__":
    main()
