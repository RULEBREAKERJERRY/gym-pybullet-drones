"""Figures for the BC hover grid and matched reward ablation."""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from gym_pybullet_drones.course.common import REWARDS, SEEDS, STEPS, read_rows
from scripts.basic.study import LOG_STD, RATES
from scripts.plotting import GRAY, INK, panels, save, style

BLUE, TEAL, ORANGE = "#2762A8", "#007967", "#B24B19"
LABELS = ["A   仅位置", "B   位置 + 速度",
          "C   位置 + 姿态", "D   完整奖励"]


def grid_plot(root):
    data = read_rows(root/"grid_by_seed.csv")
    fig, axes = panels("BC 微调  |  学习率与初始探索强度",
                       "验证集稳态 XYZ MAE（cm），每格为 3 个训练种子的均值。颜色越深，误差越低。")
    fig.subplots_adjust(left=.115, right=.955, bottom=.24, top=.67, wspace=.36)
    cmap = LinearSegmentedColormap.from_list("score", ["#00665E", "#8DCEC1", "#EFF6F6"])
    for ax, key, title in zip(axes, ["val_xyz_cm", "val_final_cm"],
                              ["按验证表现选出的检查点", "固定在 131,072 步的检查点"]):
        values = np.array([[np.mean([float(r[key]) for r in data
                                     if float(r["log_std"]) == std and r["rate"] == rate])
                            for rate in RATES] for std in LOG_STD])
        ax.imshow(values, cmap=cmap, aspect="auto")
        ax.set(title=title, xticks=range(3), xticklabels=RATES, yticks=range(3),
               yticklabels=LOG_STD, xlabel="学习率", ylabel="log_std_init")
        for (i, j), n in np.ndenumerate(values):
            color = "white" if n < values.min()+.24*np.ptp(values) else INK
            ax.text(j, i, f"{n:.4f}", ha="center", va="center", color=color, fontsize=13)
    save(fig, root/"grid", "两图独立着色。每个种子从 8 个正步数检查点中先按成功率、再按误差选模。仅左图用于确定后续超参数。")


def reward_plot(root, summary):
    fig, axes = panels("悬停奖励消融  |  训练步数翻倍后的变化",
                       "测试集稳态 XYZ MAE（cm），越低越好。每组共 3 个训练种子，每个种子评测相同的 100 个初值。")
    fig.subplots_adjust(left=.168, right=.93, top=.65, bottom=.185, wspace=.18)
    base = summary[0]["xyz_cm"]
    for i, (ax, stage, title) in enumerate(zip(axes, ["best", "final"], ["验证选优", "固定步数终点"])):
        ax.set(title=title, yticks=range(4), yticklabels=LABELS if i == 0 else [""]*4, ylim=(3.6,-.7))
        ax.grid(axis="x")
        ax.axvline(base, color=GRAY, lw=1.2, ls="--")
        values = [r["xyz_cm"] for r in summary if r["stage"] == stage] + [base]
        delta = max(max(values)-min(values), .01)
        ax.set_xlim(min(values)-.14*delta, max(values)+.55*delta)
        for j, g in enumerate(REWARDS):
            for budget, dy, color in [(STEPS,-.19,BLUE),(2*STEPS,.19,TEAL)]:
                row = next(r for r in summary if (r["group"],r["stage"],r["budget"])==(g,stage,budget))
                x = row["xyz_cm"]
                ax.plot(x,j+dy,"o" if budget==STEPS else "s",color=color,ms=7)
                ax.annotate(f"{x:.4f}",(x,j+dy),xytext=(7,0),textcoords="offset points",
                            va="center",color=color,fontsize=10, bbox=dict(fc="white",ec="none",pad=.3))
    fig.text(.684,.895,"●  131,072 步",color=BLUE)
    fig.text(.835,.895,"■  262,144 步",color=TEAL)
    save(fig, root/"rewards", f"虚线为 BC 起点 {base:.4f} cm。四组均保留存活奖励和失败惩罚，姿态项同时包含欧拉角和角速度。")


def curves(root, history):
    fig, axes = panels("训练过程  |  同一次微调中的前半程和后半程",
                       "验证集稳态 XYZ MAE（cm）。每条线对应一个训练种子，空心圆标出 262,144 步预算内的最佳检查点。")
    fig.subplots_adjust(top=.65, bottom=.235)
    for i, (seed, color) in enumerate(zip(SEEDS, [BLUE, TEAL, ORANGE])):
        fig.text(.682+i*.099, .895, f"●  种子 {seed}", color=color)
    limits = []
    for ax, group, title in zip(axes, "AD", ["A  仅位置", "D  完整奖励"]):
        ax.set(title=title, xlabel="累计环境步数", xticks=[0,4,8,12,16],
               xticklabels=["0","65,536","131,072","196,608","262,144"], xlim=(-.5,16.5))
        ax.axvspan(8,16.5, color="#EEF4F7", zorder=-1)
        ax.grid(axis="y")
        for seed, color in zip(SEEDS, [BLUE,TEAL,ORANGE]):
            vals = [r for r in history if r["phase"]=="rewards" and r["group"]==group and r["seed"]==seed]
            y = [100*float(r["steady_xyz_mae_m"]) for r in vals]
            idx = min(range(1,len(vals)), key=lambda k: (-float(vals[k]["success_rate"]), y[k]))
            ax.plot(y, "-o", lw=1.8, ms=3.5, color=color)
            ax.plot(idx, y[idx], "o", ms=8, mfc="white", mec=color, mew=2)
            limits.extend(y)
    for ax in axes:
        ax.set_ylim(0, max(limits)*1.08)
    save(fig, root/"curves", "第 0 步为原始 BC。浅灰区域为额外增加的 131,072 步，每隔 16,384 步验证一次。")


def plot(root, summary, history):
    style()
    grid_plot(root)
    reward_plot(root, summary)
    curves(root, history)
