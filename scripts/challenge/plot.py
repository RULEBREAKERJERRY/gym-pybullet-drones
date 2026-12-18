"""Visualize matched domain-randomization experiments from audit CSVs."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from gym_pybullet_drones.course.common import SEEDS, read_rows
from scripts.plotting import GRAY, INK, panels, save, style

NAMES = {"pid": "PID", "source": "原悬停模型", "clean": "A  无随机化",
         "wind": "B  仅风扰", "mass": "C  仅质量", "joint": "D  联合随机化"}
SCENES = {"clean": "无扰动", "wind": "风扰", "mass": "质量", "joint": "联合", "stress": "压力"}
COLORS = {"pid": "#A54E16", "source": "#405671", "clean": "#A44C28",
          "wind": "#215EB4", "mass": "#854DA4", "joint": "#007663"}
DOMAINS = tuple(NAMES)[2:]


def overview(root):
    rows = read_rows(root/"summary.csv")
    lookup = {(r["method"], r["scenario"]): r for r in rows if r["stage"]=="best"}
    fig, axes = panels("悬停鲁棒性  |  训练方式与测试环境交叉比较",
                       "每列使用相同的 100 个初值和同一组扰动。学习策略按三个训练种子取均值，PID 单独评测。")
    fig.subplots_adjust(left=.151, right=.97, wspace=.14, bottom=.18, top=.66)
    for i, (ax, key, title) in enumerate(zip(axes, ["xyz_cm","success_pct"],
                                ["稳态 XYZ MAE（cm，越低越好）","悬停成功率（%，越高越好）"])):
        data = np.array([[float(lookup[m,s][key]) for s in SCENES] for m in NAMES])
        cmap = LinearSegmentedColormap.from_list("score", ["#ECF5F4", "#9ECDC5", "#006557"])
        score = data if i else -data
        ax.imshow(score, aspect="auto", cmap=cmap)
        ax.set(title=title, xticks=range(5), xticklabels=list(SCENES.values()),
               yticks=range(6), yticklabels=list(NAMES.values()) if not i else [""]*6)
        for (y,x), val in np.ndenumerate(data):
            label = f"{val:.3f}" if not i else f"{val:.1f}"
            color = "white" if score[y,x] > score.min()+np.ptp(score)*.71 else INK
            ax.text(x,y,label,va="center",ha="center",color=color,fontsize=10.6)
    save(fig, root/"overview", "深色表示表现更好。压力场景采用训练范围外的质量偏差和更强的风力，不参与选模。")


def differences(root):
    rows = read_rows(root/"effects.csv")
    fig, axes = panels("联合扰动下的配对差值",
                       "以相同训练种子相减，负值表示误差下降。圆点对应三个训练种子，黑色菱形为平均差值。")
    fig.subplots_adjust(left=.19, right=.945, wspace=.15, top=.66, bottom=.205)
    keys = ("wind_effect","mass_effect","joint_minus_clean","interaction")
    labels = ["风扰随机化主效应","质量随机化主效应","联合组 D − 对照 A","交互效应"]
    subset = [r for r in rows if r["scenario"]=="joint" and r["metric"]=="xyz_cm" and r["contrast"] in keys]
    limit = max(abs(float(r[f"seed_{s}"])) for r in subset for s in SEEDS)*1.12
    for i,(ax,stage) in enumerate(zip(axes,["best","final"])):
        ax.set(title=["按验证表现选模","固定追加 131,072 步"][i], yticks=range(4),
               yticklabels=labels if not i else [""]*4, ylim=(3.55,-.55), xlim=(-limit,limit))
        ax.axvline(0, color=GRAY, lw=1, ls="--")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="x")
        for j,key in enumerate(keys):
            r = next(r for r in subset if r["contrast"]==key and r["stage"]==stage)
            for k,seed in enumerate(SEEDS):
                ax.scatter(float(r[f"seed_{seed}"]), j+(k-1)*.19, s=39,
                           color=[COLORS["wind"],COLORS["mass"],COLORS["joint"]][k])
            ax.scatter(float(r["mean"]), j, color=INK, marker="D", s=55, edgecolor="white", zorder=4)
    for i,seed in enumerate(SEEDS):
        fig.text(.66+i*.103,.90,f"●  种子 {seed}",color=[COLORS["wind"],COLORS["mass"],COLORS["joint"]][i])
    save(fig, root/"paired", "横轴为稳态 XYZ MAE 差值（cm）。两个主效应均对另一因素的开关取平均，交互效应为 D − B − C + A。")


def sensitivity(root):
    episodes = read_rows(root/"episodes.csv")
    fig, axes = panels("联合扰动下的质量、风力与悬停偏差",
                       "每个小点是一个测试回合。左图取基准质量的相对变化，右图取风力基值。")
    fig.subplots_adjust(left=.09, right=.96, top=.65, bottom=.235, wspace=.20)
    axes[0].set(title="质量变化与高度偏差（cm）", xlabel="相对质量变化（%）")
    axes[1].set(title="水平风力与 XY 平均绝对误差（cm）", xlabel="风力基值（mN）")
    for ax in axes:
        ax.grid(axis="y")
    axes[0].axhline(0, color=GRAY, lw=1, ls="--")
    for i,m in enumerate(("pid","source","joint")):
        rows = [r for r in episodes if r["method"]==m and r["scenario"]=="joint" and r["stage"]=="best"]
        def vals(key):
            return np.array([float(r[key]) for r in rows])
        axes[0].scatter((vals("mass_kg")/.027-1)*100, vals("steady_z_bias_m")*100,
                        c=COLORS[m], alpha=.52, s=11, lw=0)
        axes[1].scatter(vals("wind_n")*1000, vals("steady_xy_mae_m")*100,
                        c=COLORS[m], alpha=.52, s=11, lw=0)
        fig.text([.625,.705,.838][i],.90,"● "+NAMES[m],color=COLORS[m])
    save(fig, root/"sensitivity", "高度偏差为实际高度减目标高度，正值表示飞得过高。误差均取回合末 2 秒，本图采用训练范围内的联合测试。")


def training(root):
    rows = read_rows(root/"validation.csv")
    fig, axes = panels("微调过程  |  无扰动与联合扰动下的验证误差",
                       "每个点为 3 个训练种子在相同 10 个初值上的平均稳态 XYZ MAE（cm）。第 0 步为基础模型。")
    fig.subplots_adjust(left=.09, right=.96, top=.65, bottom=.22)
    for ax, scenario, name in zip(axes, ("clean","joint"), ("无扰动验证","联合扰动验证")):
        for m in DOMAINS:
            x = np.array([float(r[scenario+"_mae_m"]) for r in rows if r["method"]==m]).reshape(3,9)
            ax.plot(x.mean(axis=0)*100, "-o", ms=4.5, lw=1.7, color=COLORS[m])
        ax.set(title=name, xticks=range(0,9,2), xticklabels=["0","32,768","65,536","98,304","131,072"])
        ax.grid(axis="y")
    for i,m in enumerate(DOMAINS):
        fig.text(.64+i*.088,.90,"●  "+NAMES[m][0],color=COLORS[m])
    save(fig, root/"learning", "横轴为追加的训练步数。A 无随机化，B 仅风扰，C 仅质量，D 联合随机化。两图纵轴范围不同。")


def stress(root):
    rows = [r for r in read_rows(root/"episodes.csv")
            if r["scenario"] == "stress" and r["stage"] == "best"]
    fig, axes = panels("压力测试  |  失准集中在哪些初值？",
                       "每个点代表一个测试初值，颜色表示三个训练种子中未达到悬停标准的模型数量。")
    fig.subplots_adjust(left=.085, right=.96, top=.66, bottom=.22)
    palette = ["#27796F", "#8F8C2C", "#D48037", "#AF3434"]
    for k, color in enumerate(palette):
        fig.text(.64+.087*k,.90,f"●  {k} 个",color=color)
    for ax, method in zip(axes, ["source", "joint"]):
        block = [r for r in rows if r["method"] == method]
        ax.set(title=NAMES[method], xlim=(-21,21), ylim=(11.5,24.5), xticks=[-20,-10,0,10,20],
               xlabel="相对质量变化（%）", ylabel="风力基值（mN）")
        ax.axvspan(-10,10, color="#EBF1F5", zorder=-1)
        ax.grid(axis="y")
        for seed in sorted({r["episode_seed"] for r in block}):
            sub = [r for r in block if r["episode_seed"] == seed]
            count = sum(1-int(r["success"]) for r in sub)
            x = 100*(float(sub[0]["mass_kg"])/.027-1)
            y = 1000*float(sub[0]["wind_n"])
            ax.scatter(x,y,s=35,color=palette[count],edgecolors="white",linewidths=.5)
    save(fig, root/"stress", "灰色区域是训练质量范围，压力测试仅取其两侧。末 2 秒中任一步三维距离超过 10 cm 即未达标。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    root = parser.parse_args().output
    style()
    for plot in (overview, differences, sensitivity, training, stress):
        plot(root)
