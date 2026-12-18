# 批量运行与绘图

在仓库根目录、已安装项目和 TensorBoard 的 Python 环境中执行。单次训练、评测和跨种子统计分别由 [course 下的 train、evaluate 和 compare](../gym_pybullet_drones/course/README.md) 负责。这里的批量入口只负责调度，绘图入口只读结果并输出图片。

| 入口 | 作用 |
|---|---|
| [run.py](run.py) | 通过 `--experiment` 选择 BC 消融、学习率微调或轨迹跟踪，依次调度训练、评测、对比和绘图 |
| [basic/plot.py](basic/plot.py) | 通过 `--experiment hover / bc / lr` 选择悬停基线、BC 消融或微调诊断图 |
| [advanced/plot.py](advanced/plot.py) | 绘制实际轨迹、误差变化、奖励消融和验证曲线，默认 `--experiment tracking` |
| [plotting.py](plotting.py) | 两个任务共用的字体、颜色、双栏布局和图片导出工具 |

[challenge/](challenge/) 负责悬停域随机化，独立入口见下方挑战任务。

## 只用已有结果重新画图

以下命令使用本机已有的实验目录。换到其他机器时请先解压对应结果或替换目录名。`results/` 不受 Git 跟踪。绘图会更新同名图像，不会触发训练、评测或重写统计表。

```bash
python -m scripts.basic.plot --experiment bc --output results/bc_2x2_20261217
python -m scripts.basic.plot --experiment lr --output results/ppo_lr_20261217
python -m scripts.advanced.plot --experiment tracking --output results/tracking_20261217
```

| 实验 | 所需文件 | 图名 |
|---|---|---|
| hover | `comparison.json`、`pid_validation.json`、各种子 `validation.csv` | `learning_curves.png` |
| bc | `by_seed.csv`、`validation.csv` | test、learning、checkpoints |
| lr | `by_seed.csv`、`summary.csv`、`validation.csv`、`updates.csv` | test、validation、diagnostics |
| tracking | `by_seed.csv`、`validation.csv`，PID、BC、A 组的 `trajectories.npz` | paths、ablation、learning |

普通悬停的绘图示例为 `python -m scripts.basic.plot --experiment hover --output results/hover`。其余三组均导出 PNG 和 SVG。中文图需要苹方或 Noto Sans CJK SC 等中文字体。单独检查公共绘图设置可用下列命令。

```bash
python -c "from scripts.plotting import style; style()"
```

## 批量复现实验

```bash
python -m scripts.run --help
python -m scripts.run --experiment bc --output results/bc_2x2 --jobs 3
python -m scripts.run --experiment lr --source results/bc_2x2/D --output results/lr_repeat --jobs 3
python -m scripts.run --experiment tracking --source results/bc_2x2/D --output results/tracking_repeat --jobs 3
```

- `--jobs` 控制并发进程数，默认 3。训练种子为 11、23、37。日志位于实验目录或各训练种子目录的 `*.log`。
- `bc` 比较是否模仿 PID 和初始探索强度的四个组合。每次评测初始、验证最优、最终模型。可跳过已完成的训练并补测。存在未完成的训练时请改用新目录。
- `lr` 从相同的 BC 起点分别用 3e-4、1e-4、3e-5、1e-5 微调，评测最优和终点模型，还会单独复测 `baseline/` 里的 BC 起点。
- `tracking` 评测 PID、BC_raw、BC 和四种奖励配置。所有学习组都从相同种子的 BC 起点出发。这里 A 至 D 表示奖励开关，含义与悬停分组不同。
- `lr` 和 `tracking` 相互独立，均要求新的输出目录。来源目录下应有三个 `seed_*/`，每个包含 `config.json`、`initial_model.zip`。有现成模型时可把 `--source` 换成 `results/bc_2x2_20261217/D` 或 `results/ppo_lr_20261217/baseline`，跳过 BC 批量训练。

若只需准备轨迹实验的输入，用 `--prepare-only` 将模型复制到新目录下的 `sources/`。之后按 [course 示例](../gym_pybullet_drones/course/README.md) 单独训练和评测。完整批量命令已包含复制步骤，无需提前执行此命令。

```bash
python -m scripts.run --experiment tracking --source results/bc_2x2/D --output results/track_one --prepare-only
```

## 重新统计已有评测数据

三套标准实验都使用完整分组和默认训练预算。若缺少汇总 CSV，先运行相应的 `compare`，再运行上面的 `plot`。不可用单次短训练代替完整实验。

```bash
python -m gym_pybullet_drones.course.basic.compare --experiment bc --output results/bc_2x2_20261217
python -m gym_pybullet_drones.course.basic.compare --experiment lr --output results/ppo_lr_20261217
python -m gym_pybullet_drones.course.advanced.compare --experiment tracking --output results/tracking_20261217
```

三者均写出 `summary.csv`、`by_seed.csv`、`validation.csv`。BC 另有消融效应和 JSON 汇总，学习率实验另有更新诊断，跟踪另有逐回合数据、奖励效应及共同完成回合的配对统计。录制跟踪演示需要 FFmpeg，运行 `python -m gym_pybullet_drones.course.advanced.video --output results/tracking_repeat`。

## 旧入口迁移

| 原模块 | 当前用法 |
|---|---|
| basic.bc_ablation、basic.lr_stability | basic.train 选 `--experiment bc` 或 `lr`，然后用 basic.evaluate 和 basic.compare |
| advanced.train_tracking、advanced.tracking_control | advanced.train 选择奖励组，advanced.evaluate 评测，BC_raw 加 `--raw-attitude` |
| basic.plot_bc_ablation、basic.analyze_lr_stability | 统计用 basic.compare，绘图用 scripts.basic.plot |
| advanced.analyze_tracking | 统计用 advanced.compare，绘图用 scripts.advanced.plot |
| basic.hover、advanced.tracking、advanced.tracking_video | basic.env、advanced.env、advanced.video |

旧 Shell 入口仅转调同一个 Python 调度器，保留原参数顺序。已运行 Python 批量命令时无需再执行。

| 兼容脚本 | 作用和示例 |
|---|---|
| [run_bc_ablation.sh](run_bc_ablation.sh) | BC 消融 · `bash scripts/run_bc_ablation.sh results/bc_2x2` |
| [run_lr_stability.sh](run_lr_stability.sh) | 学习率微调 · `bash scripts/run_lr_stability.sh results/bc_2x2/D results/lr_repeat` |
| [run_tracking.sh](run_tracking.sh) | 轨迹跟踪 · `bash scripts/run_tracking.sh results/tracking_repeat results/bc_2x2/D` |

## 悬停 BC 联合搜索、步数对比和奖励消融

```bash
python -m scripts.basic.study --source results/ppo_lr_20261217/baseline --output results/hover_bc_repeat --jobs 6
python -m scripts.basic.study_results --output results/hover_bc_repeat
```

第一条命令要求新目录，依次训练、选参、评测、统计并绘图。第二条仅复核、统计和重画，加入 `--evaluate --jobs 6` 可重测已保存的模型。也可以把来源换成归档中的 `baseline`。需在仓库根目录运行，依赖与学习率实验一致。

1. 用 D 组原悬停奖励搜索学习率 3e-6、1e-5、3e-5 和初始 log_std −2.5、−3.5、−4.5 的全部组合。每个组合在 11、23、37 三个训练种子上分别运行 131,072 步，每 16,384 步验证一次。先为每个种子选模，再按平均验证成功率降序、稳态 XYZ MAE 升序选择一组超参数。测试集不参与选择。
2. 用选定的固定参数从 BC 起点分别训练四组奖励，各 262,144 步。第 131,072 步冻结当时的最佳和终点模型，训练不中断。验证 D 组前半程与独立短训练一致。
3. 用相同的 100 个初值评测三个 BC、每个奖励组的两个预算和两种选模方式。测试回报统一用 D 组，训练回报不作跨组对比。每个预算内的最优检查点排除第 0 步。

`grid.csv` 为验证集选参结果，`grid_by_seed.csv` 为各种子的验证指标，`selection.json` 为入选参数。测试汇总见 `summary.csv`，独立种子的步数和误差见 `by_seed.csv`，配对差值见 `effects.csv`。图表为 grid、rewards 和 curves，各含 PNG 和 SVG。

## 挑战任务 · 风扰与质量域随机化

从三个悬停奖励 A 组的最佳检查点重跑，需要新输出目录。原始目录或归档里的 source 都可作为来源，需含 seed_11、seed_23、seed_37 下的 config.json、best_validation.json、best_model.zip。

```bash
python -m scripts.challenge.run --source results/hover_bc_search/rewards/A/1e-5 --output results/hover_dr_repeat --jobs 6
python -m scripts.challenge.run --stage report --output results/hover_dr
```

第一条依次训练、评测、统计和绘图。第二条仅在已有结果上检查配对并重做报告数据和图表。可用 `--stage train` 仅训练，随后用 `--stage evaluate` 重测并更新评测文件。只重画图请用 `python -m scripts.challenge.plot --output results/hover_dr`。输出包括 overview、paired、learning、sensitivity、stress 的 PNG 和 SVG。中文字体沿用公共绘图配置。
