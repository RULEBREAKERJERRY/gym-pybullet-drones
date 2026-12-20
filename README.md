# 学习型四旋翼无人机飞控

本项目在 PyBullet 中训练 Crazyflie 四旋翼无人机，使用 Stable-Baselines3 的 PPO，并用仓库自带的 PID 作对照。悬停和轨迹跟踪支持从随机权重训练，也支持从 PID 行为克隆（BC）模型微调。

| 题目要求 | 任务与关键对照 | 主要指标 |
|---|---|---|
| 基础 · 单机悬停 | `hover`，在相同随机初态下比较 PPO 和 PID | 学习曲线、成功率、稳态 XYZ 和高度误差 |
| 进阶 · 轨迹跟踪 | `tracking`，比较圆形和 8 字轨迹上的 PPO、PID，并消融速度与姿态奖励项 | 完成率、跟踪达标率、全程三维位置误差积分（IAE） |
| 挑战 · 抗扰悬停 | `challenge`，从相同悬停模型继续训练，消融风扰和质量随机化 | 各测试场景的成功率与稳态误差 |

课程代码位于 [`gym_pybullet_drones/course/`](gym_pybullet_drones/course/)，三个任务分别位于 `basic/`、`advanced/` 和 `challenge/`。[`scripts/run.py`](scripts/run.py) 调度训练、评估与绘图，[`scripts/ablation.py`](scripts/ablation.py) 汇总消融实验。

<a id="installation"></a>

## 安装与验证

使用 Python 3.12 和 CPU 即可。以下命令适用于 Linux、WSL 或 macOS 的 Bash。使用提交的源码包时，解压后进入含有 `pyproject.toml` 的目录，跳过前两行。绘制中文图表需要系统字体，例如 Noto Sans CJK SC 或微软雅黑。

```bash
git clone --branch jerry https://github.com/RULEBREAKERJERRY/gym-pybullet-drones.git
cd gym-pybullet-drones
conda create -n rl_drones python=3.12 -y
conda activate rl_drones
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
python -m pip install -e . "tensorboard>=2.16,<3"
python -m pip check
python -m pytest -q tests/test_course_*.py
```

## 一键复现

安装完成后，在仓库根目录执行以下命令。

```bash
python -m scripts.reproduce
```

[`scripts/reproduce.py`](scripts/reproduce.py) 先训练并评估悬停 BC，再运行悬停、轨迹跟踪和抗扰悬停共 13 组 PPO 实验，每组使用种子 11、23、37。脚本自动评测、绘图、汇总三项消融实验，并完成积分观测与固定积分反馈的五组对比。固定积分反馈复用已训练的模型。录像需另行运行。

完整训练耗时较长。仅验证安装、训练、评测与绘图是否正常时，可运行 `python -m scripts.reproduce --quick`。该命令只训练悬停基线，每个种子 2,048 步，输出 `results/quick/basic_ppo/comparison.json` 和 `learning_curves.png`，短测成绩不用于报告。

- `--dry-run` 只打印执行顺序和命令。默认同时运行 3 个工作进程，内存有限时可用 `--jobs 1`。
- 完整模式默认写入 `results/reproduce/`。重复运行请用 `--output results/run2` 指定新目录。某步失败时脚本会停止，已完成的结果保留，可按下文分步继续。
- 在另一终端运行 `tensorboard --logdir results/reproduce` 查看训练曲线。不同平台和依赖版本可能造成数值差异。

| 任务 | 训练与评测 | 绘图 | 完整模式下的主要结果（相对输出目录） |
|---|---|---|---|
| 单机悬停 | [训练](gym_pybullet_drones/course/basic/train.py) · [评测](gym_pybullet_drones/course/basic/evaluate.py) | [绘图](scripts/basic/plot.py) | `basic_ppo/learning_curves.png`、`basic_bc_ppo/comparison.json` |
| 轨迹跟踪 | [训练](gym_pybullet_drones/course/advanced/train.py) · [评测](gym_pybullet_drones/course/advanced/evaluate.py) | [绘图](scripts/advanced/plot.py) | `tracking_ablation/ablation_summary.csv`、`tracking_ppo/ablation_summary.csv` |
| 抗扰悬停 | [训练](gym_pybullet_drones/course/challenge/train.py) · [评测](gym_pybullet_drones/course/challenge/evaluate.py) | [绘图](scripts/challenge/plot.py) | `challenge_ablation/ablation_summary.csv`、`challenge_history/five_methods.csv` |

<a id="experiments"></a>

## 分步复现训练与评估

单独运行实验时，先在仓库根目录设置输出路径。若要复用一键复现的结果，请设置 `out=results/reproduce`，其中优化版跟踪微调目录为 `$out/tracking_ppo/optimized`。

```bash
out=results
```

悬停微调和跟踪微调共用同一个 BC 起点，挑战任务从悬停微调模型继续训练。每次训练使用新的实验目录，评估时复用该目录。

- `python -m scripts.run` 中训练命令是 `--stage train`，评估命令是 `--stage evaluate`，`--stage all` 可以一次完成整个流程（纯 BC 除外，需单独运行 `--stage evaluate`，且不生成图表）。
- `--jobs` 控制最大并发数。默认并行训练种子 11、23、37。设为 `--jobs 1` 时依次训练。
- PPO 用固定的 10 个验证初态选择各训练种子的最佳检查点。最终评估使用另外 100 个初态，每个策略在每条轨迹或每种扰动场景下使用相同的测试初态。

### 实验 1 · 单机悬停

#### 行为克隆（BC）

用 PID 的悬停示范训练一次。

```bash
# 训练
python -m scripts.run --task hover --stage train --bc --output "$out/bc"

# 评估
python -m scripts.run --task hover --stage evaluate --output "$out/bc"
```

#### 悬停基线

从随机权重训练 PPO。奖励函数惩罚位置误差与姿态/角速度，关闭速度惩罚，保留存活奖励和失败惩罚。

悬停目标为 `(0, 0, 1)` 米。初始位置相对目标在 X、Y 方向各采样 ±0.25 米、Z 方向采样 ±0.30 米，同时随机化姿态和速度。回合长 8 秒。成功要求回合正常完成，且最后 2 秒的三维距离误差始终不超过 10 厘米。学习曲线使用同一奖励权重计算 PPO 和 PID 的验证回报。

```bash
# 训练
python -m scripts.run --task hover --stage train \
  --lr 3e-4 --log-std-init -1.5 --steps 524288 \
  --velocity-scale 0 --attitude-scale 1 --output "$out/basic_ppo"

# 评估
python -m scripts.run --task hover --stage evaluate --output "$out/basic_ppo"
```

#### 悬停微调

从 BC 继续训练 PPO。奖励函数只惩罚位置误差，保留存活奖励和失败惩罚。

```bash
# 训练
python -m scripts.run --task hover --stage train --source "$out/bc" \
  --lr 1e-5 --log-std-init -3.5 --steps 262144 \
  --velocity-scale 0 --attitude-scale 0 --output "$out/basic_bc_ppo"

# 评估
python -m scripts.run --task hover --stage evaluate --output "$out/basic_bc_ppo"
```

### 实验 2 · 轨迹跟踪

#### 奖励消融

**跟踪达标**要求无人机正常飞满 8 秒，且后 6 秒的平均三维距离误差不超过 10 厘米。前 2 秒留给无人机从随机初态追上轨迹。之后以 30 Hz 采样，逐步计算实际位置与同一时刻参考位置的欧氏距离，再对第 61 至 240 步取平均，记为 `after_2s_cm`。

圆形、8 字各测试 100 个回合。两项比率均以相应轨迹的全部测试回合为分母，合并统计时分母为 200。

| 指标 | 计入分子的回合 |
|---|---|
| 完成率 `completion_pct` | 飞满 240 步且全程未触发失败条件 |
| 跟踪达标率 `tracking_success_pct` | 完成回合且 `after_2s_cm ≤ 10` |

全程 IAE 包含起始 2 秒。提前终止时，按最后位置补足剩余时段计算 IAE，该回合记为未完成、未达标。训练选模先比较验证集的失败次数，次数相同时选平均 IAE 较低的检查点。

位置误差是任务目标，速度误差衡量参考轨迹的跟随节奏，姿态和角速度误差约束机体与参考姿态的偏离。每步奖励为 `1 - 10‖位置误差‖² - λv‖速度误差‖² - λa(2‖姿态误差‖² + 0.05‖角速度误差‖²) - 10×失败标志`。四组从随机权重训练，保持种子、训练预算、验证频率和 PPO 参数一致。

| 组别 | `--velocity-scale` | `--attitude-scale` |
|---|---|---|
| `position`（基线） | 0 | 0 |
| `velocity` | 1 | 0 |
| `attitude` | 0 | 1 |
| `full` | 1 | 1 |

```bash
for row in 'position 0 0' 'velocity 1 0' 'attitude 0 1' 'full 1 1'; do
  read -r variant velocity attitude <<< "$row"
  python -m scripts.run --task tracking --stage all \
    --velocity-scale "$velocity" --attitude-scale "$attitude" \
    --output "$out/tracking_ablation/$variant" || break
done
python -m scripts.ablation --task tracking --output "$out/tracking_ablation"
```

`episodes.csv` 用 `tracking_success` 标记每个回合是否达标（1 或 0）。每组的 `summary.csv` 和跨组的 `ablation_summary.csv` 分别列出圆形（`circle`）、8 字（`eight`）和合并结果（`both`）。`scores.png` 并列展示各策略在两条轨迹上的 IAE、完成率与达标率。

#### 轨迹跟踪微调

先准备悬停 BC 的三个种子模型（见上文 `$out/bc`）。下方命令只惩罚位置误差，保留存活奖励和失败惩罚。跟踪微调默认用 `optimized`，可通过 `--tracking-profile original` 复现原版。

| 参数 | 原版 original | 优化版 optimized |
|---|---|---|
| 动作初始 log 标准差 | -3.5 | -4.6 |
| 价值网络输出层 | 沿用 BC 随机初值 | 权重置零，偏置为 1/(1−γ) ≈ 100 |
| 验证选模范围 | 仅 PPO 更新后 | 包含第 0 步迁移 BC |

两版都将新增的三个输入权重置零，初始确定性动作保持一致。降低探索噪声可以减小微调初期的动作扰动。价值初值按每步奖励约 1 的折扣回报估算。验证失败次数和 IAE 均相同时保留更早的模型。若 `best_validation.json` 中 `steps=0`，选中的仍是迁移 BC，不能将其成绩归为 PPO 提升。

```bash
# 训练
python -m scripts.run --task tracking --stage train --source "$out/bc" \
  --lr 1e-5 --tracking-profile optimized --steps 262144 \
  --velocity-scale 0 --attitude-scale 0 --output "$out/advanced_bc_ppo"

# 评估
python -m scripts.run --task tracking --stage evaluate --output "$out/advanced_bc_ppo"
```

如需三组对照，使用下面的命令即可，无需再单独训练上面的优化版。纯迁移 BC 复用原版第 0 步的确定性评估。

```bash
for profile in original optimized; do
  python -m scripts.run --task tracking --stage all --source "$out/bc" \
    --tracking-profile "$profile" --lr 1e-5 --steps 262144 \
    --velocity-scale 0 --attitude-scale 0 --output "$out/tracking_ppo/$profile" || break
done
python -m scripts.ablation --task tracking_ppo --output "$out/tracking_ppo"
```

汇总要求两组使用相同来源、预算和奖励参数，并使用各自默认探索噪声。`ablation_by_seed.csv` 记录所选步数，`ablation_summary.csv` 的 `step_zero_models` 统计选中初始模型的种子数。`_delta` 为各方法减去迁移 BC 的配对差值，IAE 为负表示误差降低，达标率为正表示提高（百分点）。该实验比较整套改动，无法分离每项改动的贡献。

### 实验 3 · 抗扰悬停与域随机化消融

各组从悬停微调实验中相同种子的 `best_model.zip` 继续训练。`clean` 组用无扰动环境继续训练同样步数，作为衡量域随机化收益的基线。已有评估还包含 PID 和未经继续训练的源模型，可在各组 `summary.csv` 中查看。

| 训练组 | `--wind-n`（N） | `--mass-fraction` |
|---|---|---|
| `clean`（基线） | 0 | 0 |
| `wind` | 0.012 | 0 |
| `mass` | 0 | 0.10 |
| `joint` | 0.012 | 0.10 |

```bash
for row in 'clean 0 0' 'wind 0.012 0' 'mass 0 0.10' 'joint 0.012 0.10'; do
  read -r variant wind mass <<< "$row"
  python -m scripts.run --task challenge --stage all --source "$out/basic_bc_ppo" \
    --wind-n "$wind" --mass-fraction "$mass" --velocity-scale 0 --attitude-scale 0 \
    --output "$out/challenge_ablation/$variant" || break
done
python -m scripts.ablation --task challenge --output "$out/challenge_ablation"
```

所有训练组使用相同的四种验证场景。批量测试另加 `stress`，各训练组的测试范围固定为 0.012 N 和 10%，压力测试采用更强的扰动。训练参数 `--wind-n` 和 `--mass-fraction` 只改变训练环境。

三种消融任务（`tracking`、`tracking_ppo`、`challenge`）均通过 `scripts.ablation` 生成 `ablation_by_seed.csv` 和 `ablation_summary.csv`。`_delta` 等于实验组指标减去同一训练种子的基线指标，`_sd` 是跨训练种子的样本标准差。误差的差值以各指标原单位计，完成率或成功率的差值以百分点计。

### 实验 4 · 积分观测增强 PPO

启用 `--integral-obs`，将原始 12 维观测与三个位置误差积分特征拼接。每回合清零，前 1.5 秒不累积，之后每步使用当前误差更新 `J = clip(J + dt * (p - target), -0.30, 0.30)`，追加 `J / 0.30`。积分特征无量纲。原始位置、奖励、动作和物理参数保持不变。策略网络和价值网络首层的新增列及对应 Adam 动量从零开始，其他参数沿用同种子的悬停检查点。实验 5 的固定积分补偿保持独立。

完成实验 3 的 `joint` 组后，使用该组保存的悬停源模型训练。若已有积分观测模型和评估结果，可跳过此步。五组对比还需要实验 5 的固定积分补偿结果，汇总命令放在实验 5 之后。

```bash
python -m pip install "tensorboard>=2.16,<3"
python -m scripts.run --task challenge --stage all --jobs 3 \
  --source "$out/challenge_ablation/joint/source" --output "$out/challenge_history" --integral-obs \
  --wind-n 0.012 --mass-fraction 0.10 --velocity-scale 0 --attitude-scale 0 \
  --steps 262144 --eval-every 16384 --lr 1e-5
```

每个种子的进度写入 `$out/challenge_history/seed_*.log`。内存不足时可调低 `--jobs`。如需单独重跑评估，使用 `python -m scripts.run --task challenge --stage evaluate --output "$out/challenge_history"`。

可选录像命令为 `python -m gym_pybullet_drones.course.challenge.video --output "$out/challenge_history" --fps 15`。不要附加实验 5 的 `--integral`。

### 实验 5 · PPO 加位置积分补偿

在完成上面的 `clean` 和 `joint` 批量评测后，运行以下命令。录像需要 PATH 中有支持 libx264 的 FFmpeg。省略 `--tensorboard` 可跳过训练日志转换。

```bash
python -m pip install "tensorboard>=2.16,<3"
base="$out/challenge_ablation"
python -m scripts.challenge_check --output "$base/joint" &&
python -m scripts.challenge_integral --output "$base/clean" &&
python -m scripts.challenge_integral --output "$base/joint" --tensorboard
```

以下录像和曲线查看步骤可选。

```bash
python -m gym_pybullet_drones.course.challenge.video --integral --fps 15 \
  --output "$base/joint" --video-dir "$base/joint/integral"
# 查看历史 PPO 训练和验证曲线
tensorboard --logdir "$base/joint/integral/tensorboard"
```

[积分策略](gym_pybullet_drones/course/challenge/integral.py)冻结已选 PPO 权重，每回合清零，前 1.5 秒保持原控制。之后每个控制步按各轴更新 `I = clip(I + 0.6 * dt * (p - target), -0.18, 0.18)`，仅将策略输入的前三维换成 `p - target + I`。奖励、误差统计和达标判据均使用真实轨迹。增益由种子 11 在 10 个联合扰动验证初态上的五档试验选定。独立复核沿用报告中的 7000、8000、9000、10000、11000 起始的各 20 个初态。

每组的 `integral/` 保存逐回合轨迹、`by_seed.csv`、`summary.csv`、`training.png` 和 `overview.png`。联合组另有 `gain_validation.csv` 和 `fresh_stress.csv`。TensorBoard 从原始 `updates.csv`、`validation.csv` 转换，积分补偿没有新增训练步。

| 方法 | 联合 XYZ MAE（cm） | 压力 XYZ MAE（cm） | 压力达标率（%） |
|---|---:|---:|---:|
| PID | 0.968 | 1.837 | 100 |
| 无扰动续训 | 1.358 ± 0.063 | 4.164 ± 0.137 | 62.67 ± 4.51 |
| 联合随机化 | 1.353 ± 0.067 | 4.151 ± 0.140 | 63.00 ± 4.58 |
| 无扰动续训 + 积分 | 0.165 ± 0.003 | 0.504 ± 0.012 | 100 ± 0 |
| 联合随机化 + 积分 | 0.165 ± 0.004 | 0.506 ± 0.014 | 100 ± 0 |

各学习方法报告 11、23、37 三个训练种子的均值 ± 样本标准差，每个场景每种子 100 回合。PID 只测一次。两组加积分后的差异很小，主要收益来自积分反馈。联合随机化加积分在额外压力复核中为 0.512 ± 0.013 cm，300 回合全部达标。结论限于当前仿真扰动范围。

### 实验 4 与实验 5 的五组对比

完成实验 4 的评估和实验 5 的 `joint` 组积分补偿评估后，运行以下命令。汇总前会核对两组的源模型、训练参数和测试初态。

```bash
python -m scripts.challenge_history --output "$out/challenge_history" \
  --baseline "$out/challenge_ablation/joint"
```

`$out/challenge_history/five_methods.csv` 记录五种场景的稳态 XYZ MAE、成功率和越界率。下表选取联合扰动和压力测试，统计口径与实验 5 相同。

| 方法 | 联合 XYZ MAE（cm） | 压力 XYZ MAE（cm） | 压力达标率（%） |
|---|---:|---:|---:|
| PID | 0.968 | 1.837 | 100.00 |
| 悬停源 PPO | 1.349 ± 0.051 | 4.162 ± 0.118 | 63.00 ± 5.00 |
| 联合随机化 PPO | 1.353 ± 0.067 | 4.151 ± 0.140 | 63.00 ± 4.58 |
| 联合随机化 PPO + 积分观测 | 1.313 ± 0.038 | 4.078 ± 0.107 | 66.67 ± 3.21 |
| 联合随机化 PPO + 固定积分补偿 | 0.165 ± 0.004 | 0.506 ± 0.014 | 100.00 ± 0.00 |

在这三个训练种子上，相比联合随机化 PPO，加入积分观测后，压力测试的平均误差降低约 0.073 cm，达标率提高 3.67 个百分点。固定积分补偿的改善幅度更大，压力测试中 300 个回合全部达标。

## 单种子评估

从已有实验中选择一个训练种子的模型进行评估。下例使用种子 11，也可将 `seed` 改为 `23` 或 `37`。每个场景使用相同的 100 个测试回合。抗扰悬停的 `--scenario` 可选 `clean`、`wind`、`mass`、`joint`（默认）和 `stress`。

<details>
<summary>展开单种子评估命令</summary>

```bash
out=results
seed=11

# 行为克隆
python -m gym_pybullet_drones.course.basic.evaluate --run "$out/bc/seed_${seed}"

# 悬停基线与微调
python -m gym_pybullet_drones.course.basic.evaluate --run "$out/basic_ppo/seed_${seed}"
python -m gym_pybullet_drones.course.basic.evaluate --run "$out/basic_bc_ppo/seed_${seed}"

# 轨迹跟踪基线与微调
python -m gym_pybullet_drones.course.advanced.evaluate --run "$out/tracking_ablation/position/seed_${seed}"
python -m gym_pybullet_drones.course.advanced.evaluate --run "$out/advanced_bc_ppo/seed_${seed}"

# 抗扰悬停
python -m gym_pybullet_drones.course.challenge.evaluate --run "$out/challenge_ablation/joint/seed_${seed}" --scenario joint
```

</details>

## 模型与指标

- 训练在 `<output>/seed_<seed>/` 下保存 `config.json` 和模型。PPO 的 `validation.csv` 记录验证曲线，`best_validation.json` 记录最佳检查点的步数和指标。
- `--source` 指向源实验根目录，`--run` 指向具体种子目录。单模型评估默认使用 `best_model.zip`，可用 `--stage initial best final` 评估三个检查点。纯 BC 只有 `initial_model.zip`。
- 单模型评估时，将 `--run ...` 换成 `--policy pid --output <目录>` 可评估 PID。

批量评估时，各模型在每种场景下测试相同的 100 个回合，再汇总三个训练种子的均值和样本标准差。

| 任务 | 指标 | 批量评估的主要输出 |
|---|---|---|
| [悬停](gym_pybullet_drones/course/basic/evaluate.py) | 成功率、最后 2 秒的三轴平均绝对误差（XYZ MAE）和高度 MAE | `comparison.json`、`learning_curves.png` |
| [跟踪](gym_pybullet_drones/course/advanced/evaluate.py) | 圆形和 8 字轨迹的完成率、跟踪达标率、全程 IAE（m·s） | `summary.csv`、`scores.png`、`paths.png` |
| [挑战](gym_pybullet_drones/course/challenge/evaluate.py) | 无扰动、风扰、质量变化、联合扰动和压力测试下的稳态误差与成功率 | `summary.csv`、`overview.png` |

<a id="parameters"></a>

## 可调参数与默认值

| 可选参数 | 默认值 |
|---|---|
| `--lr` | 从头训练 `3e-4`，微调和挑战 `1e-5` |
| `--tracking-profile` | 仅跟踪微调，默认 `optimized`，可选 `original` |
| `--log-std-init` | 从头训练 `-1.5`，悬停和原版跟踪微调 `-3.5`，优化版跟踪微调 `-4.6`，挑战继承模型 |
| `--steps` | 悬停基线 `524288`，跟踪基线 `1048576`，微调和挑战 `262144` |
| `--eval-every` | 从头训练 `32768`，微调和挑战 `16384` |
| `--velocity-scale` | `1` |
| `--attitude-scale` | `1` |
| `--action-layout` | `motor` |
| `--bc` | `false` |
| `--source` | 从头训练 `None` |
| `--wind-n` | `0.012` |
| `--mass-fraction` | `0.10` |
| `--integral-obs` | `false`，仅用于挑战任务训练 |
| `--stage` | `all` |
| `--jobs` | `3` |

## 训练记录

PPO 将验证指标写入 `validation.csv`，批量评估可生成对应的学习曲线。如需自动记录 TensorBoard 事件，请在启动 PPO 训练前运行 `python -m pip install "tensorboard>=2.16,<3"`。在另一终端进入仓库根目录，设置相同的 `out` 路径后，运行 `tensorboard --logdir "$out"` 查看曲线。

## 代码来源

本项目复用 [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones) 的仿真环境和 PID 控制器，以及 [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) 的 PPO 实现。

上游项目的技术细节见 [Panerati 等，IROS 2021](https://doi.org/10.1109/IROS51168.2021.9635857)。仓库沿用 [MIT 许可证](LICENSE)。
