# 四旋翼无人机控制

本项目在 PyBullet 中训练 Crazyflie 四旋翼无人机。基础任务比较 PPO 和 PID 的悬停精度，进阶任务跟踪圆形和 8 字轨迹。两项任务都支持从随机权重训练 PPO，或从行为克隆（BC）模型微调。挑战任务检验悬停策略在风扰和质量变化下的表现。

<a id="installation"></a>

## 安装与验证

使用 Python 3.12 和 CPU 即可。代码位于 `jerry` 分支，若已在该分支的仓库根目录，跳过前两行。

```bash
git clone --branch jerry https://github.com/RULEBREAKERJERRY/gym-pybullet-drones.git
cd gym-pybullet-drones
conda create -n rl_drones python=3.12 -y
conda activate rl_drones
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
python -m pip install -e . tensorboard
python -m pip check
python -m pytest -q tests/test_course_*.py
```

<a id="experiments"></a>

## 复现训练与评估

从仓库根目录运行，先在当前终端设置输出路径。

```bash
out=results
```

悬停微调和跟踪微调共用同一个 BC 起点，挑战任务从悬停微调模型继续训练。每次训练使用新的实验目录，评估时复用该目录。

- `python -m scripts.run` 中训练命令是 `--stage train`，评估命令是 `--stage evaluate`，`--stage all` 可以一次完成整个流程（纯 BC 除外，需单独运行 `--stage evaluate`，且不生成图表）。
- `--jobs` 控制最大并发数。默认并行训练种子 11、23、37。设为 `--jobs 1` 时依次训练。

### 行为克隆（BC）

用 PID 的悬停示范训练一次。

```bash
# 训练
python -m scripts.run --task hover --stage train --bc --output "$out/bc"

# 评估
python -m scripts.run --task hover --stage evaluate --output "$out/bc"
```

### 悬停基线

从随机权重训练 PPO。奖励函数惩罚位置误差与姿态/角速度，关闭速度惩罚，保留存活奖励和失败惩罚。

```bash
# 训练
python -m scripts.run --task hover --stage train \
  --lr 3e-4 --log-std-init -1.5 --steps 524288 \
  --velocity-scale 0 --attitude-scale 1 --output "$out/basic_ppo"

# 评估
python -m scripts.run --task hover --stage evaluate --output "$out/basic_ppo"
```

### 悬停微调

从 BC 继续训练 PPO。奖励函数只惩罚位置误差，保留存活奖励和失败惩罚。

```bash
# 训练
python -m scripts.run --task hover --stage train --source "$out/bc" \
  --lr 1e-5 --log-std-init -3.5 --steps 262144 \
  --velocity-scale 0 --attitude-scale 0 --output "$out/basic_bc_ppo"

# 评估
python -m scripts.run --task hover --stage evaluate --output "$out/basic_bc_ppo"
```

### 轨迹跟踪基线

从随机权重训练 PPO。奖励函数只惩罚位置误差，保留存活奖励和失败惩罚。

```bash
# 训练
python -m scripts.run --task tracking --stage train \
  --lr 3e-4 --log-std-init -1.5 --steps 1048576 \
  --velocity-scale 0 --attitude-scale 0 --output "$out/advanced_ppo"

# 评估
python -m scripts.run --task tracking --stage evaluate --output "$out/advanced_ppo"
```

### 轨迹跟踪微调

从 BC 继续训练 PPO。奖励函数只惩罚位置误差，保留存活奖励和失败惩罚。

```bash
# 训练
python -m scripts.run --task tracking --stage train --source "$out/bc" \
  --lr 1e-5 --log-std-init -3.5 --steps 262144 \
  --velocity-scale 0 --attitude-scale 0 --output "$out/advanced_bc_ppo"

# 评估
python -m scripts.run --task tracking --stage evaluate --output "$out/advanced_bc_ppo"
```

### 抗扰悬停

挑战任务从悬停微调实验中各个种子的 `best_model.zip` 继续训练。`--wind-n` 设置水平基础风力上限（N），`--mass-fraction` 设置相对质量偏差上限。奖励函数只惩罚位置误差，保留存活奖励和失败惩罚。

```bash
# 训练
python -m scripts.run --task challenge --stage train --source "$out/basic_bc_ppo" \
  --lr 1e-5 --steps 262144 --wind-n 0.012 --mass-fraction 0.10 \
  --velocity-scale 0 --attitude-scale 0 --output "$out/challenge_ppo_finetune"

# 评估
python -m scripts.run --task challenge --stage evaluate --output "$out/challenge_ppo_finetune"
```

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
python -m gym_pybullet_drones.course.advanced.evaluate --run "$out/advanced_ppo/seed_${seed}"
python -m gym_pybullet_drones.course.advanced.evaluate --run "$out/advanced_bc_ppo/seed_${seed}"

# 抗扰悬停
python -m gym_pybullet_drones.course.challenge.evaluate --run "$out/challenge_ppo_finetune/seed_${seed}" --scenario joint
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
| [跟踪](gym_pybullet_drones/course/advanced/evaluate.py) | 圆形和 8 字轨迹的完成率、全程三维位置误差积分（IAE，m·s） | `summary.csv`、`paths.png` |
| [挑战](gym_pybullet_drones/course/challenge/evaluate.py) | 无扰动、风扰、质量变化、联合扰动和压力测试下的稳态误差与成功率 | `summary.csv`、`overview.png` |

<a id="parameters"></a>

## 可调参数与默认值

| 可选参数 | 默认值 |
|---|---|
| `--lr` | 从头训练 `3e-4`，微调和挑战 `1e-5` |
| `--log-std-init` | 从头训练 `-1.5`，微调 `-3.5`，挑战继承模型 |
| `--steps` | 悬停基线 `524288`，跟踪基线 `1048576`，微调和挑战 `262144` |
| `--eval-every` | 从头训练 `32768`，微调和挑战 `16384` |
| `--velocity-scale` | `1` |
| `--attitude-scale` | `1` |
| `--action-layout` | `motor` |
| `--bc` | `false` |
| `--source` | 从头训练 `None` |
| `--wind-n` | `0.012` |
| `--mass-fraction` | `0.10` |
| `--stage` | `all` |
| `--jobs` | `3` |

## 训练记录

运行 `tensorboard --logdir results` 查看训练曲线。

## 代码来源

本项目复用 [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones) 的仿真环境和 PID 控制器，以及 [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) 的 PPO 实现。

上游项目的技术细节见 [Panerati 等，IROS 2021](https://doi.org/10.1109/IROS51168.2021.9635857)。仓库沿用 [MIT 许可证](LICENSE)。
