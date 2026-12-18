# 无人机课程任务

`basic` 负责悬停，`advanced` 负责圆形和 8 字轨迹跟踪。三个任务都用 `env → train → evaluate → compare` 组织代码。**实验变体通过 argparse 选择**，例如同一个 `basic.train` 可用 `--experiment hover`、`bc` 或 `lr`。

从仓库根目录运行示例。已有完整结果、想批量训练或重新画图时，直接看 [scripts/README.md](../../scripts/README.md)。

## 脚本对应表

| 职责 | 基础任务 | 进阶任务 |
|---|---|---|
| 定义环境、动作、奖励和 PID 接口 | [basic/env.py](basic/env.py)　12 维悬停观测 | [advanced/env.py](advanced/env.py)　15 维跟踪观测、参考轨迹、奖励开关 |
| 训练或迁移一个种子 | [basic/train.py](basic/train.py)　纯 PPO、PID 行为克隆（BC）、BC 消融、学习率微调 | [advanced/train.py](advanced/train.py)　迁移悬停 BC，按奖励组微调 |
| 独立评测 | [basic/evaluate.py](basic/evaluate.py)　稳态误差、成功率和回报 | [advanced/evaluate.py](advanced/evaluate.py)　全程误差积分、完成率和逐步轨迹 |
| 跨种子对比 | [basic/compare.py](basic/compare.py)　悬停对照、BC 和学习率统计 | [advanced/compare.py](advanced/compare.py)　核对配对初值、重算积分、统计奖励效应 |
| 绘图 | [scripts/basic/plot.py](../../scripts/basic/plot.py) | [scripts/advanced/plot.py](../../scripts/advanced/plot.py) |
| 仿真录像 | 暂无 | [advanced/video.py](advanced/video.py)　回放并核对轨迹，生成 MP4 |

[common.py](common.py) 集中管理实验分组、种子、CSV、命令行选项和检查点评测流程。[training.py](training.py) 复用 PPO 配置、BC 模型检查、验证回调、选模和更新诊断。[challenge/](challenge/) 在悬停环境上实现风扰与质量随机化，采用单独的训练和评测入口。

## 准备与快速验证

首次安装请参考[仓库说明](../../README.md#installation)。本机使用 Python 3.12 的 `rl_drones` 环境。示例只加载自己训练的可信模型。

```bash
conda activate rl_drones
python -m pip install -e . tensorboard
python -m pytest -q tests/test_course_tracking.py tests/test_course_cli.py
```

下面的示例检查两套环境和共享参数，不训练模型。

```bash
python - <<'PY'
from gym_pybullet_drones.course.basic.env import CourseHover
from gym_pybullet_drones.course.advanced.env import CourseTracking
from gym_pybullet_drones.course.common import BC_GROUPS
from gym_pybullet_drones.course.training import PPO_KWARGS

print(BC_GROUPS, PPO_KWARGS["n_steps"])
for cls in (CourseHover, CourseTracking):
    env = cls()
    try:
        obs, _ = env.reset(seed=11)
        print(cls.__name__, obs.shape, env.action_space.shape)
    finally:
        env.close()
PY
```

## 共用参数

| 参数 | 用法 |
|---|---|
| `--output` | 训练和对比时指定实验根目录。评测时可另指定保存目录，已有同名评测数据会更新 |
| `--seed`、`--group` | 一个训练种子和实验组。基础 hover 无需分组，两项任务的 A–D 含义不同 |
| `--steps`、`--eval-every` | 训练步数与验证间隔，均为 2,048 的正整数倍。标准消融使用 131,072 和 16,384 |
| `--learning-rate`、`--source` | PPO 学习率和已有 BC 的父目录。来源目录包含 `seed_11/config.json`、`seed_11/initial_model.zip` 等 |
| `--policy` | 直接评测 `pid` 或某个模型 ZIP，与 `--run` 二选一 |
| `--run`、`--stage` | 传入一个种子目录，可同时选择 `initial best final`。默认 best，纯迁移 BC 默认 initial |

训练会新建种子目录，重复试验请更换输出目录。第 0 步模型存为 `initial_model.zip`，不参与 PPO 选优。正步数候选中，悬停先最大化成功率再最小化稳态 XYZ MAE，跟踪先最小化失败次数再最小化 IAE。另存 `best_model.zip`、`final_model.zip`、`validation.csv` 和训练日志。

## 基础任务

### 单机悬停

短训练只验证接口。完整悬停基线省略步数选项，默认 524,288 步，每 32,768 步验证一次。

```bash
python -m gym_pybullet_drones.course.basic.train --seed 11 --steps 2048 --eval-every 2048 --output results/smoke
python -m gym_pybullet_drones.course.basic.evaluate --run results/smoke/seed_11 --stage best
python -m gym_pybullet_drones.course.basic.evaluate --policy pid --output results/smoke/pid_test
```

正式多种子对照可按下列顺序运行。若要在普通悬停中启用行为克隆，三条训练命令都加 `--pid-warm-start`，使用新的输出目录和默认 motor 动作布局。

```bash
python -m gym_pybullet_drones.course.basic.train --seed 11 --output results/hover
python -m gym_pybullet_drones.course.basic.train --seed 23 --output results/hover
python -m gym_pybullet_drones.course.basic.train --seed 37 --output results/hover
python -m gym_pybullet_drones.course.basic.compare --experiment hover --output results/hover --seeds 11 23 37
python -m scripts.basic.plot --experiment hover --output results/hover
```

普通悬停的 `compare` 直接评测 PID 和至少两个不同种子的最佳模型，若使用 BC 也评测初始模型，输出 `comparison.json` 和 `pid_validation.json`。单模型评测输出 `episodes.csv` 和 `summary.json`，使用 100 个固定初值，误差字段后缀 `_m` 表示米。

### BC 消融和学习率微调

| BC 组 | 是否先模仿 PID | 初始 log_std |
|---|---|---:|
| A | 否 | −1.5 |
| B | 否 | −3.5 |
| C | 是 | −1.5 |
| D | 是 | −3.5 |

BC 消融统一使用学习率 1e-4，由组别决定是否模仿和探索强度。以下命令先训练一个 D 组种子，再从同一个初始模型微调。更换 `--group` 或 `--learning-rate` 即可切换配置。

```bash
python -m gym_pybullet_drones.course.basic.train --experiment bc --group D --seed 11 --output results/bc_one
python -m gym_pybullet_drones.course.basic.evaluate --run results/bc_one/D/seed_11 --stage initial best final
python -m gym_pybullet_drones.course.basic.train --experiment lr --source results/bc_one/D --learning-rate 1e-5 --seed 11 --output results/lr_one
python -m gym_pybullet_drones.course.basic.evaluate --run results/lr_one/1e-5/seed_11 --stage best final
```

每阶段数据写入 `test_initial/`、`test_best/` 或 `test_final/`。微调额外记录 `updates.csv`。上面只生成一个种子的结果，完整分组对比需使用[批量流程](../../scripts/README.md)准备全部种子、组别及 BC 基准。

```bash
python -m gym_pybullet_drones.course.basic.compare --experiment bc --output results/bc_2x2
python -m gym_pybullet_drones.course.basic.compare --experiment lr --output results/lr_repeat
```

## 进阶任务

| 跟踪组 | 作用 |
|---|---|
| PID | 仓库位置和速度控制器 |
| BC_raw | 使用原始姿态和角速度评测 12 维悬停 BC |
| BC | 迁移到 15 维，使用参考姿态和角速度误差，未做 PPO 更新 |
| A | 存活奖励、位置误差和失败惩罚 |
| B | 在 A 上加入线速度误差惩罚 |
| C | 在 A 上加入姿态和角速度误差惩罚 |
| D | 同时启用 B、C 的额外惩罚 |

进阶任务默认 `--experiment tracking`。例子使用已有 D 组三个 BC 起点。如从头复现，先执行[批量 BC 实验](../../scripts/README.md)，再将首行来源改为 `results/bc_2x2/D`。只运行 PID 时无需准备模型。

```bash
python -m scripts.run --experiment tracking --prepare-only --source results/bc_2x2_20261217/D --output results/track_one
python -m gym_pybullet_drones.course.advanced.evaluate --policy pid --output results/track_one/PID
python -m gym_pybullet_drones.course.advanced.evaluate --policy results/track_one/sources/seed_11/initial_model.zip --raw-attitude --output results/track_one/BC_raw/seed_11
python -m gym_pybullet_drones.course.advanced.train --group BC --seed 11 --output results/track_one
python -m gym_pybullet_drones.course.advanced.evaluate --run results/track_one/BC/seed_11
python -m gym_pybullet_drones.course.advanced.train --group A --seed 11 --output results/track_one
python -m gym_pybullet_drones.course.advanced.evaluate --run results/track_one/A/seed_11 --stage best
python -m gym_pybullet_drones.course.advanced.video --output results/track_one
```

每个模型分别测试圆形和 8 字各 100 回合。主评测文件 `test.json`、`episodes.csv`、`trajectories.npz` 保存在对应模型目录。其他阶段写入 `test_<stage>/`，避免覆盖主评测。录像依赖 FFmpeg，按测试初值 2000 和训练种子 11 回放以上四个控制器，生成 `tracking.mp4`、`preview.png`。

完整七组结果准备好后，可重新计算全回合三维误差积分（IAE，单位 m·s）和奖励消融效应。

```bash
python -m gym_pybullet_drones.course.advanced.compare --output results/tracking_repeat
python -m scripts.advanced.plot --output results/tracking_repeat
```

## 悬停奖励开关与训练中点

`basic.train` 的 `--reward-group` 与 `--experiment bc` 的 `--group` 相互独立。A 组保留存活、位置和失败项，B 加入速度，C 加入姿态与角速度，D 保留全部悬停项。默认 D 与原实验一致。共享的是跟踪实验的开关，悬停的权重依次仍为 5、0.2、0.5、0.02。默认评测环境对所有模型统一按原 D 组计算回报。

`--experiment lr` 可用 `--log-std-init` 重设载入的 BC 策略四个电机的对数标准差，默认 −3.5。可选 `--save-half` 要求训练中点是验证步，保存 half_best_model.zip、half_final_model.zip 和 half_best_validation.json。独立评测这两个模型时用 `--policy` 指向对应 ZIP。单次实验示例

```bash
python -m gym_pybullet_drones.course.basic.train --experiment lr --source results/ppo_lr_20261217/baseline --seed 11 --learning-rate 1e-5 --log-std-init -3.5 --reward-group A --steps 262144 --save-half --output results/hover_A
```

完整批量实验见 [scripts 说明](../../scripts/README.md)。

## 挑战任务 · 风扰与质量不确定性

[环境](challenge/env.py) 继承 CourseHover，固定悬停奖励 A、12 维观测和 4 维电机指令。clean、wind、mass、joint 对应训练时关闭随机化、只随机风力、只随机质量、同时随机两者。stress 只用于外推测试。仿真质量按回合改变，转动惯量与电机标定保持原值。每个物理子步在当前质心施加世界坐标系水平外力。用相同种子重置时，各场景共享起始状态，独立的扰动随机数流保持风力和质量参数配对。

[训练](challenge/train.py) 从已有悬停策略的 best_model.zip 继续训练，保留 Adam 状态与已学习的动作标准差。每组均追加 131,072 步。四个域等权验证，先最大化成功率，再最小化稳态 XYZ MAE。[评测](challenge/evaluate.py) 同时评估 PID、原模型、四组微调策略，并保留逐步位置误差。[统计](challenge/compare.py) 核对模型与初始条件、重算稳态误差和成功率，输出跨种子汇总和配对效应。运行命令见 [scripts 说明](../../scripts/README.md)。
