# 单机悬停实验

学习控制器使用 PyBullet 采样的状态转移辨识悬停动力学，再求解线性二次调节器（LQR）。在 1 m 目标高度下，三个训练种子的策略各自通过了全部 64 个测试起点。仓库自带的 DSLPIDControl 通过了相同起点中的 41 个。

![跨三个训练种子的学习曲线、PID 基线与稳态高度误差](comparison.png)

## 安装与一键复现

在此仓库根目录、已创建的本地 `mouse` 分支上运行。Linux 需要 C/C++ 编译工具来构建 PyBullet，Ubuntu 可通过 `sudo apt install build-essential` 安装。

```bash
git switch mouse
conda create -n drones python=3.12 -y
conda activate drones
python -m pip install -e '.[hover]'
```

以下一条命令训练三个策略，运行独立评测，记录 TensorBoard 曲线，并生成 CSV 汇总和 PNG 图。默认写入 `results/hover_benchmark/`，也可在命令末尾指定输出目录。

```bash
bash experiments/hover/reproduce.sh
```

直接查看随仓库提供的训练记录，运行以下命令，然后在浏览器打开终端显示的本地地址。查看新生成的记录时将日志目录改为 `results/hover_benchmark/tensorboard`。

```bash
tensorboard --logdir experiments/hover/tensorboard
```

可分别运行三个阶段。评测读取保存的增益，绘图只读取 CSV。

```bash
python -m gym_pybullet_drones.examples.hover_train --seeds 7 19 43 --height 1
python -m gym_pybullet_drones.examples.hover_evaluate --test-episodes 64
python -m gym_pybullet_drones.examples.hover_plot
```

每个阶段都接受 `--output` 指定同一个实验目录。本次环境为 Python 3.12.16、PyBullet 3.2.7、NumPy 2.5.5、SciPy 1.18.1 和 TensorBoard 2.22.0。

## 独立测试结果

| 测试指标 | 学习控制器，均值 ± 样本标准差 | 仓库 PID |
| --- | ---: | ---: |
| 稳定悬停成功率 | 100.0% ± 0.0 个百分点 | 64.1%（41/64） |
| 固定时长评分 | −11.885 ± 0.019 | −2144.174 |
| 末 2 秒高度 RMSE | 0.623 ± 0.027 mm | 4.136 mm |
| 末 2 秒三维位置 RMSE | 0.637 ± 0.030 mm | 15.422 mm |
| 末 2 秒姿态 RMSE | 0.00200° ± 0.00043° | 1.029° |

每个策略复用相同的 64 个测试起点（种子 30000–30063）。成功要求在最后 2 秒的每个控制步同时满足三维位置误差小于 5 cm、姿态误差小于 5°、线速度小于 0.1 m/s。PID 提前失败 23 次。成功率和评分包括全部起点。

为逐起点比较稳态误差，表中三个 RMSE 使用所有策略和 PID 都完整飞行 8 秒的 41 个起点。先在每个回合的最后 96 个采样点计算 RMSE，再对起点取平均，最后对三个独立训练种子取均值和样本标准差（分母为 2）。PID 使用固定参数，在同一组起点计算一次。逐回合数据也保留了每个策略单独完成的回合。

## 学习曲线和实验设置

- 每个种子独立生成 256 个单步转移。0 步对应四个电机保持悬停转速。所有检查点均使用相同的 12 个验证起点（种子 10000–10011）。24、32、64 个训练样本时的验证成功率分别为 91.7% ± 0.0、97.2% ± 4.8、100% ± 0.0 个百分点，PID 为 75%。64 个样本以后，三个策略在验证集上均保持全数通过。
- TensorBoard 中的 `seed_7`、`seed_19`、`seed_43` 包含各自七个检查点的验证曲线。横轴为训练转移数。`aggregate` 记录跨种子均值、样本标准差和固定 PID 基线。图中阴影表示 ±1 个样本标准差。
- 实验继承 HoverAviary，使用 CF2X、240 Hz 物理仿真和 48 Hz 控制。目标位置为 (0, 0, 1) m，目标姿态为水平、偏航角零。两种控制器使用相同的四电机 RPM 接口和物理限幅，每个回合重置 PID。
- 测试各维独立均匀采样。水平坐标各为 ±0.5 m，高度为 0.4–1.6 m，滚转和俯仰角各为 ±0.18 rad，偏航角为 ±0.6 rad。各轴线速度为 ±0.25 m/s，角速度为 ±0.4 rad/s。结果适用于这一范围内的仿真采样。
- 单步奖励为 `-(||位置误差||² + ||姿态误差||²)`。位置以米计，姿态采用滚转、俯仰和偏航角误差向量，以弧度计。到达目标后继续计时，触地、飞出 Hover 的位置边界或滚转、俯仰超过 0.4 rad 均计为失败。图左按 384 个控制步评分，每个缺失步扣 16 分，避免提前结束因少累积负奖励而获益。CSV 同时记录原始累计奖励 `raw_return` 和补齐后的 `score`。
- 训练时在上述范围的 20% 内独立重置，围绕已知悬停推力随机扰动各电机（±8%），拟合 12 维状态、4 维输入的离散线性模型。LQR 设计代价包括位置和姿态平方误差，以及权重为 10 的电机相对悬停推力偏差平方项。

[逐检查点均值与标准差](learning_summary.csv) · [各训练种子的测试结果与汇总](test_summary.csv) · [逐回合验证数据](learning.csv) · [逐回合测试数据](test.csv) · [已训练的三个策略](policy.npz)
