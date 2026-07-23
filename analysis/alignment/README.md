# Track-3 有效学习率与 Hyperball 转化补充实验

这个目录是可独立运行的画图包。图与数据已经解耦：所有 `plot_*.py`
只读取 `data/*.csv`，不会访问 TensorBoard、训练代码、checkpoint 或 C/C++
扩展；`tools/export_from_tensorboard.py` 只是可选的原始数据溯源工具。

## 快速运行

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python plot_nominal_effective_lr.py
python plot_effective_lr_schedule.py
python plot_hyperball_conversion.py
python plot_alignment_lr_factor.py
```

默认同时输出 SVG、PDF、PNG 到 `figures/`。SVG 会把当前字体以 base64
嵌入，移动到别的机器也不会丢字体。字体查找顺序是环境变量
`OPENAI_SANS_PATH`、原示例中的 OpenAI Sans 路径、Matplotlib 自带的
DejaVu Sans。本机没有原示例中的 OpenAI Sans，当前随包图使用的是嵌入式
DejaVu Sans，但配色、留白、坐标轴和排版按给定 OpenAI 风格实现。

常用可调参数：

```bash
# CSV 内保留了 native run 的全部 5000 steps；默认图取共同区间 500–3040。
python plot_effective_lr_schedule.py --min-step 500 --max-step 5000 --smooth-window 25
python plot_hyperball_conversion.py --smooth-window 1 --min-step 500
python plot_alignment_lr_factor.py --smooth-window 1 --min-step 500
```

## 严格同名义 LR：MuonWD 与 MuonH

`data/nominal_effective_lr_identical_schedule.csv` 来自最终完成的 run 50/51：
两个 run 均为 seed 0、16 GPU、3040 steps，matrix LR cap 都是 0.025，并逐 step
使用完全相同的 power-1.2 调度。CSV 各含 3040 个 MuonWD/MuonH 点；审计确认
两条 `configured_matrix_lr` 序列的最大绝对差为 0。

`plot_nominal_effective_lr.py` 只读取上述 CSV，x 轴默认从 step 0 开始，输出两张
独立的 `4.7 x 3.2` 无标题图，均有图例、纯线、无 marker、`linewidth=0.5`：

- `nominal_lr_identical_schedule`：名义 matrix LR。两条轨迹严格重合；MuonWD
  用蓝色实线、MuonH 用珊瑚色虚线，使重合关系仍然可见。
- `effective_lr_identical_schedule`：实时测得的几何归一化有效 LR
  `eta_eff_phi = tan(phi) / ||U||_F`，使用 25-step centered mean，仅用于减小
  显示噪声；CSV 保留所有未平滑逐 step 值。

同一名义 LR 下，有效 LR 并不相同：MuonH/MuonWD 的 `eta_eff_phi` 比值在
step 1 为 0.983、step 500 为 2.673、step 3040 为 4.054；step 1–3040
的均值为 3.496。训练日志从第一次真实 optimizer update（step 1）开始，图仅将
x 轴扩展到 0，不为 step 0 伪造有效 LR 点。
CSV 还保留真实 `angular_effective_lr_rad`、更新方向范数、loss 和源 run 路径。

最新的 constant-matrix-LR=0.025 对照使用
`data/nominal_effective_lr_constant_schedule.csv`，由
`tools/export_constant_lr.py` 从 run52/53 的真实 TensorBoard event 导出；对应图为
`figures/nominal_lr_constant_schedule` 和
`figures/effective_lr_constant_schedule`。两张图使用固定的 `4.7 x 3.2` 画布，PNG
尺寸均为 `1034 x 704`，避免不同 y 轴标签造成 tight-crop 尺寸差异。

## 图 1：真实有效学习率随调度变化

`data/effective_lr_schedule.csv` 包含 6 个完成的 seed-0 run，共 24,120
行。所有 run 都是 8 GPU、全局 batch 524,288 tokens、相同模型、数据顺序、
非零初始化与辅助 AdamW 配方。

按当前统一格式输出三张独立的 `4.7 x 3.2` 无标题图片：

- `effective_lr_schedule_configured_lr`：训练日志中的名义 matrix LR。
- `effective_lr_schedule_angular_displacement`：真实 angular step，单位 mrad/update。
- `effective_lr_schedule_geometry_normalized_lr`：按实时更新方向范数归一化的有效 LR。

三图都使用纯线、无 marker、`linewidth=0.5`，默认从 step 500 开始。蓝/绿/珊瑚红
分别表示 Muon/MuonWD/MuonH；实线表示 native scheduler，虚线表示 shared power
1.2 scheduler。每张图都保留图例，不放标题。

- `Native schedulers`：Muon / Muon+WD 的 matrix LR 从 0.025 开始，前 30%
  固定，后 70% 线性衰减；MuonH 从 100-step linear warmup 到 0.03，随后按
  `1 - sqrt(progress)` 衰减。三个 run 均完整到 5000 steps。
- `Shared power 1.2`：三个优化器都使用
  `min(initial_lr, 3.3169534699576625e-6 * (3105 - scheduler_step)^1.2)`；
  完成到 3040 steps。日志 `step=s` 对应刚完成的 `scheduler_step=s-1`。
- `configured_matrix_lr` 直接来自 TensorBoard 的 `update-learning-rate`，
  不是离线重算。
- `angular_effective_lr_rad` 是实际更新前后权重的稳定
  `atan2(tangential, radial)` 角度。
- `eta_eff_phi = tan(phi) / ||U||_F`，其中 `U` 是 Newton–Schulz、形状修正后
  的更新方向。它把角度再按实时更新几何归一化。

共同终点 step 3040 的日志值说明“名义 LR 相同”不等于“真实有效 LR 相同”：

| 调度 | 优化器 | logged LR | angular LR (rad/update) | eta_eff_phi |
| --- | --- | ---: | ---: | ---: |
| Native | Muon | 0.0140071 | 0.00213272 | 7.42748e-6 |
| Native | Muon+WD | 0.0140071 | 0.00320677 | 1.11683e-5 |
| Native | MuonH | 0.00676605 | 0.00672241 | 2.34018e-5 |
| Power 1.2 | Muon | 0.000506048 | 8.72832e-5 | 3.04000e-7 |
| Power 1.2 | Muon+WD | 0.000506048 | 1.24652e-4 | 4.34115e-7 |
| Power 1.2 | MuonH | 0.000506048 | 5.05381e-4 | 1.75985e-6 |

在统一 power 调度的相同 logged LR 下，MuonH 的角度步长约为 Muon+WD 的
4.05 倍、Muon 的 5.79 倍。这正是图中需要补充的真实有效学习率效应：
调度控制名义步长，但动量方向、权重范数、weight decay 与 Hyperball
重归一化共同决定实际 projective step。

angular step 与 geometry-normalized LR 对真实逐 step 指标使用 25-step centered mean
以便阅读；CSV
保留原始逐 step 值，修改 `--smooth-window 1` 即可画完全未平滑的曲线。

## 图 2：Hyperball 与非 Hyperball 的双向对齐

`data/hyperball_conversion.csv` 来自 4 个完整 3250-step run：MuonWD / MuonH
两个 reference，以及两个逐 step、逐矩阵的反解 candidate。每个方向包含
`3250 x 72 = 234,000` 个实际角度匹配点；所有必需点有限且无缺失。

按提供的 Matplotlib 模板生成两张独立的 `4.7 x 3.2` 无标题图片，方便在论文中
自行添加 caption。两图都包含经过 25-step centered mean 的 MuonWD 与 MuonH
reference，并分别加入一个方向的对齐曲线：

- `hyperball_conversion_muonh_align_wd`：MuonWD、MuonH、MuonH align WD。
- `hyperball_conversion_muonwd_align_h`：MuonWD、MuonH、MuonWD align H。

MuonWD、MuonH、MuonH align WD、MuonWD align H 分别使用蓝、珊瑚红、绿、紫色；
reference 使用实线，aligned candidate 使用虚线。所有曲线均不使用 marker，统一
使用 `linewidth=0.5`，两图使用完全相同的 x/y 坐标范围。完整 3250 steps 上，
原始 MuonWD-vs-MuonH 平均绝对 gap
为 `0.017412`，显著大于两个 alignment 配对的 `0.004311` 和 `0.002718`。
图中 x 轴默认从 step 500 开始，但 CSV 仍保留完整 3250 steps；可通过
`--min-step` 修改显示起点。平滑在完整序列上完成后再裁剪，step 500 附近不会
出现由截断导致的 centered-mean 边界偏差。

逐矩阵反解 LR、角度误差与逐 step loss gap 仍完整保存在 CSV 中，但不再塞入
主图；这样每张图只回答“一个 alignment 是否跟随对应 reference”这一件事。

设 `c=<W,U>/(||W|| ||U||)`、目标角为 `phi`：

- 用 MuonH 跟随 MuonWD 时，逐矩阵反解
  `h = tan(phi) / (sqrt(1-c^2) + tan(phi)c)`，并用 20 次 BF16-aware refinement
  选择实际存储后最接近目标的 LR。
- 用 MuonWD 跟随 MuonH 时，含 LR-coupled decoupled weight decay 的闭式解为
  `eta = tan(phi)||W|| / (||U||sqrt(1-c^2) + tan(phi)(lambda||W|| + ||U||c))`。

完整运行结果：

| 目标 → candidate | solver | mean abs angle error | global p99 | max | mean/final train-loss gap |
| --- | --- | ---: | ---: | ---: | ---: |
| MuonWD → MuonH | BF16-aware, 20 refinements | 1.37464e-7 | 8.49149e-7 | 1.33186e-5 | 0.004311 / 0.004339 |
| MuonH → MuonWD | closed form | 4.54687e-10 | 2.21987e-9 | 8.52064e-9 | 0.002718 / 0.002275 |

对应的真实 validation-loss gap（每 125 steps 评估一次、共 26 个非初始点）均值/
末点分别为 `0.003906/0.004493` 和 `0.002573/0.002423`。MuonWD → MuonH
方向的全局 p99 通过 1e-6 gate，但最大点略高于旧的 1e-5 gate；审计已经证明
这是 BF16 相邻可表示权重之间的离散角度间隙，而不是缺失点或反解发散。

因此可支持的结论是：二者的**角度/射影动力学**可以通过逐层 LR 双向转化，
且 loss 轨迹紧密跟随；不能表述成完整优化器 bitwise 等价，因为径向/范数动力学
仍不同，MuonH 的 BF16 重归一化也会引入不可由标量 LR 消除的离散误差。

## 图 3：Alignment 等价学习率因子

`data/alignment_lr_factor.csv` 把每个 alignment 实际反解出的绝对 per-matrix LR
换算成相对该 candidate 原始调度的等价因子：

`factor(step, matrix) = aligned_applied_lr(step, matrix) / unaligned_candidate_scheduled_lr(step)`。

- MuonH align WD 使用 MuonH 原调度作为分母：初始 LR `0.018`，在 3250 steps
  上从第一步开始线性衰减。
- MuonWD align H 使用 MuonWD 原调度作为分母：初始 LR `0.025`，前 30% 固定，
  后 70% 线性衰减。
- 日志 `step=s` 对应 `scheduler_step=s-1`，CSV 已显式保存两列，避免 off-by-one。

两个方向分别输出为 `alignment_lr_factor_muonh_align_wd` 和
`alignment_lr_factor_muonwd_align_h`。每张图的实线是每步 72 个矩阵的 mean
factor，半透明带为 p10–p90，灰色虚线表示 factor=1。默认使用 25-step centered
mean 并从 step 500 开始显示；CSV 保留全部 1–3250 steps 的未平滑统计。这里的
factor 是为了便于解释而做的**等价分解**；实际训练代码直接求绝对
`applied_lr`，并未先取 base LR 再显式相乘。

## 文件说明

- `RUN_SELECTION.md`：相关实验盘点，以及选用/排除各日志组的原因。
- `data/effective_lr_schedule.csv`：图 1 原始逐 step 数据。
- `data/nominal_effective_lr_identical_schedule.csv`：严格同名义 LR 的 MuonWD/MuonH
  逐 step 数据。
- `data/nominal_effective_lr_identical_provenance.csv`：严格同 LR 两个源 run 的
  world size、事件文件数/字节数与路径。
- `data/nominal_effective_lr_constant_schedule.csv`：最新 constant-LR=0.025
  MuonWD/MuonH 两个 run 的逐 step 数据。
- `data/nominal_effective_lr_constant_provenance.csv`：constant-LR 两个源 run 的
  事件文件数、字节数和路径。
- `data/hyperball_conversion.csv`：图 2 的逐 step、跨 72 矩阵统计及 loss。
- `data/alignment_lr_factor.csv`：图 3 的 base LR、绝对 aligned LR 与等价 factor。
- `data/provenance.csv`：10 个源 run 的步数、world size、事件文件数/字节数与路径。
- `data/export_summary.json`：CSV 行数、大小与 SHA-256。
- `plot_effective_lr_schedule.py`、`plot_hyperball_conversion.py`、
  `plot_alignment_lr_factor.py`、`plot_nominal_effective_lr.py`：只依赖 CSV；
  `plot_nominal_effective_lr.py` 生成严格同 LR 的名义/有效 LR 两图，原三个脚本
  分别生成调度对比、alignment loss 和 alignment factor 图。
- `tools/export_constant_lr.py`：从 constant-LR run52/53 的真实 event 导出 CSV。
- `openai_style.py`：颜色、字体嵌入和 SVG/PDF/PNG 输出。
- `tools/export_from_tensorboard.py`：可选溯源工具；只在原仓库及原始事件存在时使用。
- `tools/derive_alignment_lr_factor.py`：从已导出的绝对 alignment LR 机械生成图 3 CSV。

重新从事件导出（普通本地画图不需要）：

```bash
pip install -r requirements-export.txt
python tools/export_constant_lr.py
python tools/export_identical_lr.py
python tools/export_from_tensorboard.py --section alignment
python tools/derive_alignment_lr_factor.py
```

These commands default to the repository-relative `outputs/effective_lr` and
`outputs/alignment` paths produced by the included launchers. Pass
`--repo-root` only when the event files live under another checkout.

`validation_loss` 的空值是预期行为：它只出现在真实 validation cadence，导出器
没有 forward-fill 或插值。断点续跑的 TensorBoard 文件按时间排序，同一
`(tag, step)` 由较新的事件覆盖，避免重复点进入 CSV。
