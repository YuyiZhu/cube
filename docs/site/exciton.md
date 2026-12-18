# 激子传输与衰变

给定局域激发所在的分子，Cube 可以计算它在衰变前传播了多远、存活了多久，以及最终通过哪条通道消失。`$exciton` 调度 `$exciton-transport`，也可以单独启用后者。每条 CPU 轨迹只跟踪一个中性激发，使用静态网络和连续时间 KMC。

| 你手上已有的数据 | 从哪里开始 |
|---|---|
| 各分子的衰变率、有效 Förster 半径和相对位置 | 周期链 `chain.toml` |
| 已有各方向的能量转移率，包括外部计算的短程转移率 | 猝灭算例 `quenching.toml` |
| Cube 的 MD 几何归档和一组均匀的光物理参数 | 下文的单帧转换命令 |
| 需要相干振幅、核反馈和非绝热跃迁 | [片段表面跳跃](fragment-hopping.md) |

## 跑通两个算例

从仓库根目录运行。KMC 只用 Python 标准库。装上 `dynamics` 可用 NumPy 核对小网络的解析值。如果已有包含 NumPy 的 Cube 环境，可跳过第一行。

```bash
uv sync --locked --extra dynamics
uv run --no-sync cube examples/exciton/input --check
uv run --no-sync cube examples/exciton/input
uv run --no-sync cube examples/exciton/input-quenching
uv run --no-sync cube examples/exciton/input --resume
```

```{literalinclude} ../../examples/exciton/input
:language: text
:caption: 主入口 examples/exciton/input
```

```{literalinclude} ../../examples/exciton/chain.toml
:language: toml
:caption: 周期链 examples/exciton/chain.toml
```

`input` 和 `output` 均相对于外层控制文件。外层未写 `output` 时，使用 TOML 中相对于它自身的 `output`，默认 `exciton-results`。`--check` 应看到 1 个位点、2 条有向边。只有一个位点也能扩散，因为两条边各通往 A 的一个周期镜像。

### 从速率读出物理模型

在位点 $i$，辐射、内禀非辐射、额外猝灭和全部转移事件竞争。总速率为
$a_i=k_{\mathrm r,i}+k_{\mathrm{nr},i}+k_{\mathrm q,i}+\sum_j k_{ij}$。
等待时间服从速率为 $a_i$ 的指数分布。选中前三类中的任意一类就终止轨迹。转移事件只改变位点与累计位移。

每条边写一种速率来源。给定 `rate_s_1` 就直接使用。给定 `forster_radius_angstrom` 时采用 [IUPAC 的 Förster 速率关系](https://goldbook.iupac.org/terms/view/FT07381)，并约定供体的参考寿命不含额外猝灭。

$$
k_{ij}=(k_{\mathrm r,i}+k_{\mathrm{nr},i})
\left(\frac{R_{0,ij}}{|\Delta \mathbf r_{ij}|}\right)^6 .
$$

$R_0$ 是对应供受体、光谱重叠、取向和介质下的有效半径。供体参考寿命要与推导 $R_0$ 时一致。若已经把某猝灭机制算入内禀寿命，请勿再加一次。短距离的点偶极近似需另做检验。载流子轨道转移积分、S₀/S₁ 四点重组能都不能独自确定上述激发能转移率。

| TOML 字段 | 约定 |
|---|---|
| `schema`、`initial_site`、`duration_s` | 版本固定为 `"cube-exciton-1"`。起始 ID 为字符串，观测时限为正数，单位 s。 |
| `trajectories`、`samples` | 默认为 1000 条独立轨迹和 51 个等间隔时刻，包含 0 和时限。 |
| `seed`、`max_events` | 默认 42 和每条轨迹 1000000 次事件。不同轨迹各自取随机流。 |
| `[[sites]]` | `id` 唯一，可用英文字母、数字、下划线和短横线。`radiative_s_1` 与 `nonradiative_s_1` 必填，`quenching_s_1` 默认 0。全部为非负速率，单位 s⁻¹。 |
| `[[hops]]` | `source` 到 `target` 是一个方向。`displacement_angstrom` 是含镜像平移的非零笛卡尔位移，单位 Å。反向需单列。相同端点和位移只能写一次，多机制可先合并速率。 |

### 验算周期链

本例 $a=20$ Å，$R_0=30$ Å，内禀寿命 $\tau=1$ ns。每个方向的速率 $k=1.1390625\times10^{10}$ s⁻¹。衰变与位置无关，所以

$$
S(t)=e^{-t/\tau},\qquad
\mathrm{MSD}_{\mathrm{alive}}(t)=2ka^2t,\qquad
L_{\mathrm{rms}}=\sqrt{\langle |\Delta\mathbf r(T)|^2\rangle}
=\sqrt{2ka^2\tau}=95.46\ \text{Å}.
$$

$T$ 是每条轨迹的衰变时间。`decay_rms_angstrom` 采用起点到终点的均方根距离。有些文献用平均距离或 $\sqrt{D\tau}$，比较前须统一维度和定义。可参照 [Yang 等关于有机半导体扩散长度的比较](https://advanced.onlinelibrary.wiley.com/doi/10.1002/aenm.202405322)。在本例中 $D=ka^2$，没有额外乘三维因子。

![周期链生存概率及存活激发的均方位移，比较抽样与解析值](_static/exciton-chain.png)

图中圆点来自 `observations.csv` 的前 4 ns。实线是周期链的解析解。起点的 8192 条轨迹到 1 ns 只剩 2959 条，到 4 ns 只剩 155 条。右图末端的均方位移明显偏高，应增加样本、检查不同随机种子，避免仅拟合曲线末端。右图将 Å² 除以 100 换算到 nm²。可用 {download}`绘图脚本 <../../examples/plot_dynamics.py>` 复现。

把 `chain.toml` 的 `trajectories` 改为 65536，保留种子 42，并在外层控制文件中选择新输出目录。此时前 8192 条轨迹保持不变，4 ns 仍存活 1227 条。条件 MSD 从 482.55 nm² 降至 379.42 nm²，解析值 364.50 nm²。全体轨迹各自衰变时的 RMS 从 97.23 Å 变为 95.68 Å，接近 95.46 Å 的理论值。这是一次增加样本量的检查，不能代替不同种子的独立重复。

```bash
uv run --no-sync --with matplotlib python examples/plot_dynamics.py chain build/exciton/chain build/exciton-chain.png
```

### 验算单向猝灭

```{literalinclude} ../../examples/exciton/input-quenching
:language: text
:caption: 独立子模块 examples/exciton/input-quenching
```

```{literalinclude} ../../examples/exciton/quenching.toml
:language: toml
:caption: 有向网络 examples/exciton/quenching.toml
```

A 有一半概率在本地衰变，另一半转移到 25 Å 外的 B。到达 B 后，四分之三的激发通过猝灭通道消失，所以总猝灭产额是 $0.5\times0.75=37.5\%$。A 的平均停留时间为 0.5 ns，B 只有半数轨迹访问，平均总寿命为 $0.5+0.5\times0.5=0.75$ ns。

## 从输出判断结果是否完整

```python
import json
from pathlib import Path

for case in ("chain", "quenching"):
    path = Path("build/exciton") / case / "result.json"
    result = json.loads(path.read_text())
    summary = result["summary"]
    print(case, result["status"], summary["counts"])
    if not summary["censored"]:
        print("lifetime (ns)", summary["mean_lifetime_s"] * 1e9)
        print("RMS (Å)", summary["decay_rms_angstrom"], summary["yields"])
    else:
        print("bounds", summary["yield_bounds"])
    print("eventual decay", result["reference"])
```

- `result.json` 中的 `settings.hops` 可核查每条边实际使用的速率。`summary.yields` 是各终止通道占全部初始激发的比例。`mean_lifetime_sem_s` 和 `decay_msd_sem_angstrom2` 是寿命和位移平方的样本均值标准误。后者的单位是 Å²。仅一条轨迹无法估计标准误。
- `trajectories.csv` 每行记录一条轨迹的终止原因、最终位点、时间、事件和跳跃次数以及无包裹位移。`observations.csv` 给出生存曲线和**仍存活的激发**的条件 MSD。如果不同位点的衰变率不同，这条曲线会受幸存者选择影响。
- `time_limit` 表示到达时限后仍存活。此时可用 `yields_by_deadline` 和限制平均寿命 `restricted_mean_lifetime_s`。`observed_decay_rms_angstrom` 只统计已衰变的子集。
- `event_cap` 表示遇到步数上限后结局未知。请检查 `unknown`、`survival_min` 和 `survival_max`。`yield_bounds` 是可能范围，不能当作统计置信区间。若时限或步数造成删失，完整寿命、产额和均方根距离留空，任务返回 `partial`。
- `--resume` 核验输入、实现和已写文件的内容后复用整次运行。延长时限或增加轨迹数要选新目录。`completed` 只说明本批轨迹都有终点，仍需检查统计误差。

### 独立解析对照

`reference` 解的是**无限时域的最终衰变**。从初始位点可达的集合中取暂态生成矩阵的负值 $M$，对角元是总衰变率加所有通向不同位点的跳跃率，非对角元为对应负跳跃率。等价自镜像抵消在矩阵中的贡献，但仍贡献位移。平均寿命、衰变通道 $c$ 的产额和平均终点位移分别满足

$$
M\tau=\mathbf{1},\qquad M p_c=k_c,\qquad
(M\mathbf m)_i=\sum_j k_{ij}\Delta\mathbf r_{ij}.
$$

按首次事件分解，终点位移方差的迹 $v_i$ 满足
$(Mv)_i=\sum_c k_{c,i}|\mathbf m_i|^2+\sum_j k_{ij}|\Delta\mathbf r_{ij}+\mathbf m_j-\mathbf m_i|^2$。
初始位点的均方根距离为 $\sqrt{v_i+|\mathbf m_i|^2}$。可达位点超过 128 个、缺少 NumPy、存在永不衰变的可达闭类或求解不可靠时跳过并记录原因。不要把有限时刻的产额和最终产额直接比较。

## 从自己的 MD 帧开始

先用[提取模块](get-dimers-monomers.md)得到 Cube HDF5 归档。以下用仓库中的第 2000 帧做示范。参数仅供程序验证，`--radius 10` 是有效半径，单位 Å，几何接触范围由原始归档决定。请给转换命令指定尚不存在的输出目录。

```bash
uv sync --locked --extra workflow
uv run --no-sync python -m cube.exciton.from_frame \
  runs/e006_9-32_0_transport/data/geometry.h5 build/exciton/frame2000 \
  --frame 2000 --initial-site 1 --radius 10 --radiative 7.5e8 \
  --nonradiative 2.5e8 --duration 2e-8 --trajectories 2048
uv run --no-sync cube build/exciton/frame2000/input --check
uv run --no-sync cube build/exciton/frame2000/input
```

1. 转换器读出完整分子的几何中心和原归档的分子对，按 $\Delta\mathbf r_{ij}=\mathbf r_j-\mathbf r_i+\mathbf n H$ 展开指定镜像。这里 $H$ 的行是晶胞向量。core 原子最短距离只决定是否收录该对。转换器对均匀材料的每个接触显式写出两个方向。 单分子小晶胞也会按同一 core 阈值检查自身非零镜像，`self_image_hops` 单列这类有向边数。
2. 若归档中有多种分子类型，请用 `--molecule-type` 选择一种。选中后检查生成摘要的 `isolated_sites` 和 `initial_neighbors`。本例得到 100 个位点和 826 条有向边，1 号分子有 9 条出边。
3. 打开新目录中的 `network.toml` 复核初态、位移、方向、光物理参数和来源摘要。处理异质材料时可以直接建立上述 TOML，逐位点和逐方向指定不同参数。模型受归档的几何阈值限制，计算长程能量转移前应增大提取范围并检验收敛。
4. 输出在 `build/exciton/frame2000/results/`。切换到真实材料前还需验证局域态、光谱、取向、起始激发分布和结构采样。该模块暂不处理多激子湮灭、相干传播、在线量化或 GPU 轨迹。
