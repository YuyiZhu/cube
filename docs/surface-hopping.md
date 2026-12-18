# Surface hopping 与片段输运

Cube 的 FSSH 引擎支持 Tully 1/2/3、多态 LVC、固定正交基的片段中心模型、移动片段轨道的 FOB-SH，以及在每个核步用 CPU PySCF 计算的同自旋 SA-CASSCF 态。研究有机分子间的局域电子态传播，可以先跑下面的三片段算例。除 SA-CASSCF 外，以上模型均支持 [CUDA 批量轨迹](site/surface-cuda.md)。周期体相和 SOC 尚未接入。理论与开源项目比较见 [调研](research/surface-hopping.md)。

## 安装与入口

### FOB-SH 原子级片段轨道动力学

```bash
uv sync --locked --extra dynamics
uv run --no-sync cube examples/surface-hopping/fob-sh.input --check
uv run --no-sync cube examples/surface-hopping/fob-sh.input
```

[乙烯二聚体入口](../examples/surface-hopping/fob-sh.input) 选择 `type = "fob-sh"`。模型读取单帧 XYZ、片段定义、局部轨道方向、系数和中性及带电态力场参数。支持有限簇中的一个空穴或一个额外电子。[FOB-SH 中文教程](site/fob-sh.md) 给出原子编号规则、PySCF 检查点投影、解析梯度与移动基耦合、布居与 MSD 的读法和步长对照。

### 三片段电子态传播

```bash
uv sync --extra dynamics
uv run cube examples/surface-hopping/fragment-sites.input --plan
uv run cube examples/surface-hopping/fragment-sites.input
uv run cube examples/surface-hopping/fragment-sites.input --resume
```

[控制文件](../examples/surface-hopping/fragment-sites.input) 调用 [动力学 TOML](../examples/surface-hopping/fragment-sites.toml)。[模型 JSON](../examples/surface-hopping/fragment-sites.json) 定义三个片段中心、质量、位点能和 A–B、B–C 两对接触。耦合带有相互一致的轨道相位，并随中心距离指数变化。将初始波函数局域在 A 后，程序按它在各绝热面上的投影概率为每条轨迹抽取初始活跃面。16 条轨迹使用相同的初始核坐标和动量，各自传播 200 步。

在 `build/surface-hopping/fragment-sites/` 下先看 `fragment_ensemble.csv`。以示例种子 2026 运行时，第 200 步约为 14.51 fs，A、B、C 的平均布居约为 0.391、0.049、0.560。由此可以看到电子布居已经到达没有直接 A–C 耦合的片段 C。动力学包含相干传播，不能把这三个布居解释为逐跳路径的概率。算例参数为合成数据，真实体系需要用多个构型拟合带符号耦合与位点能的几何依赖，检查核步长、电子子步、轨迹数、簇大小和初始构型采样。

### 从原子几何计算片段净电荷

```bash
uv sync --extra dynamics --extra quantum
uv run cube examples/surface-hopping/ethene-hole.input
```

这个 CPU 算例用 [乙烯二聚体阳离子](../examples/surface-hopping/ethene-hole.json) 和 `hole-fragment = "A"`。通过相邻构型的多电子波函数重叠跟踪态相位，再用包含跃迁密度的 Löwdin 电荷算符计算各片段的净电荷。切换到自己的分子时，先检查自旋、活性空间、片段划分和相邻根的重叠。[片段模型与量化输入细节](site/fragment-hopping.md)

### 散射模型与独立脚本

```bash
uv sync --extra dynamics
uv run cube examples/surface-hopping/input --plan
uv run cube examples/surface-hopping/input
uv run cube examples/surface-hopping/input --resume
```

示例的三个顶层入口位于文件最前，只开启 `$surface-hopping`；下面的模块为：

```text
$surface-hopping-dynamics
do = 1
input = tully1.toml
output = ../../build/surface-hopping/tully1
$end
```

`input` 是 TOML 控制文件，路径相对于当前 section 控制文件；模块 `output` 覆盖 TOML 的输出目录。该子模块 `do=1` 可在所有主模块关闭时独立运行；`do=0` 禁用它；省略 `do` 由主模块自动调度。若仅使用模型，无需添加结构提取段。完整 surface-hopping 主模块缺少或禁用此模块时在 MD/QC 前报错。`--only` 缩小请求，不覆盖显式关闭。若显式加入共享结构提取段，它会按既有规则提取，但模型不会自动使用该结构。

也可直接运行专用脚本：

```bash
uv run cube-surface-hopping examples/surface-hopping/tully1.toml --check
uv run cube-surface-hopping examples/surface-hopping/tully1.toml
uv run cube-surface-hopping examples/surface-hopping/lvc.toml
```

## 单位和初始条件

动力学控制文件默认使用原子单位，坐标为 Bohr，能量为 Hartree，时间为 `hbar/Eh`（约 0.02418884 fs），质量以电子质量为单位，动量使用相应的原子单位。FOB-SH 与 SA-CASSCF 分子输入另有明确约定，XYZ 坐标为 Å，`masses_u` 用原子质量单位，读入后转换。原子笛卡尔 provider 应把每个原子的质量重复到三个坐标，质量加权或正常模坐标则必须提供与之相符的坐标质量。

`initial.active-state` 是从 0 开始、按能量升序排列的绝热态。初始态也可由 `fragment-site` 或量化模型的 `hole-fragment`、`electron-fragment` 指定，它们与 `active-state` 互斥。轨迹共享起始坐标。提供动量时沿用指定值，FOB-SH 也可用 `temperature-k` 独立抽取每条轨迹的初始动量。Python API 可以传入归一化的初始电子振幅。散射验证脚本另行使用匹配量子波包的 Wigner 采样。

TOML 示例包括模型、初始条件、核时间步、电子子步、轨迹数、步数、种子、输出间隔及可选散射边界。`decoherence="none"` 是基础 FSSH；`"edc"` 使用 Granucci–Persico Eq.17，`edc-constant-hartree=0.1`。必须比较两种模型选择及其收敛，不能默认认为打开修正即可得到真实材料结果。

## LVC 与 provider

LVC JSON 格式详见 [示例](../examples/surface-hopping/lvc.json)，其参数全部是**合成测试数据**：

```text
H(q) = H0 + sum_k linear[:,:,k] * q[k] + 0.5 * sum_k harmonic[k] * q[k]^2 * I
```

JSON 的 `schema="cube-lvc-1"`、`units="atomic"`，并包含 `h0[n,n]`、`linear[n,n,dof]`、`harmonic[dof]`。不直接从单帧转移积分拟合导数。一般 provider：

```python
from cube.surface_hopping.engine import FSSH
# provider.evaluate(q) -> H[n,n], dH[n,n,dof], real symmetric in a fixed orthonormal basis
engine = FSSH(provider, coordinate_masses, dt=0.5, electronic_substeps=4)
state = engine.initialize(coordinates, momenta, active=0)
state, event = engine.step(state, rng)
```

每个核时间步的末尾最多发生一次 hop。电子传播先减去各态共有的能量零点，子步结束后恢复相应的整体相位，减少大能量偏移对布居和跳跃概率的影响。增加电子子步可以改善传播和概率流积分。若总跳跃概率超过 $1+10^{-12}$，或出现非有限的振幅或概率流，运行将停止。受挫跳跃保留动量。

先看 `result.json` 的 `minimum_state_gap_hartree`、`minimum_adjacent_state_overlap` 和 `max_probability_sum`。固定基模型比较相邻两步的态重叠，要求每个同序根的绝对重叠至少为 0.5，且在对应的行和列中明确最大。若一步跨过避交叉导致根的对应关系不明确，应减小核步长并复算。真简并处单个绝热本征矢不唯一，不能通过任意分母正则化得到可靠的单面轨迹。固定基与 FOB-SH 默认在能隙不超过 $10^{-10}$ Hartree 时停止，SA-CASSCF 用模型的 `min_gap_hartree`。

做时间步收敛检查时可先折半 `dt-au`，同时将 `max-steps` 和 `output-stride` 翻倍，保持观测的物理时刻一致。再固定核步长，增加 `electronic-substeps`，比较片段均值、标准误、能量漂移和跳跃统计。最后增加轨迹数和独立初态数，避免把单次抽样的一致性误当成物理收敛。

下面是三片段算例的 CPU 实测结果，三组均使用 16 条轨迹、种子 2026 和终点 600 原子时间单位。

| 核步长 | 电子子步 | 最大能量漂移 (Hartree) | C 的末态布居 | 位移二阶矩 ± 标准误 (Bohr²) | 接受跳跃次数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3.0 | 4 | 1.975 × 10⁻¹⁰ | 0.560316 | 103.4504 ± 0.1720 | 3 |
| 1.5 | 4 | 4.937 × 10⁻¹¹ | 0.564527 | 104.3057 ± 0.5433 | 4 |
| 3.0 | 8 | 1.975 × 10⁻¹⁰ | 0.560316 | 103.4504 ± 0.1720 | 3 |

核步长折半后最大能量漂移约为原来的四分之一。改变核步数也会改变抽取随机数的时刻，三四次实际跳跃不足以确认输运统计已经收敛。

## 输出与验证

### 片段随时间变化的系综统计

`fragment-sites`、`fob-sh` 和声明了 `fragments` 的 `pyscf-sa-casscf` 自动输出两张 CSV。它们共享第 0 步、每个 `output-stride` 整数倍和最后一步。量化轨迹单独保存的额外跳跃帧不参与这个公共时间网格，避免跳跃多的轨迹权重偏大。`result.json` 的 `fragment_ensemble` 记录文件名、哈希、片段顺序、采样点数及位移原点。

| 文件与列 | 读法 |
| --- | --- |
| 两表共有 `step,time_au,time_fs,trajectories` | 核步号、原子时间、飞秒、参与该时点统计的轨迹数 |
| `fragment_ensemble.csv` 的 `fragment,population,population_sem` | 每个片段一行。正交片段基上的平均载流子布居及标准误，各片段布居之和应接近 1 |
| 同表的 `net_charge_e,net_charge_sem_e` | SA-CASSCF 的片段净电荷及标准误。净电荷可为负，和应接近分子总电荷 |
| `fragment_diagnostics.csv` 的 `mean_participation_ratio` | 对每条轨迹计算 $1/\sum_i p_i^2$ 后求平均。完全局域时为 1，等分在两个中心时为 2 |
| `mean_squared_displacement_bohr2` | 仅在指定初始 `fragment-site` 时给出。用初始几何计算 $\langle\sum_i p_i(t)\lVert R_i(0)-R_\mathrm{start}(0)\rVert^2\rangle$，保留电子在各中心间的展宽，排除中心本身的机械平移 |
| `active_population_tv` | 同一时刻的活跃面频率与平均绝热电子布居之间的总变差距离 $\tfrac12\sum_a\lvert f_a-\langle\lvert c_a\rvert^2\rangle\rvert$。应结合采样误差、受挫跳跃和步长检查 |
| `max_energy_drift_hartree,max_norm_error` | 该时点跨轨迹最大的绝对能量漂移和电子归一化误差。`result.json` 另有覆盖所有核步的全程最大误差 |
| `max_population_sum_error,max_charge_sum_error_e` | 该时点最大的片段布居或总电荷守恒误差 |
| `accepted_hops,frustrated_hops` | 此时及之前全部轨迹累计的已接受及受挫绝热面跳跃次数，包含采样点之间发生的事件 |

数值列留空表示该量不适用或无法估计。标准误为独立轨迹的样本标准差除以轨迹数的平方根，单轨迹不填标准误。参与数与位移二阶矩的标准误分别在 `mean_participation_ratio_sem`、`mean_squared_displacement_sem_bohr2`。显式提供动量时，随机误差只描述同一组初始核条件下的抽样。FOB-SH 使用 `temperature-k` 时还包含初始动量的抽样。有限簇的位移受几何范围限制，不能用这条曲线直接外推体相迁移率或激子扩散长度。

### 轨迹、复用和回归

`result.json` 包含运行范围、控制与模型哈希、NumPy/RNG 信息、最终活跃态频率及标准误、平均电子占据、hop 计数、能量漂移、归一化误差和逐轨迹终态。`trajectories.jsonl` 记录坐标、动量、时间、活跃态和绝热电子占据。固定基模型另记局域态占据和历史字段 `diabatic_ipr`（保存的是参与数）。SA-CASSCF 另记梯度、导数耦合和量化诊断。活跃态分布与电子振幅占据是不同估计，不能相互替代。`max_steps` 是终止原因，散射未退出的轨迹使结果标为 `partial`（退出码 2）。无散射边界的定长模型运行完成可标为 `completed`，这不代表统计或时间步已收敛。

`--resume` 检查控制、模型、实现文件和依赖版本，核对结果摘要、轨迹及两张适用的片段表。旧版本缺少这些校验信息时，请选新输出目录重新运行。失败或部分结果不拼接，现有输出保留。

```bash
uv run python -m unittest discover -s tests -p test_surface_hopping.py -v
uv run python -m unittest discover -s tests -p test_surface_ensemble.py -v
uv run python scripts/validate_surface_hopping.py --trajectories 128
```

第二条命令包含恒定耦合二聚体的解析对照。给定相同位点能和实耦合 $J$，从 A 局域态出发应得到 $p_B(t)=\sin^2(Jt)$，其中 $J$ 和 $t$ 均用原子单位。最后一条命令用独立 FFT split-operator 解 Tully 1 量子散射，并比较具有同一 Wigner 初始分布的 FSSH 轨迹。单个高动量工况的吻合不能证明所有 Tully 模型和凝聚相输运都准确。
