# Cube：分子材料的电子结构与动力学

Cube 旨在从**分子动力学（MD）模拟结果或晶体结构**出发，利用 GPU 加速量子化学计算和输运模拟，计算有机材料的**载流子与激子输运性质**。晶体结构提供有序分子堆积的参考，MD 轨迹则可用于分析热涨落和构象变化对输运的影响。

- **载流子输运**结合位点能、分子间转移积分和重组能计算跃迁速率，再用动力学蒙特卡洛（KMC）模拟电子或空穴的运动，得到[扩散系数和迁移率](carrier-guide.md)。
- **激子输运**结合分子间激发能转移速率、衰变率和猝灭率，计算[激子的存活时间、传播距离和各衰变通道的产额](exciton.md)。

在量子化学计算中，Cube 使用 [GPU4PySCF](installation.md) 加速分子和周期体系的电子结构计算，并已用 [NVIDIA cuEST](surface-cuda.md) 在乙烯二聚体上试算高斯基组积分。动力学计算中，[单载流子 KMC](gpu-kmc.md) 支持在 GPU 上并行推进多条独立轨迹，单激子 KMC 当前在 CPU 上运行。

## 快速开始

原 Wren 用户可直接使用旧控制文件和几何归档。CMake 统筹多语言编译、测试和安装，Python 包由 uv 构建。主命令为 `cube`。

第一次用 Cube 可以从以下六个 CPU 算例入手。验证页给出各方法的样本规模、误差与材料适用范围。

1. [把自己的事件交给 KMC](kmc-core.md) · 用两态模型检查等待时间和四种语言的输出。
2. [从输入到迁移率](carrier-guide.md) · 在周期链上计算迁移率，学习如何替换自己的数据和排查不收敛。
3. [电子会在多长时间内进入陷阱](first-capture.md) · 用合成网络比较稳态占据与首次俘获概率，拖动图中的时限观察变化。
4. [激子传输与衰变](exciton.md) · 从周期链和猝灭位点计算寿命与传播距离，再从 MD 归档生成自己的网络。
5. [片段表面跳跃](fragment-hopping.md) · 从局域态出发，看布居如何随时间改变，核对能量和归一化误差。
6. [FOB-SH 片段轨道表面跳跃](fob-sh.md) · 从单体检查点投影 π 轨道，在原子级二聚体上跟踪空穴传播。

```{toctree}
:maxdepth: 2
:caption: 使用手册

installation
kmc-core
carrier-guide
first-capture
exciton
workflow
implementation
get-dimers-monomers
two-fragment
transfer-methods
gpu-kmc
dos-guide
site-energy-dos
reorganization
fragment-hopping
fob-sh
surface-cuda
modules
validation
```

```{toctree}
:maxdepth: 2
:caption: 理论与引用

charge-carrier-xtp
field-and-electrolyte
dos-theory
references
```

## 按问题选择路线

| 目的 | 起点 | 结果与边界 |
|---|---|---|
| MD 的分子轨道变化与构象无序 | 提取 manifest 或 XYZ | PySCF 单体轨道 DOS，含时间/空间能级描述，不含分子间混合 |
| 有序晶体或无序超胞的电子谱 | 带晶格及原位置的完整帧 | 周期 PySCF/GPU4PySCF 的 KS/HF 谱、逐帧能量对齐和分块误差 |
| 研究分子间耦合如何改变 DOS | 明确定义的有符号有效 Hamiltonian | Bloch 求和与对角化；必须收敛 k 网格/超胞 |
| 零场或均匀电场下的独立载流子输运 | 位点能、耦合、重组能、周期网络 | Marcus KMC、扩散和迁移率张量、陷阱驻留与首次俘获 |
| 分子两态的形变能或重组自由能 | XYZ、已有四点能量、梯度/振动模或两态能隙轨迹 | 按态和方法输出弛豫或系综估计 |
| 中性激发能传多远 | 位点寿命、猝灭率、有向转移率或有效 Förster 半径 | 单激子 KMC、生存曲线、分支产额、衰变位移与解析对照 |
| 非绝热跃迁 | Tully、LVC、片段模型或 PySCF SA-CASSCF 分子态 | 表面跳跃、态追踪、动量调整与轨迹诊断 |

## 可复现实例

```bash
uv sync --locked --extra dos --extra dynamics --extra transport
uv run --no-sync cube examples/dos/input
uv run --no-sync cube examples/charge-carrier/input
uv run --no-sync cube examples/exciton/input
uv run --no-sync cube examples/surface-hopping/fragment-sites.input
```

理论内容从通用 DOS 定义扩展至有序/无序有机半导体与 MD 采样，具体实现范围以
[DOS 使用说明](dos-guide.md)与[验收记录](validation.md)为准。
