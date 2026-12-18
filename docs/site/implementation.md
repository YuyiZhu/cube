# 按控制段查找理论和源码

路径相对于 Cube 仓库根目录。主入口负责选择计算，子模块执行数值工作。在独立控制文件中写子模块并设 `do = 1` 即可运行；在主入口中设相应子模块为 1 可让它参与工作流。`cube input --plan` 输出任务、归属和跳过原因。`src/cube/workflow/calculations.py` 的注册表与 `route_sections` 决定归属，`workflow/control.py` 解析输入并检查必需项，`workflow/runner.py::run_workflow` 写出各任务状态。这里的目录简写 `workflow/`、`quantum/`、`transport/`、`exciton/`、`dos/` 与 `surface_hopping/` 均位于 `src/cube/`。

## 四个主入口

| 控制段 | 输入、调度与输出 | 查源码和验证 |
|---|---|---|
| `$charge-carrier` | 从选中的结构、单体、二聚体、重组能步骤准备网络；选择 KMC 后得到独立单载流子的扩散、零场或有限场迁移率。只做参数时报告标为 prepared。 | `workflow/calculations.py::_charge_result`、`transport/assembly.py::assemble`；`tests/test_charge_transport.py` |
| `$density-of-states` | 调用 `$dos`。输入数据和能量定义由该段的 mode 决定，主入口返回同一份谱结果。 | `workflow/calculations.py::_dos_result`、`dos/runner.py::run`；`tests/test_dos_workflow.py` |
| `$surface-hopping` | 调度结构准备和 `$surface-hopping-dynamics`；模型/初态/步长取自后者指定的文件，输出轨迹统计。 | `workflow/calculations.py::_surface_result`、`surface_hopping/runner.py::run_control`；`tests/test_surface_hopping.py` |
| `$exciton` | 调用 `$exciton-transport` 读取中性激发有向网络，输出寿命、生存曲线、衰变分支和位移。可同时请求几何提取。 | `exciton/runner.py::run_control`、`tests/test_exciton_workflow.py` · [模型与输入](exciton.md) |

## 作业资源 · `$device_source`

`workflow/resources.py` 根据启用的模块和 `--only` 选项计算各阶段的 CPU、GPU 和主机内存预算。顺序阶段分别校验。运行进程继承 Slurm 的可见 GPU 并限制 Linux CPU 亲和性。启用 `total_mem` 时按进程组采样主机内存。各模块的预算和本次绑定的资源写入 `workflow.json`。单体和二聚体的任务分配、单体检查点复用、汇总顺序由 `workflow/molecular_jobs.py` 实现。控制示例与内存语义见[工作流与资源分配](workflow.md#device-source)。跨节点模式由 `workflow/slurm.py` 在当前 Slurm 分配中启动进程，`workflow/reorganization_task.py` 按分子合并四点法结果。验证见 `tests/test_device_source.py` 和 `tests/test_slurm.py`。

## 结构提取与片段

`$get_dimers_monomers_fragments` 读取 GROMACS 或 LAMMPS 拓扑和选中帧，为每个分子绑定拓扑类型及片段内从 1 开始的原子号。`$get_dimers_monomers` 为分子级入口；`$get_dimer` 是历史别名。若晶胞矩阵以行存储，镜像 $n$ 中的原子坐标为 $r_j+nH$。对候选镜像分别求原子对的最短距离并以严格小于 cutoff 入选。dimer 的原子集合是每个分子所有已定义 core 片段的并集；单体及 dimer 的 MM 壳使用完整分子原子。片段对独立筛选并保留同分子标志。所选阈值是用户几何定义。[GROMACS 周期边界与镜像](https://manual.gromacs.org/current/reference-manual/algorithms/periodic-boundary-conditions.html) · [MDAnalysis](https://doi.org/10.1002/jcc.21787)

从 `workflow/neighbors.py::contact_images`、`dimer_shell` 到 `workflow/fragments.py::bind_types` 和 `workflow/hdf_archive.py` 可追踪从几何筛选到 HDF5 索引的过程。跨边界二聚体的身份含分子号和镜像，读取时只平移指定的伙伴。验证用 `tests/test_typed_fragments.py`、`tests/test_hdf_archive.py`。帧选择、文件树和 Python API 见[完整提取手册](get-dimers-monomers.md)。

## 单体电子结构 · `$one-mol`

从选定帧读取单体及分子号，以 Å 构建 PySCF 分子。HF 或 Kohn–Sham 自洽场求广义本征问题 $FC=SC\\varepsilon$；密度拟合用辅助基展开双电子积分。电荷与自旋确定电子数和受限/非受限处理。SCF 总能量为 Hartree。单体轨道用于后续片段投影，后续电离能需按对应电荷态总能量之差计算。[PySCF 实现论文](https://doi.org/10.1063/5.0006074) · [GPU4PySCF](https://doi.org/10.1021/acs.jpca.4c05876)

`workflow/runner.py` 按帧和分子建立目录；`workflow/scf.py::make_mean_field` 设置基组、泛函、格点、CPU/GPU 和可选嵌入；`run_single_point` 保存日志、检查点与状态。收敛标志和检查点指纹用于复用。`quantum/checkpoints.py::save_transfer_checkpoint` 写入下游投影所需数据。`tests/test_embedded_transfer.py` 验证带环境的片段处理。

## 二聚体转移积分 · `$two-mol`

先将伙伴分子移入指定周期镜像，再将 A、B 的片段前沿轨道放进二聚体 AO 基。设选出的轨道组成 $C$，有 $H=C^T F_{AB}C$、$S'=C^T S_{AB}C$。DIPRO 取对称正交化矩阵 $S'^{-1/2}HS'^{-1/2}$ 的非对角元。空穴和电子分别使用相应占据与未占据轨道。绝对值进入 Marcus 速率；有符号有效哈密顿量还要求一致的轨道相位约定。[Baumeier、Kirkpatrick 与 Andrienko](https://doi.org/10.1039/C002337J) · [Löwdin 正交化](https://doi.org/10.1063/1.1747632)

`workflow/molecular_jobs.py` 调度片段 A、B 的单点，并为每对计算 AB 及转移积分，`quantum/checkpoints.py::calculate_from_checkpoints` 校验原子和 AO 对应，`quantum/transfer.py::_evaluate_transfer` 选择载流子与轨道，`quantum/coupling.py::lowdin` 执行正交化。程序还提供能级劈裂和 GMH 等具有各自适用条件的分析；位点不等价时直接将劈裂除以二会混入位点能差。逐对 JSON 和汇总表供检查或组装网络。`tests/test_quantum_coupling.py` 覆盖二态模型。[GMH](https://doi.org/10.1063/1.474023) · [位点能差与耦合](https://doi.org/10.1021/ja061827h)

## 链内和链间片段对 · `$two-fragment`

`workflow/fragment_pairs.py` 按 v2 归档的原子和键重建 A、B，保留 A–B 共价键并为外部断键封氢。`workflow/molecular_jobs.py` 调度每对的一次 SCF，`quantum/pod2.py` 从收敛的 Fock 和重叠矩阵提取轨道耦合。几何、端基归属和周期镜像均可从结果追溯。[片段定义、实例与输出](two-fragment.md)

## 两态重组能 · `$reorganization-energy`

对两个电子态 A、B 分别优化几何 $R_A,R_B$。四点计算得到 $E_A(R_A),E_B(R_A),E_B(R_B),E_A(R_B)$，带电态的弛豫为 $E_B(R_A)-E_B(R_B)$，中性态反向形变为 $E_A(R_B)-E_A(R_A)$。在冻结 MM 的嵌入计算中四点使用同一环境；点电荷进入 QM 哈密顿量，启用 TPR 的 LJ 项时，QM 原子还承受相应的 QM–MM 力。只有 QM 几何参与优化。[Marcus 理论](https://doi.org/10.1063/1.1742723) · [PySCF 静电嵌入](https://pyscf.org/user/qmmm.html)

`workflow/reorganization_task.py` 按方法、态对和环境分派。`workflow/embedding.py`、`lj.py` 构建冻结环境，`excited_reorganization.py` 处理激发态，`reorganization_csv.py` 分别写出 hole/electron 表。能量单位须按字段读取。外部四点能、垂直梯度和双系综能隙各有不同输入和估计量，见[重组能专章](reorganization.md)。验证包括 `tests/test_frozen_mm.py`、`test_reorganization_csv.py` 和 `test_excited_reorganization.py`。

## 跃迁网络与时间传播 · `$kmc`

输入位点坐标、能量、带镜像的边、转移积分和重组能。默认四点模型由 `transport/network.py::prepare_rates` 按方向生成 Marcus 速率，零场正向取 $\Delta G_{ij}=G_j-G_i$，反向取相反数，各自使用对应的内重组能。从当前位点离开的总率为 $a_0=\sum_j k_{ij}$。用两个独立均匀随机数抽取等待时间 $-\ln u/a_0$ 和目标位点。中心化位移协方差的长时斜率给出 $2D$，`transport/response.py::stationary_response` 求稳态概率及漂移对外场的导数，输出弱场迁移率。显式对称模型可用平衡 Einstein 换算。[Marcus](https://doi.org/10.1063/1.1742723) · [Gillespie 直接法](https://doi.org/10.1021/j100540a008)

`transport/simulation.py::simulate` 和 `analyze` 推进与拟合轨迹；`transport/gpu.py` 调用 `walk.cu` 并行独立轨迹。网络维数、稳态分布、轨迹数、拟合窗口会影响统计解释。通用事件内核另在 `src/cube/core.py`、`cpp/`、`rust/`、`fortran/`，可处理用户自定义事件。解析网络和跨语言测试见 `tests/test_charge_transport.py`、`tests/test_conformance.py`。[GPU KMC 输入与结果](gpu-kmc.md)

`transport/passage.py` 另起一批注入轨迹，到第一次进入指定陷阱组时停止。`transport/passage_reference.py` 以吸收边界的主方程计算首次俘获概率和限制均值。[首次俘获算例](first-capture.md)

## 激发能转移 · `$exciton-transport`

`exciton/from_frame.py` 将已提取的单帧与给定的均匀光物理参数写成 TOML。`exciton/control.py` 校验网络及显式跃迁率或计算 Förster 速率。`exciton/engine.py` 通过通用 `Engine` 处理有向转移和三个终止通道。`exciton/reference.py` 计算最终衰变的后向方程解。单向、往返、自镜像和无衰变闭类见 `tests/test_exciton_reference.py`。

## 非绝热轨迹 · `$surface-hopping-dynamics`

Tully FSSH 沿一个活性绝热面推进经典核，同时传播所有电子振幅。非绝热耦合和核速度决定态间概率流；抽中跳跃时在耦合方向重标动量以守恒能量，动能不足则记录受挫跳跃。相邻步的轨道相位和态序需要跟踪，才能解释态占据与跳跃统计。[Tully 原文](https://doi.org/10.1063/1.459170) · [Granucci–Persico 退相干修正](https://doi.org/10.1063/1.2715585)

`surface_hopping/engine.py` 的 `adiabatic_frame`、`electronic_step`、`rescale_momentum` 分别负责绝热基、振幅与动量。原子级 [FOB-SH](fob-sh.md) 的输入、移动轨道和检查点投影分别见 `fob_input.py`、`fob.py` 和 `fob_projection.py`。[CUDA 轨迹](surface-cuda.md) 的批量传播由 `batch.py` 实现，哈密顿矩阵、导数和基组随核运动的变化由 `batch_models.py` 计算。其余模型来自 `models.py`、`fragment_sites.py` 或 `pyscf_casscf.py`；`runner.py` 组织轨迹和输出。对照轨迹应同时看活性态比例、振幅布居、能量漂移和受挫跳跃数。[片段模型与 SA-CASSCF 输入、适用范围和实例](fragment-hopping.md)

`surface_hopping/ensemble.py` 在所有轨迹共有的采样步更新片段统计，按每条轨迹的参与数和位移平方计算均值及标准误。与单条轨迹输出的对照见 `tests/test_surface_ensemble.py`。

## 态密度 · `$dos`

`dos/control.py` 区分数据源和能量定义，`dos/runner.py` 分派各路线。单体轨道谱累计快照本征值；垂直 ΔSCF 在相同核坐标求三态总能量；周期模式从各 k 点及权重构建谱；紧束缚模式使用给定带符号的位点哈密顿量，支持对角化和 KPM。对应实现依次在 `runner.py`、`charging.py`、`periodic.py`、`core.py` 与 `kpm.py`。投影、归一化和 k 网格/分块收敛见[DOS 理论](dos-theory.md)和[用法](dos-guide.md)。

`gdma-thole` 输出独立的固态 EA 与 IE 位点能分布，以每个位点的静电和诱导修正连接气相三态总能量与凝聚相形貌。输入、符号、CPU/GPU 限制、验证阈值和源码分工见[极化环境位点 DOS](site-energy-dos.md)。[Mondal 等的 Fig. 4](https://doi.org/10.1063/5.0049513)

有限场、混合体系活性位点和电化学电容的实现及验证见[外场与电解质](field-and-electrolyte.md)。
