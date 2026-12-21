# 控制文件与 MD 流程

`cube input` 解读 `$section ... $end` 控制文件。所有相对路径以控制文件所在目录为基准。
`--plan` 只检查配置、显示任务选择，不读取轨迹、执行 SCF 或探测 GPU。
`--check` 还会校验工作流依赖与已给定的 KMC 参数网络。选定的量化任务必须覆盖下游要计算的载流子通道。已有网络的检查需要 `transport` 依赖。

仓库根目录的 `input` 以 GROMACS 为 MD 输入。以下是其中的提取段，所有距离单位为 Å。

```text
$get_dimers_monomers_fragments
do = 1
tpr = ../anneal_a.tpr
gro = ../anneal_a_fix.gro
xtc = ../anneal_a.xtc
fragment-file = ../core.txt
frame = 0
frame_step = 20
dimers_cutoff = 5
fragments_cutoff = 6
monomers-qmmm-cutoff = 5
dimers-qmmm-cutoff = 6
format = hdf5
output = ./mol/step20/geometry.h5
$end
```

TPR 提供拓扑和分子类型，GRO 核对原子顺序，XTC 提供选中帧的坐标、晶胞与时间。`frame=0` 从首帧开始每 20 帧提取一次，`frame=-1` 只取末帧。`core.txt` 用分子内从 1 开始的编号定义片段。dimer 按两个分子各自片段并集的最短原子距离筛选，MM 环境按完整分子的最短原子距离筛选。

运行 `cube input --plan` 核对路径和任务，`cube input` 执行提取。对本例的输出，可用 `cube-xyz frame0.mol1 --root ./mol/step20/geometry.h5 -o mol1.xyz` 取出首帧的 1 号分子。位点、分子对、片段与 MM 镜像的存储方式见[提取模块手册](get-dimers-monomers.md)。

## 模块独立与主流程

主模块 `$charge-carrier`、`$exciton`、`$surface-hopping`、`$density-of-states` 组织各自子模块。
子模块 `do=1` 独立请求运行，`do=0` 禁用，省略时由主流程组织。多个请求只运行一次。
筛选后只加载选中任务所需的路径，仍检查所有段的语法和开关。`--only two-mol` 运行 DIPRO 时可沿用单体量化设置，但从对应 dimer 数据集读取单体。
主模块显式要求某子模块、而子模块显式关闭时会在科学计算前报冲突。

要只运行[激子传输](exciton.md)，可用 `cube examples/exciton/input`。要跟踪[片段布居](fragment-hopping.md)，可用 `cube examples/surface-hopping/fragment-sites.input`。两个例子均可加 `--check`，同次运行请分别指定输出目录。`--only` 选择主入口时，独立请求的子模块仍保留。若要严格限定子模块，可指定 `--only exciton-transport` 或 `--only surface-hopping-dynamics`。

```text
$density-of-states
do = 1
$end
$dos
mode = monomer-orbitals
input = mol/geometry.cube.h5
qc-engine = pyscf
method = b3lyp
basis-set = 6-31G(d,p)
sigma = 0.05
output = results/dos
$end
```

DOS 当前要求先存在提取清单，可独立调用；不隐式替换已有材料的量化设置。
`--resume` 对已结束的材料 KMC 复用校验一致的结果，包括 `partial`。要继续增加采样请换新目录。具体状态及诊断见[载流子指南](carrier-guide.md)。

读取有 `content_sha256` 的 HDF5 数据时会核验内容。量化与 KMC 要自动衔接时，请让两者使用同一个几何归档和相同帧号，省略 `$kmc` 对应的外部参数路径。如果显式引用外部参数文件，量化结果请写到不同目录，避免覆盖正在读取的数据。

## 显式冻结簇输入

重组能模块可分别引用带区域、冻结标记和稳定原子编号的 Extended XYZ，含类型和电荷的拓扑 JSON，以及可选的 LJ 力场 JSON。目录示例和计算入口见[重组能](reorganization.md)。GDMA 多极环境仍待接入。

(device-source)=
## 用 `$device_source` 分配单节点资源

下例演示在已经申请的资源内划分单体和二聚体任务。把两段中的归档路径替换成实际文件即可独立运行。

```ini
$device_source
total_cpu = 64
total_gpu = 8
total_mem = 256GB
$end

$one-mol
do = 1
input = ./mol/step20/geometry.h5
qc-engine = gpu-pyscf
gpu-count = 4
threads = 4
max-memory-mb = 12000
$end

$two-mol
do = 1
input = ./mol/step20/geometry.h5
qc-engine = gpu-pyscf
gpu-count = 8
threads = 4
max-memory-mb = 16000
transfer-integrals-method = DIPRO
$end
```

| 阶段 | 并发任务上限 | 逻辑 CPU 需求 | PySCF 主机内存预算合计 |
|---|---:|---:|---:|
| 单体 | 4 个单体 | 16 | 48 GB |
| 二聚体 | 8 个分子对 | 32 | 128 GB |

`$one-mol` 和 `$two-mol` 各自接受 `use-qmmm = true`。单体从 HDF5 的 `neighbors/monomer` 取得此分子的环境，分子对从 `neighbors/dimer` 取得这一对的环境。Cube 按帧读取邻居、原子电荷和周期镜像，对 QM 与 MM 坐标作相同平移，然后在这个冻结点电荷场中计算单点。打开单体开关需要带电荷及邻居索引的 HDF5。中性单体的一次 SCF 给出中性态的能量和轨道，要构造充电能还需要相应带电态的能量。气相 DOS 检查点池会区分嵌入态与真空态。

每次运行只选择一种方法，例如 `transfer-integrals-method = ET-FMO`。逐对 JSON、CSV 和 KMC 使用同一种方法。参见[转移积分的计算与方法选择](transfer-methods.md)，其中还包括多电子态、半经验和重叠模型的独立数据入口。

DIPRO 使用同一个分子对外场中的 A、B、AB 三个单点。选择 `transfer-integrals-method = POD2` 时，只计算完整 AB 的一个单点，计算中的原子分块取自 HDF5 里的两个完整分子。在原始 AO 基组中，对每个片段分别解 $F_{AA} C_A=S_{AA} C_A\varepsilon_A$ 和 B 的对应方程。每一对所选轨道的交叠为 $s=c_A^\mathsf T S_{AB}c_B$，裸矩阵元为 $h=c_A^\mathsf T F_{AB}c_B$。Cube 按下式给出有效耦合

$$
J=\frac{h-s(\varepsilon_A+\varepsilon_B)/2}{1-s^2}.
$$

空穴和电子分别选片段块的占据、未占据前沿轨道。近简并轨道按已有的前沿轨道容差一起保留，结果 JSON 给出逐轨道对的耦合矩阵，单态 KMC 的 CSV 要求该通道有唯一标量。对共价片段，片段占据数使用 VOTCA 的中性参考规则（核电荷和除以二再四舍五入），需要结合轨道空间分布确认其物理含义。使用单独的 `cube-transfer` 时，可只给 `[input].dimer` 检查点并用 `[fragments].a_atoms`、`b_atoms` 显式指定原子（从 1 起算），其余桥联原子保留在 AB 的 SCF 中。单对总耗时记录在 `workflow.json`，多卡并行针对不同分子对。[VOTCA 的 POD2 实现](https://www.votca.org/xtp/transport_theory.html#pod2) · [Ghan 等，JCTC 2020](https://doi.org/10.1021/acs.jctc.0c00887)

零场材料 KMC 用 $\Delta G_{ij}=G_j-G_i$ 分别计算正反向 Marcus 速率。`site-energy-model = four-point-adiabatic` 使用单体绝热充电能。选择 `dos` 并指定 `site-energies = site-energies.csv` 时，Cube 按帧、时间和分子编号匹配固态位点能，电子取 $G_i=-\mathrm{EA}_i$，空穴取 $G_i=+\mathrm{IE}_i$。这些模型近似指定温度下的位点自由能。耦合计算中片段块的轨道能用于求 $J$，不直接充当热力学位点能。显式 `uniform` 供等能基准使用。逐方向的 `delta_g_ev` 和速率写入 `electron_rates.json` 或 `hole_rates.json`。

收敛 SCF 的最后一次对角化与最终密度重建的 Fock 算符可能有微小差异。嵌入工作流在原始 AO 残差超过 10⁻⁶ Hartree 时检查占据–虚轨道块（最大元素 ≤ 10⁻⁶ Hartree），再对最终 Fock 对角化。要求各本征值变化 ≤ 10⁻⁵ Hartree、占据空间旋入原虚空间的 Frobenius 范数 ≤ 10⁻⁴，最后复核 AO 残差 ≤ 10⁻⁶ Hartree。超限会报错，实测残差记录在转移积分结果中，原始轨道保存在检查点中。

同一帧各独立任务按输入顺序轮流分给工作进程。每个 GPU 进程绑定一张可见卡和 `threads` 个逻辑 CPU，单次 SCF 在一个进程内完成。有多少独立任务就最多启动多少进程。缺少的片段检查点先按唯一单体生成，dimer 完成后按原顺序输出 CSV。`workflow.json` 中每个已分发的任务记录 CPU 编号，GPU 任务另记录 CUDA 可见设备与 PCI 地址。两阶段依次执行，8 张卡可以重复使用。

采用 CPU PySCF 时可设 `qc-engine=pyscf`、`gpu-count=0`、`cpu-cores=32`、`threads=4`，每帧可并行 8 个独立分子或分子对。省略 `cpu-cores` 时 CPU 模式每次运行一个任务，GPU 模式按卡数为每个任务预留线程。`$dos` 的 `gdma-thole` 模式沿用 `gpu-count` 和 `cpu-cores`，按位点分卡。重组能、KMC、表面跳跃等也处在整个工作流的资源范围内，`$one-mol`、`$two-mol`、`$two-fragment` 按分子或片段对并行，GPU 四点法按单体并行。

`total_mem` 是主机内存，1 GB = 1000 MB，1 GiB = 2³⁰ 字节。启动前检查同时活跃的量化任务的 `max-memory-mb` 之和；运行中每秒采样工作进程组的比例驻留内存（PSS），超额终止并报错。Python、CUDA 主机侧和 I/O 也需要内存，设置时宜在 SCF 预算之上留出空间。Slurm 的 `--mem` 提供作业级内存分配和集群配置的硬限制。CUDA 显存在每张卡上独立管理。

在 `gpu-sui` 上从 `~/codex` 下的计算目录提交。双卡测试在 sbatch 脚本中使用 `--nodes=1`、`--ntasks=1`、`--cpus-per-task=4`、`--gres=gpu:5090:2` 和 `--mem=16G`，相应模块设 `gpu-count=2`、`threads=2`。在作业内执行 `srun cube input`，Cube 沿用调度器分配的设备。先用 `cube input --plan` 查看各阶段的 `resource_requests`，该命令可在无 GPU 的主机上执行。实际运行还会检查 Slurm 配额和 Linux 可用 CPU。

## 单节点同时运行单体、二聚体和重组能

在 `$device_source` 加入 `parallel_quantum = 1`。按原有开关选中至少两个分子量化模块时，Cube 会同时运行选中的 `$one-mol`、`$two-mol`、`$reorganization-energy`。省略或设为 0 时按顺序执行。只支持单节点 `executor = local`，可用 Slurm 申请该节点的资源。外部能量分析、片段对、DOS、KMC 等沿用顺序调度。

每个并发模块使用独立的 CPU 和 GPU，采用互不重叠的输出目录。资源上限必须覆盖各模块需求之和，超限在启动前报错。例如三个模块各用一张卡、两个线程和 4000 MB 主机内存，合计至少 3 张卡、6 个逻辑 CPU 和 12000 MB 主机内存，另为库与工作区留余量。用 `cube input --plan` 查看 `parallel_group.total`，运行报告中的 `resources.parallel_group.assignments` 记录各进程的分配及时段。

真空 DIPRO 在同一帧内同时计算单体与二聚体 SCF，投影前等待该帧单体检查点，按几何和计算设置匹配后复用。重组能优化独立进行。POD2 不需要单体轨道。提取完成后才启动并发组，汇总完成后才启动后续输运。可参考源码的 `examples/yy/parallel.input` 和 `examples/yy/parallel.sbatch`，几何文件来自 `examples/quantum/methods/manifest.json`。

## 二聚体和重组能动态共享 GPU

在同一台机器上同时运行 `$two-mol` 和 `$reorganization-energy` 时，可以让先空闲的 GPU 领取另一模块尚未开始的任务。两张卡的例子如下。

```text
$device_source
executor = local
parallel_quantum = dynamic
total_cpu = 8
total_gpu = 2
total_mem = 64GB
$end
```

两个量化段都设置 `qc-engine = gpu-pyscf`、`gpu-count = 2`、`threads = 2` 和 `max-memory-mb = 20000`。模块的 `gpu-count` 限制该模块同时占用的卡数，`total_gpu` 限制共享池的总卡数。请给两个模块设置独立输出目录。如果还选了 `$one-mol`，会先完成单体阶段。仅选一个模块时按该模块的常规路径执行。

1. 第一张卡处理一个二聚体，第二张卡处理一个单体的完整四点法。每张卡完成当前任务后，优先领取自己模块的下一项。
2. 如果一边的待领取任务耗尽，空闲卡立即从另一边领取任务，已开始的计算保持在原卡。只剩一个正在优化的单体时，另一张卡会空闲。
3. 各模块按输入顺序汇总 CSV。KMC 等待两个模块返回结果。计算报错后停止派发新任务。用 `--resume` 可复用已完成且通过校验的结果。

至少需要两张卡。两个模块的卡数上限之和应大于共享卡数，推荐各自设为 `total_gpu`。省略 `total_gpu` 时，池大小取两个上限的较大值。每张卡按两模块和必要的单体计算中最大的线程数和主机内存需求预留资源，同时满足各模块的 `cpu-cores` 预算。上述例子若 `two-mol` 指定 `cpu-cores = 8`，合计预算为 8 个逻辑 CPU、2 张卡、40000 MB 主机内存。每个量化进程使用 2 个 CPU 线程。

Slurm 下用一个作业步在单节点启动一次 Cube。不要设置 `executor = slurm`。参见 `examples/yy/dynamic.input` 和 `examples/yy/dynamic.sbatch`。日志中的 `cube: GPU … -> …` 表示模块分配或切换。完成后检查 `workflow.json` 的 `resources.parallel_group.workers`，其中 `switches` 记录每次分配及首项编号，`counts` 包含续算时复用的任务。

## 用 Slurm 将同一份 input 分到多个节点

在共享文件系统上放置 Cube、Python 环境、输入和输出。每个节点须能用同一个绝对路径读取这些文件。仓库的 `examples/slurm/` 提供 4 个不同键长的 H₂、完整控制文件和两节点四卡的提交脚本。提交前把脚本中的分区名改为集群实际名称，并在登录节点激活所有计算节点均可使用的 GPU4PySCF 环境。

```bash
cd examples/slurm
export PYTHONPATH="$(cd ../../src && pwd)"
export CUBE_PYTHON="$(command -v python)"
"$CUBE_PYTHON" -m cube.workflow input --plan
sbatch run.sbatch
```

在 `rocky-chem` 上，从登录节点运行 `bash run-alloc.sh`。该脚本用 `salloc` 申请同样的两节点四卡，由登录节点分发轻量控制消息；分子量化在 Slurm 分配的计算节点运行。脚本回显本次结果目录。普通批处理集群可用上面的 `sbatch` 入口。批处理脚本会建立 `run-作业号` 保存本次输入和结果。在自己的 sbatch 脚本中直接运行一次 `cube input`，Cube 会在分子任务开始时创建 `srun` 作业步。使用同规格节点申请，例如每节点两卡、每卡一个任务，并为每个任务预留 `threads` 个 CPU。更长的实际计算需要相应调整 `--time`、`--mem` 和 CPU 配额。

| input 设置 | 两节点示例 |
|---|---|
| `$device_source executor = slurm` | 使用当前 Slurm 作业分配的节点 |
| `total_gpu = 4` | 全作业同时最多用 4 张 GPU |
| 模块内 `gpu-count = 4` | 最多运行 4 个 GPU 工作进程，每个进程绑定 1 张 GPU |
| 模块内 `threads = 1` | 每个工作进程申请 1 个 CPU |
| `total_mem = 8GB` | Cube 校验并行工作进程的内存预算之和。Cube 同时按实际进程数和 threads 将预算换算成 Slurm 作业步的每 CPU 内存上限，向下取整至 MiB；内核强制执行取决于集群 cgroup 配置。 |

`$one-mol` 按单体、`$two-mol` 按二聚体、`$two-fragment` 按片段对、GPU `$reorganization-energy` 按分子分发。一个分子的四点法在一个进程内执行，复用其优化与检查点。用于单体和分子对的 CPU PySCF 作业也能按 `cpu-cores / threads` 分发。DOS、KMC 和其余阶段使用主节点上的已分配资源，安排混合工作流时要为主节点留够 CPU、GPU 和内存。

每批按实际任务数启用进程，循环分配输入条目。主进程按输入顺序汇总，检查每个进程的结果数以及 GPU 的节点名和 PCI 总线地址。可在 `cube-results/workflow.json` 的 `resources.slurm` 查看作业号，在各分子的 `worker_node`、`worker_cpus` 和 `worker_gpu` 核对实际位置。一个进程失败会使该阶段失败；在原结果目录使用 `cube input --resume` 可复用校验通过的检查点。跨节点实现见 `src/cube/workflow/slurm.py`，GPU 与分子计算见 `src/cube/workflow/molecular_jobs.py`。

## 附录：已有 LAMMPS 输入参考

```text
$get_dimers_monomers
do = 1
lammps-data = hf.data
lammps-dump = hf.dump
lammps-units = real
element-map = elements.txt
fragment-file = core.txt
frame = 0
frame_step = 1
dimers_cutoff = 2
monomers-qmmm-cutoff = 2
format = hdf5
output = ../../build/lammps/mol
$end
```

`lammps-data` 提供 `atom_style full` 的 Atoms（atom-ID、molecule-ID、type、q、x、y、z）、Masses 与 Bonds。每个分子需要一个正的 molecule-ID，多原子分子需连成一个共价片段。使用固定拓扑及固定电荷。每行元素映射给出数字类型和化学元素，例如 `1 H`、`2 F`。同一元素可有多个力场类型。分子内以 atom-ID 递增排序，`core.txt` 写这个顺序下从 1 开始的局部序号。HDF5 的 `topology/molecule_id` 和 `atom_id` 保留原始编号，`global_atom_index` 是将全体系按 atom-ID 排序后的索引。[LAMMPS data 格式](https://docs.lammps.org/read_data.html)

输入轨迹为单个未压缩原生文本 `dump custom`，每帧含全体系的 `id type`，以及 `x y z`、`xs ys zs`、`xu yu zu` 或 `xsu ysu zsu` 中的一组坐标。如提供多组，按上列顺序取第一组。帧内原子行可乱序。支持三个方向均为周期的正交盒与 restricted triclinic 斜盒。解析器从斜盒的 bounding bounds 和 xy/xz/yz 还原晶格，按键连接恢复跨边界分子。每个分子以最小 atom-ID 的原子定位在参考晶胞，镜像平移沿该帧的晶格矢量。要求每条键在最短周期镜像上可唯一确定。`frames/origin` 保存盒原点，单体中心相对于该原点。[LAMMPS dump 坐标](https://docs.lammps.org/dump.html) · [三斜盒约定](https://docs.lammps.org/Howto_triclinic.html)

`lammps-units` 显式指定 `real` 或 `metal`。两者距离均为 Å，时间分别为 fs、ps。使用可变时间步时，可用以下 LAMMPS 命令保存实际经过时间。

```text
dump traj all custom 200 hf.dump id mol type xs ys zs
dump_modify traj time yes units yes
```

已有轨迹省略 `ITEM: TIME` 时须在控制文件提供 `lammps-timestep = 0.5` 等实际固定步长。此时采用“步号 × 步长”，适用于同一时间原点与恒定步长。输出分别保存零起始帧索引 `frame`、原始步号 `lammps_timestep` 和 `time_ps`。[时间和单位字段](https://docs.lammps.org/dump_modify.html) · [LAMMPS 单位](https://docs.lammps.org/units.html)

在仓库根目录执行以下命令即可从随附的小盒得到两帧提取文件和真空单体轨道 DOS。

```bash
uv run --locked --extra workflow cube examples/lammps/input
uv run --locked --extra workflow cube-dos examples/lammps/dos.toml
```

首帧的 dimer `7_19_img_0_-1_0` 由分子 7 和沿 −b 平移的分子 19 组成，两个 core 原子的距离为 1.382932 Å。两帧的物理时间为 0 和 0.1 ps。该示例的 HF/STO-3G 轨道 DOS 积分为每个 HF 分子 12 个自旋态。对首帧的独立 GROMACS TPR/GRO/XTC 输入，测试逐项比较了镜像、二聚体几何和冻结邻居电荷位置，坐标容差为 0.00002 Å。单体邻居编号和镜像写在 HDF5 的 `neighbors/monomer` 表，原子电荷来自原始拓扑。QM/MM 的 `mm-source=manifest, mm-vdw=none` 可按同一原始文件哈希恢复 LAMMPS 静电环境。LAMMPS pair style、混合规则和 Pair/PairIJ Coeffs 目前没有转换，`mm-vdw=tpr` 需要真实 GROMACS TPR。带色散排斥的 LAMMPS 模型可用显式分离的坐标、拓扑和完整 LJ 参数输入。[冻结 QM/MM 输入](reorganization.md)
