# cube 与 input 控制文件

可直接复制的逐项中文模板位于仓库根目录。本文补充各模块的用法和运行示例。[完整 input 模板](../input)

通用态对、S₀/S₁、外部四点能量、振动模和两系综输入见[Cube 重组能手册](site/reorganization.md)。下文的载流子字段描述 `carriers` 简写。


`cube` 是统一调度入口，默认读取当前目录的 `input`。仓库根目录同时提供可执行文件 `cube` 和填写了本次实际数据路径的 `input`；安装后也提供同名命令。用户数据在仓库上一级，示例路径为 `../anneal_a.tpr` 等。其他机器上按实际路径修改，不要求重命名数据。

```bash
uv sync --locked --extra workflow
uv run --no-sync cube input --plan
uv run --no-sync cube input --check
uv run --no-sync cube input --only get_dimers_monomers_fragments
# 如果主入口已启用并配好量化环境，可选择需要的子模块
uv run --no-sync cube input --only one-mol --only two-mol --only reorganization-energy --resume
```

GPU 量化再安装可选 GPU 环境，原有 CUDA 13 验证条件继续适用：

```bash
uv sync --locked --extra workflow --extra quantum-cuda13
uv run --locked --extra workflow --extra quantum-cuda13 cube input --resume
```

源码脚本 `./cube` 使用当前 `PATH` 中的 Python。`uv run --no-sync cube` 使用已经同步好的项目环境。`--plan` 显示路由，`--check` 核对执行依赖及已有的参数网络。两者均不执行量化或动力学轨迹。

全局资源段与各模块分卡示例见[控制文件与资源分配](site/workflow.md#device-source)。

## 控制语法

段落以 `$名字` 开始，以 `$end` 结束；字段为 `key = value`。支持 `#` 行尾注释；路径包含 `#` 时用引号。路径以 **input 所在目录**为基准。重复段落、重复字段、未知字段、缺失 `$end` 或不支持的计算引擎会报错。

```text
$charge-carrier
do = 1
$end

$exciton
do = 0
$end

$surface-hopping
do = 0
$end

$get_dimers_monomers
tpr = ../anneal_a.tpr
gro = ../anneal_a_fix.gro
xtc = ../anneal_a.xtc
frame = -1
frame_step = 20
dimers_cutoff = 6  # 单位 Å
fragment-file = ../core.txt
monomers-qmmm-cutoff =  # 空值默认 12 Å
output = mol
format = hdf5
$end

$two-mol
method = b3lyp
basis-set = 6-31G(d,p)
transfer-integrals-method = DIPRO
$end

$one-mol
qc-engine = gpu-pyscf
method = b3lyp
basis-set = 6-31G(d,p)
$end

$reorganization-energy
method = b3lyp
basis-set = 6-31G(d,p)
re-method = 4-points
environment = vacuum
$end


```

公共模块的执行顺序由依赖决定：提取→单体→dimer/转移积分→重组能；不会因为 `$two-mol` 写在 `$one-mol` 前面就先启动 dimer。只写所需段落即可。`--only` 可重复，依赖的提取/单体单点仍会执行；已有提取需要加 `--resume`。

## 顶层计算入口与模块路由

主入口 `$charge-carrier`、`$exciton`、`$surface-hopping` 和 `$density-of-states` 负责组织计算流程。结构提取、单体、二聚体、重组能等子模块也可以独立执行。

| 所在层 | `do=1` | `do=0` | 省略 `do` |
|---|---|---|---|
| 主模块 | 请求完整计算流程 | 不运行该主模块 | 关闭 |
| 子模块 | 独立请求执行，无需主模块开启 | 禁用该子模块，主流程也不隐式启用 | 自动调度，兼容已有控制文件 |

所有 `do` 严格接受 `0/1`。普通运行的任务是主流程需求与独立子模块请求的并集，同一子模块只执行一次。所有主模块关闭时，子模块 `do=1` 仍有效；只有主模块全关且没有独立子模块请求时才不启动任务。关闭模块的数据路径和物理设置不验证，但未知字段、重复字段、错误 `do` 等语法问题仍报告。

| 主模块 | 当前自动组织的子模块 | 完整求解状态 |
|---|---|---|
| `$charge-carrier` | 提取、单体、分子或片段对、重组能、kmc | 零场和有限场单载流子、迁移率、陷阱与首次俘获 |
| `$exciton` | 提取、`exciton-transport` | 有向单激子 KMC、衰变和猝灭、寿命、位移与小网络对照 |
| `$surface-hopping` | 提取、`surface-hopping-dynamics` | Tully、LVC、固定基片段及 FOB-SH 支持 CPU/CUDA，PySCF SA-CASSCF 仅支持 CPU |
| `$density-of-states` | `dos` | [态密度、投影与电容](site/dos-guide.md) |

主模块内部可按模块名写 0/1 选择，例如 charge-carrier 内 `one-mol=0`、`kmc=1`。子模块 do=1 是另外的独立请求，不被主模块内的 0 取消。

这张表描述主模块当前自动调用的功能，不限制子模块独立执行。激子/表面跳跃不会把载流子基态参数自动当成激发态参数。独立子模块使用与主流程相同的实现、参数检查、结果格式和续算机制。

例如所有主模块关闭时，仍可只运行单体量化：

```text
$charge-carrier
do = 0
$end
$exciton
do = 0
$end
$surface-hopping
do = 0
$end
$one-mol
do = 1
xyz = h2.xyz
method = hf
basis-set = sto-3g
$end
```

执行 `cube input` 即可，不需要额外的独立运行参数。完整可运行例子见 `examples/modules/input`。独立提取、two-mol 和重组能采用同一方式，在相应段设置 `do=1`。

独立量化优先使用自己的 `input`/`xyz`。没有现成数据时可添加未禁用的提取模块作为依赖；提取 `do=0` 时会要求开启提取或提供已有数据，在计算前报错。two-mol 内部仍按需计算 dimer 所需的单体片段，这不同于运行整个 one-mol 批处理；不因 one-mol 批处理关闭就使用无效的转移积分。

`--only charge-carrier` 筛选主流程，独立子模块请求仍保留；`--only one-mol --only two-mol` 将任务缩小到所选子模块及必要依赖，不请求完整主模块求解。两类筛选混用时，主模块名称筛选自动调用方，模块名称筛选任务；独立请求不受调用方归属限制。`--only` 不会覆盖任何显式 `do=0`。旧 `$get_dimer` 别名继续支持。完全没有主模块段的旧文件仍按模块直接执行，显式禁用同样生效。

`--plan` 仅解析和路由：`requested_modules` 记录独立请求，`module_switches` 记录 0/1/null（自动），`module_owners` 记录调用来源（主模块名称或 `standalone`，旧直接模式为 `legacy`），`skipped_modules` 说明跳过原因。多个来源共用一个模块任务。`inactive_sections` 保留不活动模块配置。

- 独立子模块成功时正常结束，退出码为 0；不会执行未请求的迁移率、激子或 surface-hopping 求解器。
- 载流子只准备参数时为 `prepared` / `kmc_not_requested`；请求 KMC 后按统计诊断报告 completed 或 partial，详见 [载流子流程](charge-carrier.md)。
- 主模块的必需依赖被禁用且没有已有数据时，应补充输入或开启依赖；不静默跳过后宣称完整求解成功。
- `--only` 选定的模块才需要有效的数据路径。显式请求独立执行的子模块仍遵循上述选择规则，所有段都要满足语法约束。

`$exciton-transport` 的 `input` 指向激子网络 TOML。`output` 覆盖 TOML 中的目录。只运行子模块可以参考 [单向猝灭控制文件](../examples/exciton/input-quenching)，从主入口运行用 [周期链控制文件](../examples/exciton/input)。计算步骤、参数表、MD 转换和完整性检查见[激子传输](site/exciton.md)。

同样，`$surface-hopping-dynamics` 的 `input` 指向动力学 TOML，`output` 指定输出目录。选择任一动力学主入口时，若缺少或禁用该入口必需的动力学子模块，程序会在运行前报错。参见[片段模型与量化驱动的表面跳跃](site/fragment-hopping.md)。

新增主模块在 `workflow/calculations.py` 注册自动组织的模块和 solver；基础子模块仍可被任何主模块复用或单独执行。分支与接口说明见 [开发说明](development-branches.md)。

## 提取定义和输出格式

- `frame` 从 **0** 开始；空值或 `-1` 只提取最后一帧，此时 `frame_step` 不参与选帧。非负 `frame` 是起始帧，从此帧按 `frame_step`（正整数，默认 1）提取至轨迹末尾。例如 46 帧轨迹中，`frame = 0`、`frame_step = 20` 提取 0、20、40，不额外补第 45 帧。GRO 用于核对 TPR 的原子/残基顺序，实际坐标来自各自的 XTC 帧。
- `core.txt` 是以空白或逗号分隔的**分子局部、从 1 开始**的原子编号，支持 `#` 注释。当前一个 core 文件对应一致的分子类型/局部原子顺序。
- `dimers_cutoff` 单位为 **Å**，判据与提供的参考脚本一致：两组所选 core 原子的最短距离 **严格小于 dimers_cutoff**。这不是无限平面间距或质心距离；清单还记录所选 core 的质量中心距离。
- 用 TPR 键拓扑还原完整分子，以整体分子晶胞平移搜索接触，包括跨周期边界接触和多个有效镜像；支持非退化三斜盒。只枚举不同分子 ID 的组合，不包含同一分子的自镜像。
- 输出完整分子及侧链，不把 core 选择当成截断 QM 区域。当前要求电中性分子，量化任务采用闭壳层中性参考。
- 默认 `format = hdf5`。设置 `output = mol` 时生成 `mol/geometry.cube.h5`。单帧与多帧使用同一结构，每帧均保存单体、dimer 和两类 MM 环境。量化子模块可直接使用 `input = mol/geometry.cube.h5`。详见 [HDF5 数据集及索引示例](hdf5-geometry.md)。

### 兼容输出和 XYZ 导出

- 显式设置 `format = xyz` 将每个完整单体存为一个独立压缩的 XYZ 条目。坐标为该帧解开分子内周期边界后的原位坐标，单位为 Å，保留原子顺序和浮点往返精度。同一帧的所有单体共用一个标准 ZIP/DEFLATE 文件。

```text
mol/frame2000/
  monomers.zip     # frame2000.mol1.xyz、frame2000.mol2.xyz、…
  dimers.csv       # dimer_qm,dimer_mm
  clusters.csv     # cluster_qm,cluster_mm
  manifest.json    # 晶格、镜像、拓扑索引、core 距离和校验和
```

`clusters.csv` 每个单体一行，第二列是与完整中央分子的最短原子距离严格小于 `monomers-qmmm-cutoff` 的完整分子镜像。示例显式取 6 Å，省略或留空时沿用 12 Å。`dimers.csv` 每个满足 core 判据的分子对镜像一行，第一列形如 `1-8`。第二列取分别靠近两个 QM 分子的 MM 环境的并集。两个 QM 镜像从集合中移除。同一分子在不同镜像位置可多次出现，无 MM 邻居时第二列为空。

CSV 均只写数字编号，以连字符分隔。去掉表头后，第 n 行对应清单 `monomers` 或 `dimers` 的第 n 项。对单体，QM 位于原位；对 dimer，第一个 QM 位于原位，第二个按 `image` 平移。`cluster.mm_image_offsets`（单体）和 `mm_image_offsets`（dimer）给出 MM 列中需要平移的项，键是**从 0 开始的位置**，省略项取 `[0,0,0]`。镜像坐标等于归档 XYZ 坐标加 `[a,b,c] @ lattice_angstrom`。即使编号重复，此规则也能区分每一个镜像。

```bash
uv run --locked cube-xyz frame2000.mol8 --root mol -o mol8.xyz
uv run --locked xyz2gjf mol8.xyz mol8.gjf --method B3LYP --basis '6-31G(d,p)'
# 也可从索引直接生成 GJF
python scripts/xyz2gjf.py frame2000.mol8 mol8.gjf --root mol
```

`cube-xyz` 直接定位归档成员，省略 `-o` 时输出到标准输出。`xyz2gjf` 生成全 QM 单点输入，默认电荷 0、多重度 1，可用 `--charge`、`--multiplicity` 指定；冻结 MM 点电荷及力场仍由 QM/MM 工作流构建。

在兼容模式下选择多帧时，各帧目录并列，例如 `mol/frame0000/`、`mol/frame0020/`，顶层另写 `mol/frames.json` 帧清单（包含各帧清单 SHA256）。后续单体、dimer 和重组能阶段遍历所有选定帧，结果默认留在各自帧目录；显式 `output = results/one` 等输出则自动再加 `frame0000/` 等子目录，避免跨帧覆盖。独立运行量化也可用 `input = mol/frames.json`，或指定某帧的 `manifest.json` 只运行该帧。只选择一帧仍直接使用该帧的 `manifest.json`。

旧 `$get_dimer`、提取字段 `cutoff` 及 `--only get_dimer` 仍作为语法别名接受，报告统一使用新名称；同一字段同时写新旧名称会报重复。新增簇文件和帧指纹后，旧版输出不能直接当成新版提取成功结果续算；保留旧数据，选择新输出目录重新提取。新版 `--resume` 校验单体压缩包和两张 CSV 的 SHA256。已有旧格式清单仍可直接作为下游计算输入。

这份实际数据含 100 个 86 原子分子；最后一帧编号 2000，时间 20000 ps，6 Å 判据得到 550 个 dimer。与参考 `extract_dimers.py` 的分子对、镜像、距离逐项一致。完整原始轨迹不加入 Git。

## 单体与 dimer 量化

`qc-engine = pyscf` 使用 CPU；`gpu-pyscf` 使用 GPU4PySCF。`two-mol` 和重组能默认继承 `one-mol` 的引擎，也可各自明确设置；没有 one-mol 时默认 CPU。GPU 请求不静默回退 CPU。

`method` 为 RKS 泛函，或 `hf`；默认 `b3lyp`。`basis-set` 默认 `6-31G(d,p)`。可选公共字段：`auxbasis`（默认 def2-universal-jkfit，采用密度拟合）、`threads`（4）、`grid-level`（3）、`conv-tol`（1e-10）、`max-cycle`（100）、`max-memory-mb`（4000）、`output`。DIPRO 需要单体/dimer 的方法、基组、辅助基、网格、收敛阈值一致。

同一个真空单体只算一次。量化时从归档坐标还原并居中，pair 的两个片段与 dimer 在共同坐标框架内；对单体 checkpoint 只允许经逐原子检查的**整体平移**，保留 MO/Fock 并记录源 SHA256，不能通过该功能旋转、优化或改变单体内部构型。嵌入 Hamiltonian 不在这项平移复用的范围。

默认 `transfer-integrals-method = DIPRO`，每次只写一个方法名，例如 `ET-FMO`。ESD（ESID）须明确 `assume-equivalent = true` 并通过适用性检查。`carriers = hole,electron` 选择载流子。逐对 `transfer.json` 保留所选方法的结果。汇总 `qc/two-mol/transfer_integrals.csv` 的 VH/VL 取同一方法的值，单位 meV。多轨道矩阵不会压成标量，CSV 对应列留空。`method-data-dir` 启用外部矩阵、局域态或 AOM 输入。参见[方法表和算例](site/transfer-methods.md)。

大体系可在 one-mol/重组能中用 `molecules = 1,2`，two-mol 中用 `dimers = 1_8_img_0_-1_0` 选择任务；未给选择时计算全部。各段还可用 `input = path/to/manifest.json` 读取此前提取，单体与重组能也可用 `xyz = A.xyz,B.xyz` 独立运行。数据源可独立于本次提取。

输出保存 `.chk`、`.log`、`.status.json`。SCF/优化失败会写失败状态，不把旧 checkpoint 当成成功。`--resume` 核对任务几何/设置/版本及成功输出哈希，优化 trace 或 checkpoint 改变时拒绝复用。更改任务物理设置应选择新的输出位置。

## FOB-SH 单载流子动力学

`$surface-hopping-dynamics` 的 `input` 可指向 [fob-sh.toml](../examples/surface-hopping/fob-sh.toml)。选择 `[model]` 下的 `type = "fob-sh"` 后，输入一帧全原子 XYZ 和片段轨道、力场参数。在仓库根目录运行 `uv run --no-sync cube examples/surface-hopping/fob-sh.input`。详见 [FOB-SH 教程](site/fob-sh.md)。

在 `$surface-hopping-dynamics` 里指定 `backend = cuda` 即可切换到 GPU。默认使用一张卡，每卡最多同时推进 32 条轨迹。用 `gpu-count` 和 `batch-size` 覆盖这两个值。总轨迹数在 TOML 的 `[dynamics]` 中设置。参见 [GPU 示例与实测](site/surface-cuda.md)。

## Vacuum 四点法

`environment = vacuum` 使用孤立分子四点法，不含 QM/MM、溶剂或外球重组能。中性单重态优化得到 R0；阳离子（hole，q=+1）或阴离子（electron，q=−1）双重态优化得到 Rq。四点均使用相同泛函/基组和规定的电荷/自旋：

```text
lambda = [Eq(R0) - Eq(Rq)] + [E0(Rq) - E0(R0)]
```

MD 瞬时坐标只作为优化起点。geomeTRIC 在 CPU 控制优化；GPU 模式的每步能量/梯度来自 GPU4PySCF，并明确传回优化器。默认 `opt-maxsteps = 100`；SCF 或优化不收敛时不报告成功的重组能。保存优化 XYZ、逐步坐标/梯度、四个 Hartree 能量、两项松弛能及 eV 总和，另记录开壳层自旋平方。负松弛项超出 1e-5 eV 容差时拒绝给出成功结果，不取绝对值掩盖问题。未执行频率分析来证明所得驻点一定是全局极小值。

## 目标几何优化器

省略 `optimizer` 或写 `optimizer = tric` 时，Cube 继续使用 geomeTRIC 的 TRIC 坐标和 BFGS 更新。对于真空或冻结 MM 的基态四点法，可以在 `$reorganization-energy` 中开启 GEDIIS。载流子和显式指定的两个 SCF 态均支持，TDA 态和外部能量分析不支持。下列设置将历史混合与 xTB 预优化结合使用。

```text
optimizer = tric-gediis
gediis-history = 6
preopt-method = gfn2-xtb
preopt-hessian = true
preopt-reproject = true
```

`gediis-history` 仅在选择 `tric-gediis` 时可用，默认 6，范围为 2 至 8。也可以单独开启 GEDIIS，省略所有 `preopt-*` 参数，此时 geomeTRIC 生成初始 Hessian。比较两种优化器时应保持预优化参数不变，将对照组改为 `optimizer = tric` 并删除 `gediis-history`。两组使用独立的输出目录。切换优化器或改变历史长度后，原有目标优化结果不能跨配置续算。

### 每一步如何选择

Cube 在目标精修阶段将最近接受的构型表示为相对当前点的 [TRIC 内坐标](https://doi.org/10.1063/1.4952956) 位移，处理二面角在 ±π 处的跨界。按 [Li 和 Frisch 的 GEDIIS 方法](https://doi.org/10.1021/ct050275a)构造能量插值。令 `qᵢ` 为位移，`gᵢ` 为同一坐标系下的能量梯度，`Eᵢ` 为目标方法总能量。冻结 MM 时，能量和梯度包括指定的环境贡献。

```text
Bᵢⱼ = (qᵢ − qⱼ) · (gᵢ − gⱼ)
minimize  cᵀE − ½ cᵀBc      Σ cᵢ = 1,  cᵢ ≥ 0
Δq = Σ cᵢ qᵢ − H⁻¹ Σ cᵢ gᵢ
```

Cube 枚举小规模单纯形的各个面求解系数，并用当前 BFGS 矩阵解线性方程。候选步必须沿当前梯度下降，二次模型预测的能量降幅至少达到原步的一半，且反变换后的笛卡尔步长不超出信赖半径。无有效混合、曲率非正或检查失败时采用原步。选择阶段只在 CPU 上做矩阵和坐标运算，选定后才计算该步的目标能量与梯度。[geomeTRIC](https://geometric.readthedocs.io/en/latest/how-it-works.html) 负责接受或拒绝步长、更新 Hessian 和判断收敛。被拒绝的步仍耗费一次能量和梯度计算。

每个电荷态、每次虚频修复都从空历史开始，拒步或重建坐标系后清空历史。预优化算法和四点单点能计算均保持原样。xTB 的近似 Hessian 仅用于每个态的首次精修。

### 判断是否节省时间

查看每个态的 `*.optimization.json` 文件。字段 `optimization.evaluations` 给出目标梯度调用次数，`optimization.gediis` 汇总提议、接受的混合步和拒步。对应的 `*.gediis.json` 逐步给出历史权重、步长、采用的方法、回退原因及接受状态。权重按时间从旧到新排列。首次求值发生在第一个提议步之前。

对于同时计算空穴和电子的载流子任务，用 `reorganization.json` 的 `elapsed_seconds` 比较三态优化与 7 个单点的总时间。还应核对两种载流子的重组能、终态梯度和在相同 MM 参考系下的 QM 构型，留意 `conformer_review`。混合步数多不保证总时间更短。

## GFN2-xTB 预优化

需要减少大基组几何优化的梯度计算次数时，在已有的 `$reorganization-energy` 段中加入以下参数。根目录 [input](../input) 已启用这条路径。旧输入省略 `preopt-method` 时直接用目标方法优化。

```text
preopt-method = gfn2-xtb
preopt-hessian = true
preopt-maxsteps = 100
preopt-accuracy = 0.001
preopt-max-cycle = 300
preopt-threads = 4
```

| 参数 | 默认值 | 作用 |
|---|---|---|
| `preopt-method` | `off` | `gfn2-xtb` 开启半经验预优化。关闭时同时注释其余 `preopt-*` 项。 |
| `preopt-hessian` | `true` | 用预优化构型和 geomeTRIC 迭代得到的近似笛卡尔 Hessian 初始化目标优化器。`false` 只传构型。 |
| `preopt-reproject` | `false` | 需要 `preopt-hessian = true`。若直接转换到内坐标产生过小或负的特征值，尝试用两种方法在同一构型的梯度重新转换。 |
| `preopt-maxsteps` | 100 | 每个态的预优化几何步数上限，正整数。目标几何优化仍使用 `opt-maxsteps`。 |
| `preopt-accuracy` | 0.001 | xTB 的无量纲精度参数，允许 0.0001 到 1000，越小越严格。目标 SCF 仍使用 `conv-tol`。 |
| `preopt-max-cycle` | 300 | 每次 xTB 自洽电荷计算的迭代上限，正整数。目标 SCF 仍使用 `max-cycle`。 |
| `preopt-threads` | 继承 `threads` | 每个预优化任务的 CPU 线程数，取 1 到 `threads`。若每个 GPU 任务只分配 2 个 CPU 线程，填 2 或省略此行。 |

**中性态**从输入结构开始，依次做 GFN2-xTB 预优化和目标方法精修。阳离子、阴离子各自从精修后的中性态出发，分别按自身电荷和自旋重复这两步。两个载流子共用一个中性单点，共做 7 个目标方法的单点。四点能量全部由 `qc-engine`、`method` 和 `basis-set` 指定的目标方法计算。预优化不改动单体和二聚体的转移积分任务。

若日志中出现 `Eigenvalues below ... returning guess`，geomeTRIC 可能在初期重置了近似 Hessian。[笛卡尔坐标和内坐标之间的 Hessian 转换](https://geometric.readthedocs.io/en/latest/transition.html#hessian-transformation)含有梯度项。启用 `preopt-reproject` 后，Cube 在同一个预优化终点使用 xTB 末步梯度和目标方法首步梯度。直接转换的最小特征值不高于 1e-5 时，先恢复 xTB 的内坐标曲率，再用目标梯度转回笛卡尔形式。仅在源矩阵正定且往返转换通过核验时采用新矩阵。否则保留原矩阵和优化器的重置机制。首步的目标梯度只计算一次。

可在 `*.optimization.json` 的 `optimization.preoptimization.hessian_projection` 中查看转换结果。`action = reprojected` 表示启用了新矩阵，`unchanged` 表示原矩阵可以直接使用。`source_not_positive` 和 `roundtrip_failed` 分别表示源曲率不足和往返检查未通过。转换只影响目标优化的初始矩阵，后续迭代仍可正常更新或重置 Hessian。近似 Hessian 的特征值不能用于判断真实振动频率。

预优化适用于**真空和冻结 MM 的基态四点法**，包括显式给出的两个 SCF 态。S0/S1 的 TDA 优化、外部能量分析和能隙统计不能启用此选项。预优化使用 CPU，随后按 `qc-engine` 使用 CPU 或 GPU。选用 GPU 时，同一任务预优化期间仍占用其分配的 GPU 名额。各态依次计算，预优化线程不会额外申请资源。

在 **QM/MM** 计算中，两阶段使用同一组冻结的 MM 位置和电荷。若指定 QM–MM LJ，两个阶段都计入同一套 LJ 能量和梯度。GFN2-xTB 使用其[点电荷嵌入模型](https://xtb-docs.readthedocs.io/en/latest/pcem.html)，静电阻尼与目标 PySCF 势能面有差别。MD 拓扑和分离式输入使用 MM 元素选择原子硬度。四列 `x y z q` 点电荷文件不含元素，预优化统一采用氢的硬度，在记录中标注 `mm_hardness = hydrogen`。需要逐元素硬度时使用含元素信息的输入。

### 安装和核验

在 Linux x86_64 上用 `scripts/install.sh --cuda12` 或 `--cpu` 重新编译后，独立可执行程序自带 xTB 绑定。以源码运行时，优先使用能加载的 `xtb-python`，否则查找 `PATH` 上的 `xtb`。两者都不可用时会报错。使用 [冻结 Na⁺ 的水分子示例](../examples/reorganization/preopt.input) 可以先验证流程。该算例仅用于测试接口，力场系数为示例值。

```bash
cube examples/reorganization/preopt.input --check
cube examples/reorganization/preopt.input
cube examples/reorganization/preopt.input --resume
```

每个态写出 `*.preopt.xyz`、`*.preopt.log`、`*.preopt.json`，启用矩阵传递时另写 `*.preopt.hessian.dat`（Hartree/Bohr²）。`*.optimization.json` 的 `optimization.preoptimization` 记录预优化耗时和梯度评估次数。`*.optimized.xyz` 和 `*.trace.json` 记录目标方法的结果。xTB 自洽或几何优化不收敛会停止该任务。使用 `--resume` 时会核验输入、版本和已完成阶段的文件，更改参数后应使用新输出目录。

### 如何核对构象和耗时

每个电荷态的 `*.optimization.json` 可用于拆分计时。开启预优化时，`optimization.preoptimization.elapsed_seconds` 是 CPU 预优化秒数，`optimization.target_elapsed_seconds` 是目标方法的优化秒数（含初始化及所选的验频步骤），不含四点法单点。预优化与精修的梯度评估次数分别见 `optimization.preoptimization.evaluations` 和 `optimization.evaluations`。载流子四点法的整分子耗时见 `reorganization.json` 的 `elapsed_seconds`，比较加速比时应使用全新输出目录，避免计入续算跳过的步骤。

每个任务先在 CPU 预优化，再使用指定的量化后端精修。选择 `gpu-pyscf` 时，CPU 预优化阶段仍占用该任务的 GPU 配额，`preopt-threads` 从本任务的 `threads` 里分配。

开启预优化时，Cube 将预优化和精修的结果分别与该态的起始构型比较。若按共价半径推断可能成键、断键，或重原子二面角变化超过 60°，会打印警告并在 `*.optimization.json` 的 `optimization.conformer_review` 中标明阶段和原子编号（从 1 开始）。该提示保留计算结果，请结合 `*.preopt.xyz` 和 `*.optimized.xyz` 检查是否仍在研究同一分子和构象。

建议在同一分子和同一冻结环境下，分别测量关闭预优化、只传坐标、传坐标加 Hessian 的端到端时间，并对比两种载流子的重组能和最终构象。不同起点可能落到不同局部极小值。近似 Hessian 仅初始化第一次目标优化，验频和虚频修复仍在目标势能面上进行。

## 开壳层梯度显存不足时如何续算

如果 SCF 已经收敛，随后在 GPU4PySCF 1.9.1 的 `df/grad/uhf.py` 中计算交换项梯度时显存不足，可以给本次运行单独准备一个较小分块的后端。以下命令须使用原计算的 Python 环境，在原任务结束后执行。第一行只执行一次，目标目录须为新目录。

```bash
uv run --no-sync python scripts/prepare_gpu_gradient.py "$PWD/build/gradient-4g"
PYTHONPATH="$PWD/build/gradient-4g${PYTHONPATH:+:$PYTHONPATH}" \
  uv run --no-sync cube input --only reorganization-energy --resume
```

脚本校验原始梯度源码的 SHA-256，在独立副本内将 UHF/UKS 密度拟合梯度的可变工作区预算上限设为 4 GiB。固定张量、临时数组、SCF 等仍需额外显存。`max-memory-mb` 控制主机内存。日志中的 `[cube UHF gradient]` 打印分块大小，副本的 `provenance.json` 记录原版与修改版校验值。保留此记录与计算日志，便于复现。若源码不匹配，脚本会停止。

多帧并行时，每一帧使用独立的输出目录和一张 Slurm 分配的 GPU。可共用同一份准备好的后端。用 `--resume` 复用通过哈希校验的中性态优化和单点，未收敛的阴离子优化从中性态几何重新开始。确认阴离子梯度写入 `anion.trace.json` 后，仍须等待优化和四个单点完成。

## 冻结 MM 的 QM/MM 四点法

设置 `environment = qmmm`：MM 原子的坐标、电荷在中性/带电优化和四个单点中完全相同，只优化整个 QM 分子。使用 PySCF/GPU4PySCF 的 **固定点电荷静电嵌入**，每步能量和 QM 核梯度均包含 QM 核–MM、QM 电子–MM 静电作用，GPU 引擎不回退 CPU。控制文件例子：

```text
$reorganization-energy
input = mol/frame2000/manifest.json
molecules = 1
output = reorganization-qmmm
qc-engine = gpu-pyscf
method = b3lyp
basis-set = 6-31G(d,p)
re-method = 4-points
environment = qmmm
mm-source = manifest
mm-cutoff = 12  # Angstrom
mm-frozen = true
carriers = hole,electron
$end
```

和 `$get_dimers_monomers` 一起运行时可以省略 `input`。仓库根目录 `input` 已改为此冻结 MM 模式；上面的 `molecules = 1` 用于先选一个分子，不填写则对所有选定单体逐一构建各自的环境。可执行：

```bash
./cube input --only reorganization-energy --resume
```

`mm-source = manifest` 从提取清单中找到原 TPR/GRO/XTC，核验文件哈希、所选帧、盒子、完整分子及原子编号后读取 TPR 电荷和 XTC 坐标。以**初始 QM 全分子与 MM 全分子的最短原子距离严格小于 mm-cutoff**选入完整 MM 分子，默认继承同一控制文件中提取段的 `monomers-qmmm-cutoff`，没有提取段时为 12 Å；显式 `mm-cutoff` 可覆盖。提取与四点法共用相同的邻域选择函数，四点法从校验后的原帧重建环境，不把簇结构当成全 QM。使用整体分子的三斜盒周期镜像，不截断分子；排除中央 QM 分子，非中央的周期复制分子可作为经典环境。MM 坐标随 QM 的初始居中平移一次，之后完全冻结，不跟随优化后的 QM 重新平移或重新筛选。应按材料检查 cutoff 收敛；这是有限簇静电环境，不是无限周期 Ewald 求和。

也可以使用一个独立 QM XYZ 和外部 MM 点电荷文件：

```text
$reorganization-energy
xyz = molecule.xyz
qc-engine = gpu-pyscf
environment = qmmm
mm-charges = environment.pc
mm-frozen = true
method = b3lyp
basis-set = 6-31G(d,p)
re-method = 4-points
$end
```

点电荷文件每行四列 **x y z q**，坐标单位 Å，电荷单位元电荷；支持空行和 `#` 注释，无原子数行或表头。所有点与 QM XYZ 必须在**同一个坐标框架**中，且不能包含中央 QM 原子自身的力场电荷。文件模式只允许一个 QM XYZ，全部所给 MM 点均纳入，不应用 `mm-cutoff`。可将 LAMMPS 等程序的数据导出为该格式；当前未提供 LAMMPS 力场/轨迹自动读取。

```text
# x y z q; Angstrom/e
3.0 0.0 0.0  0.1
0.0 3.0 0.0 -0.1
```

四点使用相同环境 M：

```text
lambda(M) = [Eq(R0; M) - Eq(Rq; M)] + [E0(Rq; M) - E0(R0; M)]
```

结果保存 `mm-environment.json`（完整固定坐标、电荷、来源、镜像映射及指纹）、中性/带电优化轨迹、四个能量、带嵌入标记的 checkpoint。每步核验实际 SCF 中的 MM 坐标和电荷，优化向量只有 QM 原子。MM 内容或坐标改变时，`--resume` 拒绝复用已有结果；修改输出快照也会使续算失败。嵌入 checkpoint 不允许进入真空 DIPRO 或真空平移复用路径。

**模型范围**：这是固定电荷环境下的 QM 几何松弛重组能。`mm-vdw = none`（默认）保持此前纯静电嵌入；可按下一节加入原力场 LJ12-6 排斥和色散。未包含跨边界成键/链接原子、可极化 MM 或 MM 结构松弛，没有环境结构松弛的外球重组能。固定 MM 自身能量为常数，在差值中抵消。静电模型见 [PySCF 官方说明](https://pyscf.org/user/qmmm.html)。

### 加入原力场的 QM–MM 范德华作用

真实材料的纯静电优化可能出现 QM 原子向负 MM 点电荷过度靠近，不能把这种失败任务当作成功的重组能或性能结果。仓库根目录 `input` 已启用：

```text
environment = qmmm
mm-source = manifest
mm-frozen = true
mm-vdw = tpr
# gmx-executable = /path/to/gmx  # 可选，默认从 PATH 找 gmx
```

程序通过 `gmx dump` 读取原 TPR 已解析好的 C6/C12 **全部原子类型对矩阵**，通过 `gmx dump -sys` 核对全局原子类型与元素，再按同一 QM/MM 镜像映射绑定参数。不猜混合规则，不替换成通用 UFF 参数。当前支持 reppow=12 的 LJ_SR；非 LJ12-6、缺少参数、A/B 状态变化、虚拟位点或跨分子成键会拒绝执行。

使用有限簇裸势 `V = C12/r^12 - C6/r^6`，TPR 单位 kJ/mol、nm；每步转换成 Hartree 能量和 Hartree/Bohr 的 QM 梯度。只加 QM–MM 分子间项，不给 QM 内部重复加力场势。MM 坐标、电荷及所有 LJ 参数在四点中固定，带电态沿用原 MD 原子类型。LJ 由 CPU 计算，昂贵的电子结构能量与梯度仍可由 GPU4PySCF 加速。

该模式不复现原 MD 的 PME、potential shift/switch 或尾项修正；静电和 LJ 都作用于同一固定的完整分子有限簇，需要检查环境 cutoff 的收敛。LJ 参数随构型产生的能量进入优化及每个单点，结果单独保存 `electronic_energy_hartree`、`qm_mm_vdw_energy_hartree`、总 `energy_hartree`。标准 checkpoint 的 `scf/e_tot` 保留电子结构部分，总能量另存在 `cube_reorganization` 标记；不能拿它做真空 DIPRO。

对固定构型、固定且不随电荷态改变的 LJ 参数，LJ 在四点总和中代数抵消，但它会改变优化得到的 R0/Rq 及各项松弛能，因而不能从优化中省略。势能定义见 [GROMACS 非键相互作用说明](https://manual.gromacs.org/current/reference-manual/functions/nonbonded-interactions.html)。

把一个完整 QM/MM+LJ 簇导出到另一台计算机，无需传整个轨迹：

```bash
uv run --locked --extra workflow python scripts/export_qmmm_cluster.py \
  --manifest mol/frame2000/manifest.json --molecule 1 --cutoff 12 \
  --output build/exported-qmmm
```

输出 `molecule.xyz`、`environment.pc`、`lj.json`、来源快照与 SHA256。另一台机器只需前三个文件和量化环境，然后使用：

```text
$reorganization-energy
xyz = molecule.xyz
qc-engine = gpu-pyscf
method = b3lyp
basis-set = 6-31G(d,p)
environment = qmmm
mm-charges = environment.pc
mm-vdw = file
mm-vdw-file = lj.json
mm-frozen = true
re-method = 4-points
$end
```

LJ 文件绑定初始 QM 几何、原子顺序和 MM 坐标/电荷，不允许混用另一份 XYZ 或环境。模型和实现哈希参与续算指纹；改变参数后应选择新输出目录。

小分子示例和实际验证入口：

```bash
./cube examples/quantum/qmmm/input --plan
uv run --locked --extra workflow python scripts/validate_qmmm_workflow.py \
  --output build/qmmm-validation-new
# 兼容 GPU 上再加 --extra quantum-cuda13，并在脚本末尾加 --gpu
```

CPU 与 RTX 5090 GPU 的实际四点法、解析梯度和固定 MM 检查结果见 [QM/MM 验证报告](../runs/qmmm_frozen_mm_2026-11-07/README.md)。

## 独立脚本和验证

`scripts/get_dimers_monomers.py`、`one_mol.py`、`two_mol.py`、`reorganization_energy.py` 可分别读取相同 input，只执行对应阶段及其依赖。它们与 cube 调度器共用任务实现；旧 `run_pyscf.py` / `calculate_transfer.py` 两阶段入口保留。

```bash
uv run --locked --extra workflow python scripts/get_dimers_monomers.py input
uv run --locked --extra workflow python scripts/validate_cube_workflow.py --output build/cube-workflow-cpu
# RTX 5090 等已配置 GPU 环境
uv run --locked --extra workflow --extra quantum-cuda13 python scripts/validate_cube_workflow.py \
  --output build/cube-workflow-gpu --gpu
```

本次真实 MD 提取与 CPU 验证记录见 [cube input 报告](../runs/cube_input_2026-11-07/README.md)；新增 GPU 梯度/四点法及安装后的 `cube` 命令已在 RTX 5090 实测通过，见 [GPU 工作流报告](../runs/cube_input_gpu_2026-11-07/README.md)。GPU 报告使用乙烯/F2 小体系验证接口与数值一致性，不代表已完成真实 MD 的全部量化任务，也不是大分子加速比测试。
