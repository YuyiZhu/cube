![Cube](src/cube/assets/cube.svg)

# Cube — 有机材料的电子结构与输运动力学

Cube 旨在从**分子动力学（MD）模拟结果或晶体结构**出发，利用 GPU 加速量子化学计算和输运模拟，研究有机材料中**载流子与激子的输运性质**。借助 Cube，可以分析分子堆积和热涨落如何影响电子与空穴的迁移率，以及激子在衰变前的传播距离。

Cube 使用 [GPU4PySCF](docs/site/installation.md) 加速电子结构计算，并探索用 [NVIDIA cuEST](docs/site/surface-cuda.md) 加速量子化学积分。动力学方面，[单载流子 KMC](docs/site/gpu-kmc.md) 支持 GPU 并行模拟多条独立轨迹，[单激子 KMC](docs/site/exciton.md) 当前在 CPU 上运行。

## 快速开始

[Cube v0.1](https://github.com/YuyiZhu/cube/releases/tag/v0.1) 的程序版本号为 `0.1.0`。稳定版在 `main`，开发版在 `develop`。复现实验时可用 `git clone --branch v0.1 --single-branch https://github.com/YuyiZhu/cube.git cube` 固定源码版本。

Linux x86_64 用户先准备 C 编译器和 [uv](https://docs.astral.sh/uv/getting-started/installation/)，在自己的账户下运行以下命令。CUDA 12 安装会下载所需的运行库，计算节点需要 NVIDIA 驱动。详见[安装、更新与 Slurm 示例](examples/yy/README.md)。

```bash
git clone --branch main --single-branch https://github.com/YuyiZhu/cube.git cube
cd cube
bash scripts/install.sh --cuda12 --prefix "$HOME/opt/cube-0.1"
source "$HOME/opt/cube-0.1/env.sh"
file "$CUBE_PREFIX/bin/cube"
cube --version
cube --help
```

`bin/cube` 是由 CMake 编译的 ELF 程序，直接运行 `cube input`。随附的 `libexec/cube` 提供私有运行库。迁移时请复制整个安装目录。

使用 `--cpu` 可省去 GPU 依赖。安装脚本自动检测 C++、Fortran、Rust 工具链，要求编译全部原生程序时加 `--all-native`。获得 GPU 资源后运行 `cube-check-gpu` 验证 cuTENSOR 和 GPU4PySCF。

开发者也可在仓库内单独创建 CPU 环境。

```bash
git clone --branch develop https://github.com/YuyiZhu/cube.git cube
cd cube
uv sync --locked --extra dos --extra dynamics --extra workflow --extra transport
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build/cmake --parallel
ctest --test-dir build/cmake --output-on-failure
uv run --no-sync cube examples/dos/input
```

聚合物算例提供 [P3HT 全原子回映射和共轭段识别](examples/p3ht/backmap.md)，可从 LAMMPS 粗粒化轨迹生成带键坐标和片段表。

Cube 提供四语言通用 KMC、MD 帧提取、CPU/GPU 转移积分、冻结 MM 重组能、独立载流子 GPU KMC、单激子传输及量化驱动的分子表面跳跃。
参见[转移积分的方法与数据要求](docs/site/transfer-methods.md)、[乙烯 ET-FMO 控制文件](examples/quantum/methods/input)和[空穴与电子耦合对照表](benchmarks/ethene-transfer-methods.csv)。
态密度模块支持 PySCF 单体和周期晶胞的元素投影、垂直电离与电子添加能级分布，以及正交和非正交紧束缚模型。
独立命令为 `cube-kmc`、`cube-transfer`、`cube-dos` 和 `cube-surface-hopping`。Python 工作流入口为 `python -m cube`。兼容命令 `wren` 和旧版 Python 导入路径可继续用于已有脚本。

[旧版本在线手册](https://wren-manual-tiny-cube.leguan12138.chatgpt.site) · [手册源码](docs/site/index.md) · [DOS 理论](docs/site/dos-theory.md) · [DOS 使用](docs/site/dos-guide.md) · [软件调研与证据](docs/research/README.md) · [输运理论契约](docs/research/transport-theory.md) · [cube 架构与实施路线](docs/plans/2026-11-05-cube-carrier-transport-design.md)

## 先跑一个动力学例子

已有本地源码时直接在仓库根目录运行。下列示例在 CPU 上运行，参数用于核验程序。第一次运行会写入 `build/`，复用相同输入和结果时加 `--resume`。

```bash
uv sync --locked --extra transport --extra dynamics
uv run --no-sync cube examples/charge-carrier/traps/input-capture --check
uv run --no-sync cube examples/charge-carrier/traps/input-capture
uv run --no-sync cube examples/exciton/input
uv run --no-sync cube examples/surface-hopping/fragment-sites.input
```

| 想回答的问题 | 解读结果 |
|---|---|
| 自定义事件如何推进物理时间 | [四语言 KMC 入门](docs/site/kmc-core.md) |
| 载流子迁移率和注入后陷阱俘获概率是多少 | [迁移率](docs/site/carrier-guide.md) · [首次俘获](docs/site/first-capture.md) |
| 中性激发在衰变前传了多远 | [有向转移、猝灭和真实 MD 几何](docs/site/exciton.md) |
| 如何用原子级片段轨道模拟单载流子动力学 | [FOB-SH 与 PySCF 轨道投影](docs/site/fob-sh.md) |
| 如何在 GPU 上并行推进表面跳跃轨迹 | [CUDA 配置、数值对照与性能](docs/site/surface-cuda.md) |
| 片段布居、净电荷和跃迁次数如何随时间变化 | [表面跳跃与收敛检查](docs/site/fragment-hopping.md) |

## 源码目录

| 路径 | 职责 |
|---|---|
| `src/cube/workflow/` | 解析 `input`、调度模块和读取 MD 帧。`dimers.py` 是提取入口，`neighbors.py` 负责周期邻居，`hdf_archive.py` 负责 HDF5 读写。 |
| `src/cube/quantum/`、`dos/`、`transport/`、`exciton/`、`surface_hopping/` | 分别实现电子耦合、态密度与电容、载流子输运、激子输运和表面跳跃。 |
| `src/cube/` | 通用 Python KMC 内核、速率和模型。共享的结果写入与文件校验位于 `_files.py`。 |
| `src/wren/` | 旧版 Python 导入和命令入口的兼容层。 |
| `cpp/`、`rust/`、`fortran/` | 三种原生 KMC 实现，由根目录的 CMake 统一构建。 |

## cube input 统一入口

仓库根目录的 [input](input) 是统一维护的完整模板，每项参数均有中文注释。复制到算例目录后填写本体系的输入路径。模板预设每隔 20 帧提取一次，主入口的开关控制后续量化和动力学任务。

提供可执行脚本 `cube`，默认读取 `$get_dimers_monomers/$one-mol/$two-mol/$reorganization-energy ... $end` 格式的 `input`。主模板从 GROMACS 的 TPR、GRO 和 XTC 读取拓扑、核对原子顺序并选帧，将完整单体坐标、按 core 距离筛选的 dimer，以及每个单体和 dimer 的 MM 邻居索引写入同一个 HDF5 文件。见 [提取模块手册与 Python API](docs/site/get-dimers-monomers.md) 和 [HDF5 格式](docs/hdf5-geometry.md)。支持 CPU/GPU 单体与 dimer 量化、DIPRO，以及 vacuum / 冻结 MM 静电嵌入四点法。原始数据路径已填入仓库根目录 `input`，可直接先做预检/提取：

```bash
uv sync --locked --extra workflow
uv run --no-sync cube input --plan
uv run --no-sync cube input --only get_dimers_monomers_fragments
uv run --no-sync cube-xyz frame2000.mol8 --root ./mol/step20/geometry.h5 -o mol8.xyz
uv run --no-sync xyz2gjf mol8.xyz mol8.gjf
```

[控制文件与所有字段说明](docs/cube-input.md)。实际 anneal_a 最后一帧已提取 100 个完整分子和 550 个 dimer，并与参考脚本逐项一致。`--resume` 复用选定且已实现阶段的一致成功结果。GPU 量化可选择 CUDA 12 或 CUDA 13 环境。

`$charge-carrier`、`$exciton`、`$surface-hopping` 和 `$density-of-states` 分别组织计算。子模块 `do=1` 独立请求运行，`do=0` 禁用，省略时由主模块调度。同一子模块只执行一次。`--plan` 检查路由，`--check` 进一步核验执行条件和已有参数网络。详见[入口路由](docs/cube-input.md#顶层计算入口与模块路由)与[分支开发说明](docs/development-branches.md)。

独立单体示例（所有主模块均为 0，只有 one-mol 为 1）：`uv run --extra quantum cube examples/modules/input`。无需为调用基础功能开启载流子、激子或表面跳跃计算。

主模块内可逐项选择 `get_dimers_monomers/one-mol/two-mol/reorganization-energy/kmc=0/1`。子模块本身 do 被注释时由主模块调度；若另设 do=1，仍是独立请求。完整字段和已有量化数据的接法见 [载流子流程](docs/charge-carrier.md)。

无需量化即可运行验证例子：`uv run --extra transport cube examples/charge-carrier/input`。该示例使用合成周期链。[GPU KMC](docs/site/gpu-kmc.md) 支持同一入口、静态材料网络与独立随机轨迹。

[电子俘获与释放对照](examples/charge-carrier/traps/README.md)给出同一主链加入局域电子态前后的迁移率、占据率和驻留时间。在 `$kmc` 中用 `trap-sites` 标记已有位点，CPU 和 GPU 均按所有轨迹的实际等待时间统计。示例使用假设参数。

新增 `frame_step` 多帧提取和 `monomers-qmmm-cutoff` 单体环境簇，支持后续量化逐帧调度；真实轨迹 1980/2000 帧及断点续算结果见[多帧提取验证](runs/frame_extraction_2026-11-08/README.md)。

GRO 三维簇查看器已迁至独立项目 [cube-view](https://github.com/Tiny-Cube/cube-view)，实现、uv 环境、测试和发布均在新仓库维护。查看器使用 `uv run cube-view structure.gro --cutoff 6 --open`，不依赖本项目。

`cube input` 的小分子流程已在 RTX 5090 通过 CPU/GPU 对照，包括 DIPRO、GPU 梯度优化、vacuum 四点重组能及断点续算，见 [GPU 工作流实测](runs/cube_input_gpu_2026-11-07/README.md)。实际 MD 的全部量化任务尚未运行。

新增冻结 MM 的 QM/MM 四点法：环境坐标、电荷固定，只优化 QM 分子；可从 GROMACS 帧自动选取完整邻近分子，或读取外部点电荷文件。CPU/GPU 优化、梯度、四点能量及续算已实测，见 [原静电模型验证](runs/qmmm_frozen_mm_2026-11-07/README.md)。现在另支持原 TPR 的 QM–MM LJ12-6 排斥/色散，根目录 `input` 已启用；见[范德华参数与异机导出](docs/cube-input.md#加入原力场的-qmmm-范德华作用)。未包含可极化 MM。

通用 `$reorganization-energy` 支持显式态对、CPU PySCF 真空 S₀/S₁ 四点优化、冻结 MM 的基态电荷/自旋扇区、外部能量导入、振动模垂直梯度与双系综能隙分析。控制文件和输出定义见[重组能手册](docs/site/reorganization.md)。分析同一帧内不同分子的重组能，可用[逐分子统计示例](examples/reorganization/frame-statistics.md)。

独立的 G16/GPU 同模型比较工具已完成小体系能量、梯度和完整四点法数值预检；2026-11-08 的真实 6 Å 材料计时提交时处于等待旧 CPU 任务的队列中，尚无加速倍数，见[对比范围与验证记录](runs/g16_gpu_qmmm_6A_2026-11-08/README.md)。

## 新增：GPU 转移积分

已知两个分子在同一二聚体中的 XYZ 坐标时，可直接运行[双 XYZ 的 PySCF–POD2 示例](examples/quantum/pod2.md)。示例包含独立脚本和 Cube 命令，两者均可用仓库中的乙烯分子对做数值对照。

[理论公式、原始论文与使用方法](docs/transfer-integrals.md) · [RTX 5090 实测](runs/transfer_gpu_2026-11-06/README.md)

提供收敛二聚体投影 DIPRO、中性 frozen-density 近似、受适用性检查约束的 ESID，以及明确标注单电子近似的 orbital GMH。支持空穴/电子与多轨道耦合块；SCF 失败不会输出伪有效参数。代码注释引用各方法原论文。量化依赖可选，通用 KMC 仍可独立安装。

支持你指定的两阶段流程：**单体/dimer XYZ → 独立 PySCF 脚本 → `.chk` 输出 → TOML 控制文件与独立转移积分脚本 → JSON**。详见[完整使用说明](docs/pyscf-transfer-workflow.md)。CPU 示例：

```bash
uv run --locked --extra quantum python scripts/run_pyscf.py \
  examples/quantum/ethylene_a.xyz examples/quantum/ethylene_b.xyz \
  examples/quantum/ethylene_ab.xyz --output-dir examples/quantum/results
uv run --locked --extra quantum python scripts/calculate_transfer.py examples/quantum/transfer.toml
```

第二阶段只读取已有结果，不重新运行 SCF。两阶段可分别选择 CPU/GPU，控制文件指定三份 checkpoint、计算方法、载流子和输出路径。标准 `.log` 通常没有完整轨道矩阵，不能替代 `.chk`。

加载安装目录的 `env.sh` 后，在已分配 GPU 的节点上可直接计算 XYZ 文件。

```bash
cube-transfer \
  --fragment-a examples/quantum/ethylene_a.xyz \
  --fragment-b examples/quantum/ethylene_b.xyz \
  --backend gpu --basis def2-svp --xc b3lyp \
  --method dipro --output build/transfer.json
```

CPU 使用 `--extra quantum` 和 `--backend cpu`。材料 KMC 可单独安装 `--extra transport-cuda13`。QM/MM 重组能使用 `cube input`，详见[冻结 MM 控制说明](docs/cube-input.md#冻结-mm-的-qmmm-四点法)。独立转移积分仍使用真空模型。

## 当前基础：通用 KMC

四套**独立实现**：Python、C++17、Rust、Fortran 2008。Python 用 **uv** 构建。

核心面向任意连续时间 Markov 跳跃过程：你定义状态、当前事件的速率和事件执行后的变化，引擎负责选择事件与推进物理时间。状态可以是对象、字符串队列、自旋数组、图、设备状态、包含实数属性的结构体等。**不要求粒子、坐标、化学计量或输运模型。**

## 从自己的问题开始

只需要两个方法：

```python
from cube import Engine

class Machine:
    def __init__(self):
        self.online = True
        self.failures = 0

    def propensities(self):
        # 故障 / 修复：当前不能发生的事件速率为 0。
        return [0.02, 0.0] if self.online else [0.0, 0.5]

    def fire(self, event):
        self.online = (event == 1)
        self.failures += (event == 0)

model = Machine()
engine = Engine(model, seed=42)
for record in engine.run(max_steps=10000, until=1000.0):
    print(record.time, model.online, model.failures)
```

也可以使用 `EventModel`，组合事件的 `rate`、`action` 和可选的 `enabled` 回调；事件工厂可以在每步生成不同数量的事件。示例见 [Python](examples/generic.py)、[C++](examples/generic.cpp)、[Rust](rust/examples/generic.rs)、[Fortran](examples/generic.f90)。四种语言的排队示例已做逐结果一致性检查；Python 还提供 Ising 自旋翻转示例。

## 安装、构建、验证

顶层构建使用 CMake 3.25+，编译 C++17、Fortran 和 Cargo/Rust，通过 uv 构建 Python 3.11+ 的 wheel。Linux 下按以下命令构建、测试和安装。Python 科学依赖采用项目锁文件。

```bash
uv sync --locked --extra workflow --extra dos --extra transport --extra dynamics
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build/cmake --parallel
ctest --test-dir build/cmake --output-on-failure
cmake --install build/cmake --prefix "$HOME/.local"
```

`build/cmake/bin/` 提供三种原生 CLI 和通用排队示例。Python 包在 `build/cmake/dist/`。`cmake --build build/cmake --target cube_package` 同时生成 wheel 和源码包。其他选项、安装目录和下游 CMake 库接口见[安装手册](docs/site/installation.md)。

## 核心契约

| 能力 | Python | C++ | Rust | Fortran |
|---|---|---|---|---|
| 自定义模型 | `propensities/fire` 两方法 | 派生 `Model` | 实现 `Model` trait | 扩展 `model_t` |
| 回调适配器 | `EventModel[S]` | `EventModel<State>` | `EventModel<S>` | `callback_model_t` |
| 状态类型 | 任意 Python 对象 | 任意 C++ 类型 | 任意 Rust 类型 | `class(*)` 自定义派生类型 |
| 动态事件目录 | 支持 | 支持 | 支持 | 支持 |
| 替换随机源 | `uniform()` 对象 | `std::function<double()>` | `RandomSource` trait | 过程指针 `random` |
| 逐步执行 / 观察 | `step` / 生成器 | `step` / 回调 | `step` / 回调 | `step` / 回调 |

每一步速率可以依赖整个当前状态；事件间保持恒定。事件索引在一次计算与执行之间必须一致。自定义模型无需实现 `state()`、`position()`；它们只是内置模型的可选数值观测。任意字段可直接在观察函数中从模型读取，输出格式由你决定。具体扩展方式见 [API 文档](docs/api.md)。

算法为 Gillespie direct SSA / rejection-free KMC：

\[
A=\sum_i a_i(x),\quad \Delta t=-\log(u_1)/A,\quad P(i\mid x)=a_i(x)/A.
\]

零总速率返回吸收态；超过截止时间的事件不执行；负数、NaN、无限速率和不能推进的浮点时间被拒绝。内核每步 O(M) 扫描，M 为当前事件数，适合作为清晰、可扩展、经过核对的通用基础实现。

## 可选领域适配器与命令行

仓库另外附带有向图跳跃、质量作用反应网络，以及 Marcus / Arrhenius / Miller–Abrahams 速率函数。这些是应用层，不限制核心方法库。`KMC1` 文件目前只序列化这两个内置模型，**任意自定义模型通过库 API 接入**。

四个命令的参数相同：`MODEL [STEPS [SEED [UNTIL]]]`。默认 1000 事件、seed=1、无时间限制；`UNTIL` 是绝对模拟时间。CSV 写 stdout，结束状态写 stderr。

```bash
uv run ukmc examples/two_state.kmc 10000 42 10 > build/python.csv
./build/cmake/bin/ukmc-cpp examples/two_state.kmc 10000 42 10 > build/cpp.csv
./build/cmake/bin/ukmc-rust examples/two_state.kmc 10000 42 10 > build/rust.csv
./build/cmake/bin/ukmc-fortran examples/two_state.kmc 10000 42 10 > build/fortran.csv
```

[文件格式](docs/format.md) · [算法与统计注意事项](docs/algorithm.md) · [参考来源与设计选择](docs/references.md) · [验证记录](docs/validation.md)

## 验证与当前边界

检查涵盖：任意状态与动态事件、禁用事件、指数等待时间与分支概率、截止时间、吸收态、非法输入、跨语言轨迹、通用排队例子、两态时间占据、反应守恒、固定时间扩散和出生死亡解析结果。

当前支持有限事件目录、分段恒定速率的 CTMC。持续随时间变化的 hazard、非指数等待时间、无限速率/Zeno 过程需要不同算法，不能直接套此内核。KMC 核心尚未实现 dependency graph/Fenwick tree 加速、MPI/GPU、通用检查点或 VOTCA 数据库导入；GPU 电子结构适配器为上述独立可选模块。

默认 MINSTD 随机流主要用于四语言回归，可替换随机源；其周期和精度有限，长程生产模拟或并行独立流请接入合适的随机数生成器。Fortran 参数错误目前 `error stop 2`，其他版本分别使用异常或 `Result`。详见算法文档。

参考 VOTCA 的速率/事件分层与 pyMINDs 的输运理论，独立实现通用内核，没有复制上游源码。项目采用 MIT 许可。

## 真实体系验证

已使用 `e_006_ether_12-17_0` 的 100 个分子、550 对实际电子耦合，计算 Marcus 跃迁速率并完成四语言一致性和固定时间轨迹验证。输运是通用内核的一项应用验证；自定义问题仍通过上述两方法接口接入。

[体系报告与复现方法](runs/e_006_ether_12-17_0/README.md) · [机器可读结果](runs/e_006_ether_12-17_0/summary.json)

![真实体系 MSD 与精确 CTMC 对照](runs/e_006_ether_12-17_0/kmc_validation.png)

## 速度实测

[四语言计算速度报告](runs/performance_2026-11-02/README.md) 分别比较纯计算和含 CSV 输出的端到端耗时，覆盖两态模型、反应网络及真实分子体系。完整测速驱动及复现命令见 [benchmarks](benchmarks/README.md)。

[外场与电解质教程](docs/site/field-and-electrolyte.md)给出漂移迁移率、冻结离子构型的电子填充电容，以及从平衡充电曲线计算通道微分电容的输入和数值算例。
