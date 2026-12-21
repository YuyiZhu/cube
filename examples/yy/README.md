# Linux 用户安装与 Slurm 资源分配

## 从 GitHub 获取源码

适用于 Linux x86_64 和 Bash。安装目录默认为 `$HOME/opt/cube-0.1`，需要写入权限。准备 Git、C 编译器（例如 GCC）与 [uv](https://docs.astral.sh/uv/getting-started/installation/)，建议使用 uv 0.13.10。已有 uv 时可以跳过下面的安装命令。

```bash
curl -LsSf https://astral.sh/uv/install.sh -o uv-install.sh
sh uv-install.sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

首次拉取时使用稳定分支 `main`。若要复现固定版本，可将下面的 `--branch main` 改为 `--branch v0.1`。

```bash
git clone --single-branch --branch main https://github.com/YuyiZhu/cube.git cube
cd cube
```

已有克隆时，先在仓库根目录用 `git status --short` 检查并保存自己的修改。确认没有作业正在使用目标安装。若当初用 `--single-branch --branch feat/cube` 克隆，先执行一次 `git remote set-branches origin main`，让这个克隆改为跟踪稳定分支。普通多分支克隆跳过这一步。

```bash
git fetch origin --tags
git checkout main
git pull --ff-only origin main
git log -1 --oneline
```

查看本次发布可用 `git show --no-patch v0.1`。如果希望始终编译该版本，执行 `git checkout --detach v0.1` 后再安装。需要跟踪后续发布时切回 `main`。

## 构建与安装

```bash
bash scripts/install.sh --cuda12 --prefix "$HOME/opt/cube-0.1" --jobs 4
source "$HOME/opt/cube-0.1/env.sh"
command -v cube
cube --version
cube --help
file "$CUBE_PREFIX/bin/cube"
ldd "$CUBE_PREFIX/bin/cube"
```

安装脚本只使用当前账户。原命令 `bash scripts/install-yy.sh` 转到同一套流程。首次安装需能下载 Python 和 PyPI 包。uv 按 `uv.lock` 在源码树的 `build/install-cuda12/venv` 下准备构建工具和依赖。CMake 使用 Ninja 和 C 编译器，把通过 Cython 转换的命令入口和工作流调度代码链接到 `bin/cube`。编译时无需可见 GPU。

`file` 的输出应含 `ELF 64-bit`。运行时直接执行 `cube input`，不用激活虚拟环境。安装目录包含以下内容。

- `bin/cube` 是 Linux 可执行文件，`cube-kmc` 等子命令通过链接指向同一个程序。
- `libexec/cube` 提供私有 CPython 3.11、编译后的辅助模块、科学计算库和所选的 CUDA 运行库。动态库按程序的相对路径查找，`ldd` 可检查 libpython 的实际位置。
- `input` 是完整模板，`examples` 是小型算例，`env.sh` 配置 PATH 和 GPU 缓存。

安装后不需要保留源码、构建目录、uv 或系统 Python 才能运行。迁移到兼容的 Linux 环境时请复制整个安装目录，单独复制 `bin/cube` 会缺少运行库。运行时仍需兼容的系统库。源码仓库的 uv 开发环境和 wheel 构建保留给开发者。

| 参数 | 行为 |
|---|---|
| `--cuda12` | 默认。下载 CUDA 12.8 运行库、CuPy 13.4.1、cuTENSOR 2.2.0 和 GPU4PySCF 1.9.1。请为构建、缓存和安装预留至少 15 GB 空间，计算节点须有兼容驱动 |
| `--cpu` | 省去 GPU 依赖。请为 CPU 和 CUDA 使用不同安装目录 |
| `--all-native` | 要求 C++17、Fortran 2008 和 Rust/Cargo（支持锁文件 v4）工具链齐全，缺一即报错 |
| `--skip-native-kmc` | 编译主程序，保留量化与所选 GPU 功能，跳过 C++、Fortran 和 Rust 的 KMC 程序 |
| `--prefix DIR` | 优先于环境变量 `CUBE_PREFIX`。使用无空格的独立目录。旧版安装或其他软件目录请保留并另选新目录 |
| `--jobs N` | CMake 并行编译数，默认 4，也可以设置 `CUBE_BUILD_JOBS` |

构建主程序需要 C 编译器，可用 `CC` 指定。此外，默认检测 `c++`、`gfortran`、`cargo` 和 `rustc`。若集群提供编译器模块，可先加载模块，或设置 `CXX`、`FC`。脚本开头会列出启用的语言。原生工具链齐全时，安装阶段运行 7 项 CTest，包括四语言一致性测试。安装后自动验证 ELF 入口、CPU 单点计算和断点续算。完整 Python 测试另行运行。需要从 TPR 读取 LJ 系数时还要在作业环境加载 GROMACS，确保 `gmx` 在 PATH 中，或在 input 中指定 `gmx-executable`。

在新终端及 Slurm 脚本中加载同一个 `env.sh`，它会设置命令路径和 GPU 缓存。若希望每次登录 Bash 自动生效，可把下行加到 `~/.bashrc`，自定义安装时改成对应目录。

```bash
source "$HOME/opt/cube-0.1/env.sh"
```

### GPU 核验

仅在获分配的 GPU 上执行。以下命令会实际运行张量收缩和 H₂ 的 B3LYP 单点。按集群规则修改分区和 GPU 类型。单机有可用 GPU 时直接运行 `cube-check-gpu`。

```bash
srun -p gpu --gres=gpu:1 -n1 -c2 --time=00:10:00 cube-check-gpu
```

输出应包含 GPU 名称、cuTENSOR 检查结果和收敛能量。首次 CUDA 即时编译可能较慢。加载环境后直接执行 `cube input`，无需 `uv run`。

### 更新和有限网络环境

更新源码后，在相同安装目录重新运行上面的安装脚本。完整缓存过所需的 uv 包、构建依赖和 Python 后，可用 `UV_OFFLINE=1 bash scripts/install.sh --cuda12` 离线重装。首次安装仍需能访问 Python 下载源和包索引，或事先备好当前用户的 uv 缓存。

如果服务器仅无法访问 GitHub，可在联网电脑的最新克隆目录执行 `git bundle create ../cube.bundle refs/heads/main`，上传离线包。在服务器首次拉取执行 `git clone --branch main --single-branch ./cube.bundle cube`。后续更新时上传新的包，在源码目录执行 `git fetch ../cube.bundle refs/heads/main` 和 `git merge --ff-only FETCH_HEAD`。Git 包只含源码与历史。

## 提交第一个双卡任务

从空目录开始。完整模板在 `$CUBE_PREFIX/input`，以下小样只开启独立单体模块，用四个不同键长的 H₂ 检查双卡量化。

```bash
work=$(mktemp -d "$HOME/my-cube.XXXXXXXX")
cd "$work"
cp "$CUBE_PREFIX"/examples/yy/* .
cube input --plan
cube input --check
sbatch run.sbatch
squeue -u "$USER"
```

`run.sbatch` 通过 Slurm 申请同一节点的 2 张 RTX 5090、4 个 CPU 和 16 GiB 主机内存。脚本里的 10 分钟限时适用于小样，正式计算请按任务规模修改。不要手动指定物理卡号。运行时查看 `cube-作业号.log`，结束后查看 `cube-results/workflow.json` 的 `resources`、`worker_gpu`、`converged` 和能量。

## 对照 input 与 Slurm

| 参数 | 本例 | 作用 |
|---|---:|---|
| `total_gpu` | 2 | 全流程允许同时使用的 GPU 上限 |
| `total_cpu` | 4 | 全流程逻辑 CPU 上限 |
| `total_mem` | 16GiB | 所有工作进程合计的主机内存上限 |
| `gpu-count` | 2 | 本阶段同时运行两个 GPU 工作进程，各用一张卡 |
| `threads` | 2 | 每个量化进程的 CPU 线程数 |
| `max-memory-mb` | 4000 | 每个 PySCF 进程的主机内存预算，单位 MB |

Slurm 负责申请资源，`$device_source` 在分配的资源内限制 Cube。单节点使用 `executor = local`，通过一次 `srun` 启动 Cube。多节点分子量化的 `executor = slurm` 会由 Cube 自己启动作业步，参见源码中的 `examples/slurm`。

本例的 `resource_requests` 为 2 GPU、4 CPU、8000 MB。4 个分子分给两个进程，各处理两个。切换为单卡时，把 `--gres=gpu:5090:2`、`total_gpu` 和 `gpu-count` 的卡数都调为 1。CPU 数可相应改为 2。未写 `gpu-count` 的 GPU 分子量化默认 1 卡。

省略 `parallel_quantum` 或设为 0 时，单体、二聚体、重组能按次序执行。设为 1 时，三个模块在单节点并发执行。每次调整后查 `cube input --plan` 中的请求。超过预算会报错。`--check` 检查输入和工作流依赖，不执行 GPU 计算。已有结果可把批处理最后一行改成 `srun --ntasks=1 cube input --resume`，校验通过的结果会复用。升级 CuPy、NumPy 或 cuTENSOR 会改变检查点指纹，旧结果请用原环境续算。

- `$one-mol`、`$two-mol`、`$two-fragment` 以独立单体、分子对、片段对为并行单位。CPU 模式用 `qc-engine = pyscf`、`gpu-count = 0`，并发数为 `floor(cpu-cores / threads)`，省略 `cpu-cores` 时为 1。
- GPU `$reorganization-energy` 按分子分卡，单个分子的四点法留在同一张卡。显存不足时，增加卡数只会增加并行的分子数。主机内存需给 PySCF 之外的进程、库和工作区留余量。
- `$kmc` 使用 `backend = gpu` 时单卡并行多条独立载流子轨迹。不能给该段添加 `gpu-count`。
- 主入口 `do = 1` 按入口内开关选择子模块。独立子模块可自行设 `do = 1`，主入口全关时它仍运行。模板默认独立开启结构提取，单独算量化时记得关掉它。相对路径以控制文件所在目录为准。

## 两张 GPU 动态分担二聚体和重组能

源码示例为 `examples/yy/dynamic.input` 和 `examples/yy/dynamic.sbatch`。安装后，在包含 `anneal_a.tpr`、`anneal_a_fix.gro`、`anneal_a.xtc`、`core.txt` 的新计算目录执行以下命令。确保计算节点能找到 `gmx`，按集群要求设置脚本中的分区、GPU 型号和作业时限。

```bash
source "$HOME/opt/cube-0.1/env.sh"
cp -n "$CUBE_PREFIX"/examples/dynamic/{input,run.sbatch} .
cube input --check
sbatch run.sbatch
```

在已有控制文件中，可将 `$device_source` 设为 `executor = local`、`parallel_quantum = dynamic`、`total_gpu = 2`。两个量化段各用 `qc-engine = gpu-pyscf` 和 `gpu-count = 2`。起初两张卡各处理一个模块。空闲卡可接手另一边未开始的分子对或单体。在运行中的 `dynamic-作业号.log` 搜索 `cube: GPU`，完成后在 `cube-workflow/workflow.json` 查看 `resources.parallel_group.workers` 中的分配记录。续算用 `sbatch run.sbatch --resume`。若开启 `one-mol`，它先独立执行。KMC 等两个模块汇总后运行。

## 并发计算单体、二聚体与重组能

可以直接复制乙烯二聚体示例。它执行真空 B3LYP/6-31G(d) 单点、DIPRO 空穴耦合和第一个单体的四点法。真实体系需要替换几何和参数，删除 `molecules = 1` 后会计算所有选中分子。

```bash
work=$(mktemp -d "$HOME/parallel.XXXXXXXX")
cd "$work"
cp "$CUBE_PREFIX"/examples/parallel/* .
cube input --plan
sbatch run.sbatch
```

示例在 `$device_source` 中启用 `parallel_quantum = 1`，采用单节点 `executor = local`。每个模块使用 1 张卡、2 个 CPU 线程、4000 MB 主机内存预算，合计 3 张卡、6 个逻辑 CPU 和 12000 MB。Slurm 申请 24 GiB，为其他开销留余量。只申请两张卡时，可将一个模块改为 `qc-engine = pyscf`、`gpu-count = 0`，同时把全局 GPU 上限和 sbatch 卡数改成 2。每个模块的输出目录要分开。

结构提取结束后，A、B 的单体计算与 AB 的二聚体计算、重组能优化可重叠。真空 DIPRO 对当前帧先做 AB 单点，投影前等本帧单体检查点，按坐标和量化设置匹配。未覆盖的单体会补算。使用各自的 QM/MM 外场时，二聚体会在自己的外场中计算 A、B、AB。POD2 只需 AB。KMC 等并发组结束后再执行。当前并发组不含 `two-fragment`，也不与多节点 `executor = slurm` 组合。

在 `workflow.json` 的 `resources.parallel_group.assignments` 中可查看每个模块的 CPU、可见 GPU 和开始结束时间。提交前用 `cube input --plan` 核对 `parallel_group.total`。无须手动指定卡号。
