# yy 上的 Cube 安装与资源分配

## 从 Git 获取源代码

以下步骤适用于 yy 账户和 CUDA 12.8 服务器。集成分支为 `feat/cube`。登录后先检查离线工具包与初装所需的 Python 3.11。这两项已在 yy 上准备好，不包含在 Git 仓库中。

```bash
ls ~/opt/cube-build-kit/{tools,rust,wheels}
ls ~/opt/cube/python/bin/python3.11
mkdir -p ~/codex
cd ~/codex
```

首次安装时选择一种获取方式。服务器能连接 GitHub 时，执行以下命令。

```bash
git clone --branch feat/cube --single-branch https://github.com/YuyiZhu/cube.git cube
```

如果服务器不能连接 GitHub，在能联网的电脑上运行以下命令。已有检出 `feat/cube` 的仓库时，可直接进入仓库并用 `git pull --ff-only origin feat/cube` 更新，跳过前两行。将下方的 `gpu-sui` 换成自己的 SSH 别名。更新时也可以重新生成并上传。

```bash
git clone --branch feat/cube --single-branch https://github.com/YuyiZhu/cube.git cube
cd cube
git bundle create ../cube.bundle refs/heads/feat/cube
scp ../cube.bundle gpu-sui:~/codex/cube.bundle
```

离线包传到 yy 后，在 yy 上执行以下命令，仅首次需要克隆。

```bash
cd ~/codex
git clone --branch feat/cube --single-branch ./cube.bundle cube
git -C cube remote set-url origin https://github.com/YuyiZhu/cube.git
```

## CMake 编译与安装

源码目录可以自行指定。脚本在源码树的 `build/yy` 中构建，安装目录默认为 `~/opt/cube-0.1`，目录名沿用已有约定。实际版本见 `pyproject.toml`。重装前请用 `squeue -u "$USER"` 确认没有作业正在使用目标版本。

```bash
cd ~/codex/cube
git branch --show-current
git log -1 --oneline
CUBE_PREFIX="$HOME/opt/cube-0.1" CUBE_BUILD_JOBS=4 bash scripts/install-yy.sh
source ~/opt/cube-0.1/env.sh
command -v cube
cube --help
cube-python -I -m pip check
cube-python -I -c 'from importlib.metadata import version; print({k:version(k) for k in ("gpu4pyscf-cuda12x","cupy-cuda12x","cutensor-cu12")})'
```

脚本首次安装时复制 `~/opt/cube/python` 和已有的 GROMACS。保留这个基础目录。离线工具包 `~/opt/cube-build-kit` 提供 uv、CMake、Rust、绘图依赖以及固定版本的 wheel。脚本用 uv 安装 CuPy 13.4.1、cuTENSOR 2.2.0、NumPy 2.2.6 与 cloudpickle，随后 CMake 配置 Release、编译 C++、Fortran、Rust，并调用 uv 打包 Python。通过原生程序、wheel 和四语言一致性测试后执行安装。完整 Python 测试另行运行。

yy 的 Bash 已设置默认命令路径。在新的 shell 或 Slurm 脚本中可再次执行 `source ~/opt/cube-0.1/env.sh`。安装后可在任意计算目录运行 `cube input`。使用独立目录试装时更改 `CUBE_PREFIX` 并加载对应的 env.sh。更换离线工具包时用 `CUBE_TOOLS` 指向包含 tools、rust、wheels 的目录。

## 后续更新

在 yy 进入 `~/codex/cube`，联网时执行 `git pull --ff-only origin feat/cube`。离线时重新上传 bundle，执行下方两条命令。两种方式更新后都要重新执行上面的安装脚本。

```bash
git fetch "$HOME/codex/cube.bundle" refs/heads/feat/cube
git merge --ff-only FETCH_HEAD
```

## 提交第一个双卡任务

从空目录开始。完整模板在 `~/opt/cube-0.1/input`，以下小样只开启独立单体模块，用四个不同键长的 H₂ 检查双卡量化。

```bash
work=$(mktemp -d "$HOME/codex/my-cube.XXXXXXXX")
cd "$work"
cp ~/opt/cube-0.1/examples/yy/* .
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

## 并发计算单体、二聚体与重组能

在 yy 上可以直接复制乙烯二聚体示例。它执行真空 B3LYP/6-31G(d) 单点、DIPRO 空穴耦合和第一个单体的四点法。真实体系需要替换几何和参数，删除 `molecules = 1` 后会计算所有选中分子。

```bash
work=$(mktemp -d "$HOME/codex/parallel.XXXXXXXX")
cd "$work"
cp ~/opt/cube-0.1/examples/parallel/* .
cube input --plan
sbatch run.sbatch
```

示例在 `$device_source` 中启用 `parallel_quantum = 1`，采用单节点 `executor = local`。每个模块使用 1 张卡、2 个 CPU 线程、4000 MB 主机内存预算，合计 3 张卡、6 个逻辑 CPU 和 12000 MB。Slurm 申请 24 GiB，为其他开销留余量。只申请两张卡时，可将一个模块改为 `qc-engine = pyscf`、`gpu-count = 0`，同时把全局 GPU 上限和 sbatch 卡数改成 2。每个模块的输出目录要分开。

结构提取结束后，A、B 的单体计算与 AB 的二聚体计算、重组能优化可重叠。真空 DIPRO 对当前帧先做 AB 单点，投影前等本帧单体检查点，按坐标和量化设置匹配。未覆盖的单体会补算。使用各自的 QM/MM 外场时，二聚体会在自己的外场中计算 A、B、AB。POD2 只需 AB。KMC 等并发组结束后再执行。当前并发组不含 `two-fragment`，也不与多节点 `executor = slurm` 组合。

在 `workflow.json` 的 `resources.parallel_group.assignments` 中可查看每个模块的 CPU、可见 GPU 和开始结束时间。提交前用 `cube input --plan` 核对 `parallel_group.total`。无须手动指定卡号。
