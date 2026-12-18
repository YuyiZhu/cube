# 用 GPU 并行计算表面跳跃

有许多条独立轨迹时，可以让 GPU 同时推进一个批次。对本页的乙烯二聚体，8 条轨迹用 CPU 更快，128 条轨迹用单张 RTX 5090 快约 10.94 倍。建议先用自己的模型做一次短程对照。

## 从一个算例开始

从仓库根目录运行。驱动支持 CUDA 13 时，可用以下命令准备独立的动力学环境。如果同一环境还要做量化，请在同一次同步中列出所需的其他 extra。

```bash
uv sync --locked --extra dynamics-cuda13
uv run --no-sync cube examples/surface-hopping/fob-sh-cuda.input --check
uv run --no-sync cube examples/surface-hopping/fob-sh-cuda.input
uv run --no-sync cube examples/surface-hopping/fob-sh-cuda.input --resume
```

本页实测使用现有的 CUDA 12 环境，Python 3.11、NumPy 2.4.6 和 `cupy-cuda12x==13.6.0`。在该类环境中保留匹配的 CUDA 库和 CuPy，跳过上面的 CUDA 13 同步命令。同一个环境只安装一种 CuPy。

{download}`GPU 控制文件 <../../examples/surface-hopping/fob-sh-cuda.input>` 与 [FOB-SH 教程](fob-sh.md) 共用同一个乙烯二聚体。主入口 `$surface-hopping` 调用以下子模块，路径相对于控制文件。

```text
$surface-hopping-dynamics
do = 1
input = fob-sh.toml
backend = cuda
gpu-count = 1
batch-size = 32
output = ../../build/surface-hopping/fob-sh-cuda
$end
```

`--check` 只解析输入和资源请求。实际运行时会检查可见设备，CUDA 不可用时会报错。完成后检查 `result.json` 中的 `backend` 和 `cuda`，后者记录显卡、CuPy、运行时和精度。`--resume` 仅复用输入、实现与输出校验一致的已完成结果。切换后端、修改批量或改变轨迹数时，请换输出目录。

## 总轨迹数与每卡批量

| 参数 | 含义 | 示例 |
|---|---|---|
| TOML 中 `[dynamics]` 的 `trajectories` | 本次总轨迹数 | 128 |
| `backend` | 默认 `cpu`，用 `cuda` 启用 GPU | `cuda` |
| `gpu-count` | 同一节点的可见卡数，不能超过总轨迹数。CUDA 默认 1，CPU 为 0 | 2 |
| `batch-size` | 每张卡同时推进的轨迹上限。CUDA 默认 32，CPU 为 1 | 32 |

上表中两张卡每轮共跑 64 条，分两轮完成。示例 TOML 只设了 8 条，即使把批量调到 128 也只会计算 8 条。要复现下方大批量设置，修改 `[dynamics]` 中已有的 `trajectories = 128` 和 `output-stride = 10`，再将子模块的 `batch-size` 设为 128 并使用一张卡。

也可在 TOML 中添加以下段落。工作流子模块或独立命令行显式指定的参数优先于 TOML 中的同名参数。

```toml
[execution]
backend = "cuda"
gpu-count = 1
batch-size = 128
```

多卡用单进程、每卡一个工作线程。使用 Slurm 时让调度器设置 `CUDA_VISIBLE_DEVICES`，在同一节点申请足够的卡和 CPU 核。若设置 `$device_source`，`total_gpu` 和 `total_cpu` 也要覆盖该模块的请求。以下命令适用于配置了 `gpu:5090` 的集群。

```bash
srun -N1 -n1 -c4 --gres=gpu:5090:2 \
    uv run --no-sync cube-surface-hopping examples/surface-hopping/fob-sh.toml \
    --backend cuda --gpu-count 2 --batch-size 32 --output build/fob-dual
```

显存不足时先减小 `batch-size`，保持 `trajectories` 和时间步长不变。FOB-SH 的片段数、原子数和轨道对数都会影响显存。每批返回的轨迹帧还会占用主机内存，长轨迹可适当增大 `output-stride`。跳跃统计与能量漂移等诊断仍计算每个核步。

## 哪些步骤在 GPU 上运行

支持 `fob-sh`、`fragment-sites`、`lvc` 和 `tully-1` 至 `tully-3`。CPU 准备共同初始帧、为每条轨迹分配 PCG64 随机数流并按编号汇总结果。GPU 用双精度实数和复数批量计算哈密顿矩阵及导数、绝热态与非绝热耦合、电子振幅、核坐标和动量，执行跳跃判定、动量重标度及可选的 EDC 退相干。FOB-SH 还在 GPU 上更新 Slater 2p 轨道重叠、Löwdin 正交化及移动基导数。

给定种子后，每条轨迹按全局编号取随机数。浮点舍入可能改变靠近阈值的跳跃，长时间轨迹还需比较系综统计和误差。近简并、相邻步态身份不明确或跳跃概率越界时会停止。请先检查能隙和步长。

## 单卡数值与速度对照

乙烯二聚体初温 300 K，种子 2026，核步长 2 原子单位，每步 4 个电子子步，共 200 步，每 10 步采样，关闭退相干。CPU 限制为单线程，GPU 为单张 RTX 5090，每卡批量上限 128。每种规模先在 GPU 上预热 2 步，再分别计时一次 `run_control`，包含输入解析、传播和结果写入，不含进程启动、排队或预热。CUDA 运行时与驱动 API 的版本号分别为 12090 和 12080。

| 轨迹数 | CPU 耗时 | GPU 耗时 | CPU 耗时 / GPU 耗时 | 接受 / 受挫 | 片段布居最大绝对差 |
|---:|---:|---:|---:|---:|---:|
| 8 | 2.137 s | 3.173 s | 0.67 | 1 / 2 | 2.17 × 10⁻¹⁴ |
| 128 | 34.331 s | 3.139 s | 10.94 | 22 / 44 | 2.21 × 10⁻¹⁴ |

各组的跳跃计数、末态和输出帧的活性态一致。128 条轨迹的输出帧中，能量最大绝对差为 8.33 × 10⁻¹⁷ Hartree，活性面力为 1.15 × 10⁻¹⁵ Hartree/Bohr。此处是同一模型两种实现之间的差值。它不衡量模型本身对真实材料的精度。小批次的 GPU 启动和同步开销占比较高。此表没有测量多卡加速比。

查看 {download}`七组原始对照数据 <../../benchmarks/surface-hopping-rtx5090.json>`。在有可用 GPU 的节点选择一个新目录重跑，脚本会检查活性态、跳跃统计、输出帧坐标、动量、能量和布居。FOB-SH 另检查片段振幅、重叠、哈密顿矩阵和力。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run --no-sync python scripts/validate_surface_cuda.py build/check-surface-cuda
```

## cuEST 试算与 FOB-SH 衔接

在 RTX 5090 上，用 [NVIDIA cuEST](https://docs.nvidia.com/cuda/cuest/) 为中性乙烯单体 A、B 和二聚体 AB 计算高斯基组积分。计算采用限制性 Hartree–Fock 和 STO-3G。此例仅验证双精度积分、轨道投影和动力学流程，不用于确定材料参数或估算加速比。

1. GPU 上的 cuEST 计算 AO 重叠、动能和核吸引矩阵，并在 RHF 自洽迭代中计算四中心库仑矩阵 J 和交换矩阵 K。PySCF 在 CPU 上组织 SCF、对角化、收敛和写入检查点。另跑一份纯 CPU PySCF 作为对照。
2. 取 A、B 的 HOMO 或 LUMO，分别投影二聚体 Fock 和重叠矩阵，通过 Cube 的 Löwdin 正交化求转移积分。轨道整体相位可变，因此比较耦合的绝对值。另用 [cuEST 重叠导数接口](https://docs.nvidia.com/cuda/cuest/python-api/methods/overlap/index.html) 核对固定轨道系数时的投影重叠导数。此导数不包含轨道响应，也不能直接代替非绝热耦合。
3. 从两个流程各自的 `A.chk` 读出第 8 个空间轨道，使用 [FOB-SH 投影工具](fob-sh.md) 投影到 Slater 2p 轨道。B 是 A 的平移副本，两者共用投影系数以保持相位一致。投影模方为 0.98683。
4. 分别运行 CPU 和 CUDA 的空穴 FOB-SH。每个核步由 Cube 的 Slater 模型更新重叠、力和耦合。示例保留原来的演示力场和 `coupling_scale_hartree`。第 2 步的静态转移积分只用于比较，没有用于拟合这个比例常数。

### 实测结果

| 量 | CPU PySCF | PySCF + cuEST | 绝对差 |
|---|---:|---:|---:|
| AB 总能量，Hartree | −154.145197495718 | −154.145197495727 | 8.75 × 10⁻¹² |
| HOMO 转移积分绝对值，eV | 0.255238409206 | 0.255238409078 | 1.27 × 10⁻¹⁰ |
| LUMO 转移积分绝对值，eV | 0.167849981652 | 0.167849981485 | 1.67 × 10⁻¹⁰ |

每组 8 条轨迹，每条 200 步，每 5 步采样。两组的最终 B 平均空穴布居均为 0.258111，最终平均片段布居最大绝对差为 1.89 × 10⁻¹⁵。两组均有 1 次成功跳跃、2 次受挫。{download}`下载 cuEST 对照报告 <../../benchmarks/cuest-ethene-rtx5090.json>`。

### 在独立环境复现

实测使用 Python 3.12.12 和 CUDA 12.8 工具包。依赖版本见下方命令，CUDA 动态库需要可见。参见 [NVIDIA 安装说明](https://docs.nvidia.com/cuda/cuest/latest/installation.html)。在仓库根目录运行，输出目录必须尚未创建。使用 Slurm 时，请在已分配 GPU 的作业中运行最后一条命令。

```bash
uv venv --python 3.12 build/cuest-venv
uv pip install --python build/cuest-venv/bin/python \
    nvidia-cuest-cu12==0.3.0 cupy-cuda12x==13.6.0 \
    numpy==2.3.5 scipy==1.16.3 pyscf==2.12.1 h5py==3.16.0
export CUDA_PATH=/usr/local/cuda-12.8
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=src build/cuest-venv/bin/python scripts/validate_cuest.py build/cuest-check
```

输出目录中生成 `report.json`。`cpu/` 和 `cuest/` 中各有 `A.chk`、`B.chk`、`AB.chk`、投影后的 `fob-sh.json` 和 `trajectory/`。试算脚本仅支持本例的实数闭壳层 RHF 及 s、p 高斯函数。`backend = cuda` 单独运行 FOB-SH 无需安装 cuEST。`pyscf-sa-casscf` 仍仅支持 CPU。

## cuEST 与 CPU 的用时对照

在一台配有 Xeon Platinum 8457C 和 RTX 5090 的服务器上，用同一个 12 原子乙烯二聚体测试。完整转移积分计算包括 A、B、AB 三次 RHF、检查点写出和 HOMO/LUMO 投影。表中是预热后 9 组交替执行的墙钟时间中位数，单位秒。每组都重新建立计算对象，计入 GPU 同步与数据传输。计时到转移积分为止，未包含后续 FOB-SH 传播。

| 基组 | CPU 1 线程 | cuEST 1 线程 | CPU 用时 / cuEST 用时 | CPU 4 线程 | cuEST 4 线程 |
|---|---:|---:|---:|---:|---:|
| STO-3G | 0.201 | 0.368 | 0.55 | 0.129 | 0.364 |
| 6-31G | 0.446 | 0.621 | 0.72 | 0.199 | 0.626 |
| 6-311G | 0.955 | 0.928 | 1.03 | 0.332 | 0.917 |

只计 AB 单点时，单线程 6-311G 从 0.720 s 降到 0.540 s，约快 1.33 倍。加入较小的单体后，完整流程的优势缩小到约 3%。四线程 CPU 在这三组小体系中都更快。CPU PySCF 对此规模可复用内存中的双电子积分，当前 cuEST 脚本逐次构造 J/K。更大的分子、密度拟合、DFT 或 GPU4PySCF 需要各自测量。

这组计算使用无密度拟合的 RHF、能量收敛阈值 10⁻¹² Hartree。两端转移积分的绝对值相差小于 4.5 × 10⁻⁹ eV。线程数为 OpenMP 设置，BLAS 固定为 1 线程。沿用上一节环境，运行以下命令，分别在新目录保存原始采样和另外 3 次启动新进程的首次单点计时。

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src build/cuest-venv/bin/python scripts/benchmark_cuest.py build/cuest-time-omp1
OMP_NUM_THREADS=4 PYTHONPATH=src build/cuest-venv/bin/python scripts/benchmark_cuest.py build/cuest-time-omp4
```

下载原始记录，含逐次耗时、绝对耦合、能量与独立 J/K 测试。{download}`单线程 <../../benchmarks/cuest-time-omp1.json>` · {download}`四线程 <../../benchmarks/cuest-time-omp4.json>`。
