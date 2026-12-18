# XYZ → PySCF 输出 → 转移积分

量化计算与转移积分后处理是两个独立阶段。第一阶段读取任意单分子/dimer XYZ，生成各自的 PySCF 输出。第二阶段按 TOML 控制文件读取这些输出，计算转移积分，**不重新运行 SCF**。

## 1. 用独立脚本计算单体和 dimer

CPU 示例（在仓库根目录执行）：

```bash
uv sync --locked --extra quantum
uv run --locked --extra quantum python scripts/run_pyscf.py \
  examples/quantum/ethylene_a.xyz \
  examples/quantum/ethylene_b.xyz \
  examples/quantum/ethylene_ab.xyz \
  --output-dir examples/quantum/results \
  --backend cpu --basis def2-svp --xc b3lyp
```

换成自己的 `A.xyz B.xyz AB.xyz` 即可。也可只给一个 XYZ，分三次独立执行。每个文件按其 basename 生成：

- `.log`：便于阅读的 SCF 计算日志；
- `.chk`：分子、基组、完整 MO、占据、轨道能量及 cube 附加收敛/Fock 数据，供后处理读取；
- `.status.json`：本次成功/失败、设置、能量与实际计算类。

例如 `ethylene_a.xyz → ethylene_a.chk / ethylene_a.log / ethylene_a.status.json`。如果 SCF 不收敛，不保留同名旧成功 checkpoint。批量中某个任务失败时退出 1，已经完成的其他任务保留。脚本不优化、平移或旋转坐标。

`--xc hf` 使用 RHF；否则使用 RKS。辅助基、单位、线程、网格、收敛阈值等可显式设置，见 `python scripts/run_pyscf.py --help`。首版限中性闭壳层、球谐、全电子分子计算。

GPU 量化使用同一脚本：

```bash
uv sync --locked --extra quantum-cuda13
uv run --locked --extra quantum-cuda13 python scripts/run_pyscf.py \
  A.xyz B.xyz AB.xyz --output-dir qc_results \
  --backend gpu --basis def2-svp --xc b3lyp
```

请求 GPU 时调用 GPU4PySCF，不静默回退 CPU。保存的是可在 CPU 后处理的标准 PySCF checkpoint 数据。

## 2. 编写转移积分控制文件

已有完整示例 `examples/quantum/transfer.toml`。例如自己的 `transfer.toml`：

```toml
schema_version = 1

[input]
fragment_a = "qc_results/A.chk"
fragment_b = "qc_results/B.chk"
dimer = "qc_results/AB.chk"

[calculation]
methods = ["dipro"]
carriers = ["hole", "electron"]
backend = "cpu"

[output]
file = "couplings/AB.json"
```

所有相对路径以 **TOML 所在目录**为基准，和执行命令时的目录无关。后处理不需要重填 basis/functional，使用 checkpoint 中保存的基组与轨道；不允许把 SCF 参数写进 `[calculation]`。

默认 dimer 原子顺序为“全部 A 原子，然后全部 B 原子”。若 dimer 原子交错排列，明确提供完整分子的原子映射，顺序必须分别对应 A/B checkpoint 的原子顺序：

```toml
[fragments]
a_atoms = [1, 3, 5, 7, 9, 11]
b_atoms = [2, 4, 6, 8, 10, 12]
```

编号从 **1** 开始，也可写 `a_atoms = "1-6"`。必须覆盖整个 dimer，不能只列用于筛选平面距离的共轭原子。A/B 必须保留它们在 AB 中的实际坐标和基组；单体单独优化、重新居中或旋转后，不能直接用来投影。

默认空穴选择 HOMO 附近、电子选择 LUMO 附近 0.01 eV 内的完整近简并子空间。可用 `[calculation] degeneracy_tolerance_ev` 调整，也可在知道轨道含义时明确指定 **从 1 开始**的 MO 编号：

```toml
[orbitals.hole]
a = [8]
b = [8]

[orbitals.electron]
a = [9]
b = [9]
```

上述 8/9 是乙烯示例，不是所有分子的 HOMO/LUMO 编号。程序检查占据分区，多轨道输出耦合矩阵，不自动压成单个速率参数。JSON 中的 `orbital_indices_*` 使用 Python 从 0 开始的编号，控制文件元数据明确记录两者约定。

## 3. 独立运行后处理

对于已提取的 Cube HDF5，设置 `$two-mol` 的 `use-qmmm = true` 可直接使用归档内每对的冻结 MM 点电荷。A、B 和 AB 采用同一 dimer 坐标系和同一外电场，三次 SCF 均使用该段的计算参数。每个 dimer 写出自己的三份检查点。固定几何的 DIPRO 使用电子 Fock 矩阵；经典 LJ 项不进入耦合矩阵。多卡按 dimer 分配任务，单对内三个 SCF 顺序执行。

```bash
# 只检查路径和设置，不读取矩阵，不运行量化或探测 GPU
uv run --locked python scripts/calculate_transfer.py examples/quantum/transfer.toml --check

# 读取 A/B/AB checkpoint，计算转移积分
uv run --locked --extra quantum python scripts/calculate_transfer.py examples/quantum/transfer.toml

# 等价的安装命令
uv run --locked --extra quantum cube-transfer examples/quantum/transfer.toml
```

示例输出 `examples/quantum/results/transfer.json`。结果包括空穴/电子耦合的 eV/meV、原始和正交化 Hamiltonian、片段重叠、源文件 SHA256、收敛状态来源，以及 `scf_executed=false`。

后处理设置 `backend="gpu"` 并用 `--extra quantum-cuda13` 运行时，用 CuPy 加速投影和正交化；读取 checkpoint、从完整 MO 恢复特征算符、AO 重叠/偶极积分在 CPU。量化 SCF 是否使用 GPU，由**第一阶段**的 `--backend` 决定，两阶段可以分别选择后端。

## 已有 PySCF 脚本如何保存结果

在你自己的脚本中，在计算结束后加入：

```python
from cube.quantum.checkpoints import save_transfer_checkpoint

mf.kernel()
save_transfer_checkpoint(mf, "A.chk")
```

函数会保存完整轨道、收敛标记和独立 Fock 矩阵。真空计算也支持 GPU4PySCF。使用 CPU PySCF 的有限固定点电荷嵌入时，还会保存环境位点及电荷。导出要求 SCF 已收敛，隐式溶剂模型不在支持范围内。

普通 `.out/.log` 一般缺少完整轨道矩阵，不能代替 `.chk`。原生 PySCF 可通过 `mf.chkfile="A.chk"` 保存标准检查点，但[标准字段](https://pyscf.org/_modules/pyscf/scf/chkfile.html)不含收敛标记。对这种已有文件，须先确认其 SCF 日志收敛，再在控制文件中明确写 `assume_converged=true`。程序会记录 `user_assumed_from_external_log`，不会把这个假设当成独立验证；显式未收敛标记不能被该选项绕过。标准 checkpoint 未保存 functional 等信息时，结果会标明模型一致性无法从文件元数据确认，用户应保证三份文件使用一致方法。

输出模板保存的 Fock 矩阵直接用于 DIPRO，同时用完整 MO 展开作一致性核对。对仅有标准字段的原生 checkpoint，从完整、S 正交的 dimer MO 恢复 `F = S C diag(epsilon) C.T S`，再执行 DIPRO。截断虚轨道、破坏的 MO、坐标/基组不对应等都会被拒绝。恢复恒等式本身不是独立 SCF 收敛测试，结果明确区分保存 Fock 与恢复特征算符两种来源。

检查点入口支持 `dipro`、`et_fmo`、`fo_dft`、`esid`、`orbital_gmh`、`orbital_fcd`、`moo` 及 POD 系列。ESID 须明确 `assume_equivalent=true`。FO-DFT 用正交化的单体占据空间新建一次算符，标准检查点需另给 `fo_xc`。`frozen_density` 使用独立 XYZ 入口。分子检查点流程针对中性闭壳层 QM 区，外部点电荷须在量化阶段显式给定。参见[转移积分方法和输入示例](site/transfer-methods.md)。

## 验证

[两阶段 CPU 实测报告](../runs/transfer_control_2026-11-07/README.md)与[RTX 5090 两阶段交叉验证报告](../runs/transfer_control_gpu_2026-11-07/README.md)包含实际输出和拒绝用例。GPU SCF、CPU/GPU checkpoint 交叉读取、GPU 投影、交错原子映射及非收敛失败路径均已实测。可复现命令：

```bash
uv run --locked --extra quantum python scripts/validate_transfer_control.py \
  --output build/transfer-control-validation
# 在有可用 GPU 的机器验证两阶段后端交叉组合：
uv run --locked --extra quantum-cuda13 python scripts/validate_transfer_control.py \
  --output build/transfer-control-gpu-validation --gpu
```

## 有净电荷的有限环境

给三个 XYZ 保留同一坐标系，通过同一份四列点电荷文件将外场同时加入 A、B 和 AB。每行格式为 `x y z q`，前三列固定为 Å，电荷单位为 e。环境总电荷可非零，中性闭壳层 QM 区的电荷仍设为零。由标准输出脚本生成的嵌入式检查点保存完整点电荷表和嵌入后的 Fock。后处理会检查三者处于相同的场中，并允许点电荷行重排。

```bash
d=examples/quantum/charged-environment
uv run --extra quantum python scripts/run_pyscf.py \
  "$d/A.xyz" "$d/B.xyz" "$d/AB.xyz" --mm-charges "$d/Na.pc" \
  --xc b3lyp --basis "6-31g(d)" --auxbasis none --conv-tol 1e-13 \
  --output-dir build/charged-benzene/qc
uv run --extra quantum cube-transfer "$d/transfer.toml"
```

这里的点电荷检查点生成使用 CPU PySCF，`--auxbasis none` 使用常规积分。单靠普通 PySCF 检查点难以追溯外加电荷；需要具备共同环境验证的控制文件流程时，应使用上述导出接口。苯环例子显式指定两个占据前线轨道和两个空前线轨道，结果包含两组完整耦合矩阵及其奇异值。独立脚本还可以用全电子 Na 和总电荷 +1 的复合体对照同一组环上轨道。[算例与数值](../examples/quantum/charged-environment/README.md) · [中文 PDF 教程](tutorials/benzene-na-transfer-zh.pdf)
