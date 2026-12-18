# 转移积分的计算与方法选择

要从一帧 MD 的二聚体得到空穴和电子耦合，先确定手里有哪些数据。工作流默认用 `DIPRO`。每次只选择一种转移积分方法。比较不同方法时，可以分别读取相同的检查点，并使用不同输出路径。

| 已有数据 | 可选方法 | 如何运行 |
|---|---|---|
| 两个单体和二聚体的几何，或三份 PySCF 检查点 | ET-FMO、DIPRO、FO-DFT、ESD、orbital_gmh、orbital_fcd、MOO | `$two-mol` 或 `cube-transfer` |
| 一个二聚体及片段原子编号 | POD、POD2、POD2L、POD2GS | `$two-mol`、`$two-fragment` 或仅含 AB 检查点的 TOML |
| 两个绝热态的能量和跃迁性质 | GMH、FCD | 读取方法专用 JSON |
| 两个电荷局域态的定义或数据 | CDFT、ALMO、MSDFT2 | JSON 中给出几何和态参数，或导入相应矩阵 |
| 参数矩阵或外部计算结果 | INDO/S、ZINDO/S、SCC-DFTB、FO-DFTB、DFTB1、DFTB3 | JSON 中给出矩阵或引用外部文件 |
| 标定常数和轨道信息 | MOO、AOM | JSON 中给出重叠或局域 π 轨道模型 |

## 从二聚体开始

在仓库根目录准备 Python 环境。示例先用 PySCF 计算乙烯二聚体的 ET-FMO 耦合。`cube-transfer` 读取前一步的检查点，独立计算 FO-DFT。

```bash
uv sync --locked --extra quantum --extra workflow
uv run --no-sync cube examples/quantum/methods/input --resume
uv run --no-sync cube-transfer examples/quantum/methods/postprocess.toml
```

{download}`工作流 input <../../examples/quantum/methods/input>` 和 {download}`检查点配置 postprocess.toml <../../examples/quantum/methods/postprocess.toml>` 中的相对路径以各自控制文件所在目录为准。用于自己的 MD 帧时，可按下例替换几何归档路径。

```text
$two-mol
do = 1
input = mol/step20/geometry.h5
qc-engine = pyscf
method = b3lyp
basis-set = 6-311G(d)
transfer-integrals-method = ET-FMO
carriers = hole,electron
$end
```

方法名不区分大小写。**每次只用一种方法，可以同时计算空穴和电子。** 工作流中 `transfer-integrals-method` 填一个名字，TOML 沿用单元素数组，例如 `methods = ["ET-FMO"]`。直接调用 `cube-transfer` 只传一次 `--method`。使用逗号列举多种方法会在计算前报错。逐对 `transfer.json` 中的 `results.hole.methods` 和 `results.electron.methods` 各自只含一个方法，键采用小写和下划线，例如 `et_fmo`。`VH_meV` 和 `VL_meV` 分别为空穴和电子耦合，单位 meV。仅有模值的方法填模值。一个通道包含多轨道矩阵时，标量列留空，应检查轨道选择，不能把空值填成零。计算速率通常用 $|V|^2$，相干传播还需要跨帧跟踪轨道和相位。

### ET-FMO、DIPRO 和能级劈裂

按 [HAB79 的 ET-FMO 定义](https://doi.org/10.1063/5.0076010)，用单体的局域前线轨道投影收敛二聚体算符。输入也接受 `EF-FMO`，统一输出为 `et_fmo`。对于归一化的两个实轨道，记未正交化的位点能为 $e_A,e_B$，非对角矩阵元为 $h$，重叠为 $s$。对称正交化给出

$$
V=\frac{h-s(e_A+e_B)/2}{1-s^2},\qquad
e'_{A,B}=\frac{(e_A+e_B)/2-sh}{1-s^2}
\ \pm\ \frac{e_A-e_B}{2\sqrt{1-s^2}}.
$$

- `ET-FMO` 对每个轨道对分别做上述修正。`pair_overlap`、`raw_hamiltonian_ev`、`site_a_ev`、`site_b_ev` 和 `coupling_ev` 可用于逐项复核。各对局域位点能会随邻居和外场变化。
- [DIPRO](https://doi.org/10.1039/C002337J) 对整个选定轨道空间做 Löwdin 正交化。每侧各取一个轨道时，两种方法应相同。选入简并或近简并轨道时，两种正交化的结果可能不同。
- `ESD` 对应输出 `esid`。正交两态满足 $\Delta E^2=(e'_A-e'_B)^2+4V^2$。只有等价位点才可用 $|V|=\Delta E/2$。须明确设置 `assume-equivalent = true`，并通过位点能和子空间检查。检查失败时查看 `not_applicable`，请勿把半能隙直接用于不等价位点。[Valeev 等](https://doi.org/10.1021/ja061827h) 指出了环境极化对位点能和参数迁移性的影响。
- `orbital_gmh` 和 `orbital_fcd` 从前线轨道构造单电子近似。涉及真实绝热多电子态时使用下文的 `GMH` 或 `FCD`。

### FO-DFT 与 POD

Cube 的 [FO-DFT](https://doi.org/10.1063/1.4940920) 采用中性闭壳层 $H^{2n}@DA$ 变体。将两个单体的所有占据轨道放进 AB 基组得到 $C_o$，用 $P=2C_o(C_o^\mathsf{T}S C_o)^{-1}C_o^\mathsf{T}$ 构造一次新的 Fock 或 KS 算符，再投影片段轨道。独立 XYZ 接口的 `frozen_density` 则直接叠加两份密度。前者包含占据空间的重叠修正，两者数值可以不同。检查点没有 Cube 泛函标记时须在 TOML 的 `[calculation]` 填写 `fo_xc`，并核对 `fo_grid_level` 和 `fo_auxbasis`。重建算符需要 PySCF 和积分，不能只读成键、反键两个轨道能量。

`POD` 先对全部 AO 作 Löwdin 正交化，再按片段对角化。`POD2L` 在原始 AO 分块中解广义本征问题，再逐对作 Löwdin 修正。`POD2` 为兼容既有输入沿用 `POD2L` 的结果，未修正矩阵元保存在 `raw_hamiltonian_hartree`。`POD2GS` 保留 A 并正交化 B，交换不等价片段可能改变耦合。`POS2GS` 也会解析为 `POD2GS`。仅有 AB 检查点时，在 TOML 的 `[fragments]` 中用 `a_atoms`、`b_atoms` 指定从 1 开始的原子编号。参见 {download}`POD 公式和配置 <../research/pod-variants.md>`。

## 用方法专用数据计算

```bash
uv run --no-sync cube-transfer examples/quantum/methods/states.toml
uv run --no-sync cube examples/quantum/methods/input-aom --resume
```

第一条命令使用 {download}`states.toml <../../examples/quantum/methods/states.toml>` 和 {download}`states.json <../../examples/quantum/methods/states.json>`，在 H₂⁺ 上计算 MSDFT2。改用 CDFT 或 ALMO 时，将配置中的方法和输出路径一起改掉，JSON 可保留多个备选数据对象。第二条命令用 {download}`input-aom <../../examples/quantum/methods/input-aom>` 处理乙烯二聚体。这条数据路径使用 CPU，与检查点路径分开运行。

- 单独处理一对时，在 TOML 的 `[input]` 指定 `data = "states.json"`。JSON 外层为 `hole` 或 `electron`，下一级为方法名。`*_file` 路径相对于 JSON。`--check` 只核对控制项和文件路径，数值检查在计算阶段执行。
- 批处理时，在 `$two-mol` 设置 `method-data-dir = pairs`，使用 `qc-engine = pyscf`、`gpu-count = 0` 和 `use-qmmm = false`。第 0 帧的 `1_2` 对读取 `pairs/frame0000/1_2.json`，无帧号时用 `pairs/dataset/`。含坐标的输入须按 A 在前、B 在后的顺序匹配实际周期镜像。对外部矩阵，需自行核对几何、AO 顺序和计算方法。改变输入后不能用 `--resume` 复用原结果。

### 电荷局域态与半经验方法

| 方法 | 需提供的数据和限制 |
|---|---|
| GMH、FCD | 两个绝热态的能量，以及包含跃迁项的偶极或片段电荷差矩阵。普通基态检查点缺少这些信息。 |
| CDFT | CPU PySCF 孤立体系支持一项 Mulliken 电子布居差约束，分别求两个态后做 CDFT-CI。也可输入外部约束态的重叠、能量与约束矩阵元。 |
| ALMO、MSDFT2 | 指定片段和两态的自旋占据。用 CPU PySCF 优化孤立体系的局域轨道，再分别按 ALMO(MSDFT) 或 MSDFT2 求耦合。 |
| INDO/S、ZINDO/S | 输入对应参数化的单、双中心积分等矩阵或已收敛的 Fock 算符。限实数闭壳层。 |
| FO-DFTB | 在 `electronic_model` 指明 `dftb1`、`scc_dftb` 或 `dftb3`。HAB79 采用一阶模型与 MIO 参数。 |
| SCC-DFTB、DFTB3 | 从给定的参数矩阵做电荷自洽，或导入同一模型的收敛结果。Cube 未内置参数库，无法仅凭 XYZ 生成 Slater–Koster 矩阵。 |

字段和单位见 {download}`双态方法输入示例 <../research/diabatic.md>` 和 {download}`半经验方法输入示例 <../research/semiempirical.md>`。DFTB+ 与 ORCA 文件读取目前只用合成数据测试。

### MOO 和 AOM

两者都需要**标定** $V=kS_{AB}$ 中带符号的比例常数 $k$，单位 eV。空穴、电子分别拟合，先统一参考轨道的相位约定。不要直接把示例参数用于新材料。

- [MOO](https://pmc.ncbi.nlm.nih.gov/articles/PMC3210523/) 取分子轨道重叠。在 `$two-mol` 中设置 `moo-scale-hole-ev` 和所需的 `moo-scale-electron-ev`，或在 TOML 中给 `moo_scale_ev = {hole = 1.0, electron = 1.0}`。独立 JSON 也支持直接给 `overlap` 和 `scale_ev`。
- [AOM](https://doi.org/10.1063/1.4960144) 使用局域 Slater 2p 轨道和共同的 `zeta_bohr_inv`，对片段轨道归一化后求重叠。{download}`AOM 数据示例 <../../examples/quantum/methods/pairs/frame0000/1_2.json>` 的 `pi_a` 和 `pi_b` 每一行依次给出中心原子、两个确定局域平面的锚点和轨道系数。使用整个 AB 的原子编号，从 1 开始。交换两个锚点会翻转局域法向。

## 乙烯算例的数值核验

乙烯二聚体采用示例几何、B3LYP/6-311G(d)、def2-universal-jkfit 密度拟合和 2 级网格。下表为绝对值，单位 meV。此处用于检验代码路径，几何和数值均来自 Cube 算例。

| 方法 | 空穴 | 电子 |
|---|---:|---:|
| ET-FMO、DIPRO | 355.365 | 406.967 |
| FO-DFT | 351.700 | 405.867 |
| ESD | 354.812 | 395.333 |
| POD | 340.199 | 355.511 |
| POD2、POD2L | 356.032 | 411.210 |
| POD2GS | 355.354 | 410.063 |

{download}`下载完整对照 CSV <../../benchmarks/ethene-transfer-methods.csv>`。带符号列沿用算例的轨道相位。可在 `build/transfer-demo/et-fmo/1_2/transfer.json` 检查 ET-FMO 的中间量，在 `build/transfer-demo/fo-dft.json` 查看 FO-DFT。表中数值来自各方法的独立结果。

## HAB79 子集实测

[HAB79 论文](https://doi.org/10.1063/5.0076010) 包括 79 种分子、921 个二聚体构型。[补充材料说明](https://discovery.ucl.ac.uk/id/eprint/10139569/1/5.0076010.pdf#page=22) 指出 XYZ 和逐构型 JSON 位于附件。此次未能下载该附件。从[作者公开的 TTF 单体](https://raw.githubusercontent.com/oziogos/pyAOMlite/main/single_molecules/TTF.xyz)出发，按论文的质量加权惯性主轴法沿平面法向平移，重建 3.5、4.0、4.5、5.0 Å 四个完全正对的四硫富瓦烯二聚体。只测试空穴。

共有 61 条方法、电子结构模型和距离的组合。**只有 4.0 Å 构型能直接对照论文表 II**。其他距离用于检查衰减，缺少参考时 CSV 留空。没有用缺失值计算全库统计量。

![重建 TTF 正对二聚体的空穴耦合与距离扫描](_static/hab79-ttf.png)

{download}`下载全部 61 条结果 <../../benchmarks/hab79-ttf.csv>`。右图纵轴为对数刻度。表中偏差按 $(|V_{\mathrm{Cube}}|-|V_{\mathrm{ref}}|)/|V_{\mathrm{ref}}|$ 计算。参考为[表 II 的 NEVPT2(3,2)/aug-cc-pVDZ](https://publikationen.bibliothek.kit.edu/1000141882/140722409#page=6)，空穴耦合 249.2 meV。

| 4.0 Å 的计算 | 未缩放绝对值，meV | 相对偏差 |
|---|---:|---:|
| B3LYP/6-311G(d) · ET-FMO、DIPRO | 212.73 | −14.63% |
| B3LYP/6-311G(d) · FO-DFT | 210.02 | −15.72% |
| B3LYP/6-311G(d) · ESD、轨道 GMH、轨道 FCD | 214.95 | −13.75% |
| B3LYP/6-311G(d) · POD | 209.80 | −15.81% |
| B3LYP/6-311G(d) · POD2、POD2L | 201.10 | −19.30% |
| B3LYP/6-311G(d) · POD2GS | 200.79 | −19.43% |
| PBE/GTH-DZVP · POD | 195.31 | −21.63% |
| CASCI(3,2) · GMH、FCD | 287.77 | +15.48% |
| MIO · FO-DFTB 一阶 | 84.76 | −65.99% |
| MIO · SCC-DFTB | 85.31 | −65.77% |
| 3ob · DFTB3 | 77.81 | −68.77% |

### 论文的全库统计与本次单点

[表 V](https://publikationen.bibliothek.kit.edu/1000141882/140722409#page=10) 的平均相对绝对误差（MRUE）来自论文。最后一列是使用论文因子乘以本次 4.0 Å 原始值，未对 TTF 重新拟合。

| 论文路线 | 文献全库 MRUE 原始 → 缩放 | 论文因子 | Cube 单点缩放后，meV |
|---|---:|---:|---:|
| PBE/POD | 29.8% → 17.9% | 1.282 | 250.39 |
| B3LYP/ET-FMO | 28.2% → 28.2% | 1.017 | 216.35 |
| MIO/FO-DFTB | 52.4% → 40.1% | 1.600 | 135.61 |

PBE/POD 缩放后在此点高约 0.48%。一个高对称构型无法判断模型对滑移、旋转或不同分子是否准确。对称性也解释了 ESD 与两个轨道双态模型得到相同的绝对值。对于每侧只有一个前线轨道的 ET-FMO 和 DIPRO，等价来自正交化公式。

### 电子结构与限制

- 中性单点使用 PySCF 2.15.0、def2-universal-jkfit 密度拟合、1 级网格、SCF 能量阈值 10⁻⁹ Hartree。PBE 采用 gth-dzvp 和 gth-pbe 赝势，B3LYP 采用全电子 6-311G(d)。PySCF 与论文的 CP2K、NWChem 在积分和数值设置上有差异。因为 B 是 A 的纯平移，单体轨道复用前核对两个重叠块。每次只投影一种方法。
- 本表用完整轨道重建 $F=SC\varepsilon C^\mathsf{T}S$，FO-DFT 则用片段占据空间新建一次算符。4 Å 时另用最终密度直接重建 PBE 的 Fock 矩阵，POD 为 195.309595 meV，与轨道重建相差 0.000602 meV。{download}`独立复核数据 <../../benchmarks/ttf-4A-pod.json>`。
- GMH 和 FCD 采用带一个正电荷的二聚体，在中性 PBE 轨道上做两根双重态 CASCI(3,2)，使用永久及跃迁偶极和 Mulliken 片段电荷差。两态能隙 0.575541 eV。未做论文的态平均轨道优化和 NEVPT2 校正，因此单列为 CASCI。
- SCINE Sparrow 5.2.0 输出实数轨道和重叠，Cube 从完整轨道重建算符并求耦合。FO-DFTB 采用 DFTB0 与 mio-1-1，另以 DFTB2 和 DFTB3 分别检验电荷自洽模型。SCC 与三阶模型的 SCF 在 Sparrow 执行。仅一阶 MIO 路线对应论文表 V 的 DFTB 栏。
- 本次未测试 CDFT、ALMO、MSDFT2、INDO/S、ZINDO/S。没有为 TTF 提供独立标定的 MOO、AOM 参数。当前 AOM 的统一 2p 模型也不包含硫的 3p 轨道。未将这些方法列入数值比较。

### 复算

将上方作者坐标存为 `TTF.xyz`。在仓库根目录执行下面的独立命令，输入相同的中性 SCF 会复用缓存。切换方法时改用新输出路径。

```bash
uv run --no-sync python scripts/hab79_pyscf.py TTF.xyz POD --xc pbe --distance 4.0 --cache build/ttf-cache --output build/ttf-pod.json
uv run --no-sync python scripts/hab79_pyscf.py TTF.xyz ET-FMO --xc b3lyp --distance 4.0 --cache build/ttf-cache --output build/ttf-et.json
```

{download}`单点计算和投影脚本 <../../scripts/hab79_pyscf.py>` 与 {download}`构型生成和独立 POD 校验 <../../scripts/validate_hab79_ttf.py>` 放在同一目录。用 PBE 结果中的二聚体检查点计算双态性质，再用 `cube-transfer` 分开指定 GMH 或 FCD。{download}`生成两态性质的脚本 <../../scripts/hab79_states.py>`。

```bash
key=$(uv run --no-sync python -c 'import json; print(json.load(open("build/ttf-pod.json"))["scf"]["dimer"]["sha256"])')
chk=$(sha256sum build/ttf-cache/*.chk | awk -v h="$key" '$1 == h {print $2}')
uv run --no-sync python scripts/hab79_states.py "$chk" build/ttf-states.json
```

{download}`DFTB 复算脚本 <../../scripts/hab79_dftb.py>` 另用独立 Python 3.11 环境。位置参数每次填 `FO-DFTB`、`SCC-DFTB` 或 `DFTB3` 中的一种。

```bash
uv venv --python 3.11 build/sparrow
uv pip install --python build/sparrow/bin/python scine-sparrow==5.2.0 scine-utilities==10.1.0 numpy==1.26.4 setuptools
PYTHONPATH=src build/sparrow/bin/python scripts/hab79_dftb.py FO-DFTB --ttf TTF.xyz --output build/fo-dftb.csv
```

还可把 `--ttf TTF.xyz` 换成 `--index index.csv`。索引表列名为 `id,xyz,carrier,reference_meV`，路径相对于索引表。XYZ 须按两个等长同种分子的顺序排列。通道填 `hole` 或 `electron`。脚本逐对记录失败和参考值缺失情况。
