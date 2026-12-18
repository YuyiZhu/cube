# 截取片段对并计算 POD2 转移积分

下文以默认的 POD2 为例。可改用 POD、POD2L 或 POD2GS，每次选择一种，例如 `transfer-integrals-method = POD2GS`。参见[转移积分方法选择](transfer-methods.md)。

当一条聚合物链由多个输运位点组成时，`$two-fragment` 可以分别给出同链和跨链位点间的电子或空穴耦合。每个接触对使用同一 MD 帧的两个片段和补齐的端基，做一次中性闭壳层真空单点。输出的片段 ID 可追溯到母链和周期镜像。Cube 的分子级 KMC 使用分子位点，片段耦合表供单独分析。

## 输入与位点选择

用 `$get_dimers_monomers_fragments` 和按分子类型定义的 `core.txt` 生成 v2 HDF5 归档。各帧的 `neighbors/two_fragment` 已按 `fragments_cutoff` 选出接触对，`neighbors/one_fragment` 给出每个片段的母分子和分子内原子号。这里直接读取归档中的配对和晶胞平移。[片段归档格式](get-dimers-monomers.md)

已有归档时，把以下内容保存为 `input`，运行 `cube input`。要与载流子流程一起运行，在主段 `$charge-carrier` 中设置 `do = 1` 和 `two-fragment = 1`，片段段中省略 `do` 即可。若同一次运行已安排片段提取，也可省略此段的 `input`。

```ini
$two-fragment
do = 1
input = ./mol/step20/geometry.h5
pair-scope = all
transfer-integrals-method = POD2
carriers = electron
qc-engine = gpu-pyscf
method = b3lyp
basis-set = 6-31G(d,p)
gpu-count = 2
threads = 4
cpu-cores = 8
output = results/two-fragment
$end
```

| 选项 | 行为 |
|---|---|
| `pair-scope = all` | 使用归档的全部片段接触对。|
| `intra-chain` | 两端属于同一分子的同一周期副本。两端可以直接成键，也可以仅在空间上接近。|
| `inter-chain` | 不同分子之间或同一分子的不同周期副本之间的接触。|
| `fragment-pairs` | 可选，按逗号列出对 ID。每个选中帧的相应类别均须含这些对。例 `f1_f3_img_0_0_-1` 取片段 1 和沿 −c 平移一个周期的片段 3。编号为全局片段 ID。|
| `cap-bond-angstrom` | 可选，显式给新 X–H 指定统一键长，单位 Å。默认取 PySCF 中 X 与 H 的共价半径之和。|
| `carriers` | `electron` 选择局域未占据前沿轨道，`hole` 选择局域占据前沿轨道，默认两者。|
| 计算资源 | `gpu-count` 个独立进程各使用一张 GPU 处理不同的配对，每进程用 `threads` 个 CPU 线程。CPU 版本用 `qc-engine = pyscf` 与 `gpu-count = 0`。|

## 截断一条共价链时如何封氢

1. 按归档的分子内原子号选出 A、B。将 B 的坐标加上归档的晶胞平移向量。每个原子以其归档编号和周期镜像共同标识。
2. 保留 A∪B 内所有原子及其连接。A 和 B 直接成键时保留这条键。片段文件省略的、直接连到所选原子的原有氢使用 MD 坐标。若拓扑中两个分别连到重原子的氢之间另有刚性距离约束，封端时忽略这条 H–H 边。
3. 从所选重原子指向外部重原子的每条断键用一个氢封端，沿原键方向放置。新增氢归入其锚原子所属的 POD2 片段。几何采用固定坐标。若同链片段之间隔着未选的桥，截取模型只描述这个截取体系的耦合。要描述桥介导的耦合，应重新定义保留桥的量化区域。
4. 每帧先按顺序检查入选配对。重叠选区、缺失必要连接、封端后总电子数为奇数等情况会报出帧号和对 ID，并在该帧第一次 SCF 前停止。若片段之间没有直接键，还会检查各自中性封端片段是否为奇电子。已完成帧的量化文件保留。

归档记录原子连接，缺少化学键级。定义边界时应从化学结构确认切口为单键，并保留完整的芳香环和所需共轭区。偶数电子仅满足闭壳层计算的必要条件。VOTCA XTP 还描述了端氢约束优化和可选桥段，Cube 此处采用沿断键放氢的固定几何模型。[VOTCA XTP 的封端和 POD2](https://www.votca.org/xtp/transport_theory.html)

## 一次片段对单点如何给出耦合

先对封端后的 AB 做自洽计算。从收敛的 Fock 或 Kohn–Sham 矩阵 $F$ 和重叠矩阵 $S$，在每个片段 $X$ 的原子轨道子空间解 $F_{XX}c_X= S_{XX}c_X\epsilon_X$。对选定的一对实轨道，令 $h=c_A^T F_{AB}c_B$，$s=c_A^T S_{AB}c_B$。逐对对称正交化后，

$$
J=\frac{h-\tfrac12(\epsilon_A+\epsilon_B)s}{1-s^2}.
$$

链内直接成键时，两个投影子空间共享同一次 AB 计算的电子密度。前沿轨道沿用 Cube POD2 的中性参考占据约定，局域占据轨道数取 $\lceil Z_X/2\rceil$，$Z_X$ 为该子空间原子核电荷之和。它是选择轨道的规则，并不测量片段电荷。近简并时，结果保留全部入选轨道组合的耦合矩阵。跨帧比较带符号的耦合还需一致的轨道相位。[Ghan 等的 POD 耦合研究](https://doi.org/10.1021/acs.jctc.0c00887) · [VOTCA XTP 输运理论](https://www.votca.org/xtp/transport_theory.html)

## 运行算例与读取结果

仓库自带两条丁二烯的两帧算例，使用 HF/STO-3G 验证连接关系、镜像和投影。由仓库根目录执行：

```bash
uv sync --locked --extra workflow
uv run --no-sync python examples/two-fragment/make_example.py
uv run --no-sync cube examples/two-fragment/input
```

每帧处理一对链内直接成键片段 `f1_f2`（整条丁二烯），以及一对跨周期的链间片段 `f1_f3_img_0_0_-1`（每端各新建一个封端氢）。结果在 `examples/two-fragment/results/frame0000` 和 `frame0001`。

| 文件 | 内容 |
|---|---|
| `fragment_transfer_integrals.csv` | 每对一行，列出帧、全局片段号、分子内片段号、母分子、镜像、链内标记、两端直接键数和归档最近距离（Å）。`VH_meV`、`VL_meV` 分别是空穴、电子的标量耦合；未请求或没有唯一标量的通道留空。|
| `<对 ID>/capped.xyz` | 实际送入 SCF 的笛卡尔坐标（Å），先排列 A 及其端氢，再排列 B 及其端氢。|
| `<对 ID>/ab.chk` 与 `transfer.json` | AB 检查点与完整 POD2 结果。`control.fragment_pair.qm_atom_map` 列出每个 QM 原子对应的片段、原子角色与母分子内编号。新氢记录原锚点与被替代的外部原子；`direct_bonds_local_one_based` 列出 A–B 直接共价键。`results.<通道>.methods.pod2` 保存轨道号、重叠与耦合矩阵。|
| `request.json` | 每帧的输入、选对、几何和参数指纹。中断后运行 `cube input --resume` 可复用匹配且通过完整性核对的检查点。改变片段定义或量化参数时请使用新的输出目录。|

几何和输出由 `src/cube/workflow/fragment_pairs.py` 组织，资源分配与单点调用位于 `src/cube/workflow/molecular_jobs.py`，投影在 `src/cube/quantum/pod2.py`。回归测试在 `tests/test_two_fragment.py`。
