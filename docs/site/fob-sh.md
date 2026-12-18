# FOB-SH 片段轨道表面跳跃

空穴起初局域在分子 A 上。分子振动或相对滑动时，它的波函数如何扩展到分子 B？Cube 的 `fob-sh` 模型用**每个分子一个随原子移动的轨道**表示一个空穴或额外电子，在每个核步重算轨道重叠、转移积分、力和非绝热耦合。核在当前活性绝热面上运动，电子保留多个态的振幅。

本页给出可重复的乙烯二聚体算例。有限分子簇可用 CPU 或 [CUDA 批量推进轨迹](surface-cuda.md)，输入为一帧完整几何及参数化模型。算例中的力场与耦合参数仅用于演示。动力学会推进全部原子，无法直接把现成的 MD 轨迹或静态转移积分 CSV 当作 FOB-SH 输入。

## 先运行乙烯二聚体

在 Cube 仓库根目录执行。已有包含 NumPy 的环境时可以省略第一条命令。

```bash
uv sync --locked --extra dynamics
uv run --no-sync cube examples/surface-hopping/fob-sh.input --check
uv run --no-sync cube examples/surface-hopping/fob-sh.input
uv run --no-sync cube examples/surface-hopping/fob-sh.input --resume
```

`--check` 核验输入和依赖关系，不执行轨迹。`--resume` 复用校验通过的完整作业。改参数或代码后请使用新输出目录。独立运行时也可以直接指定 TOML 和输出路径。

```bash
uv run --no-sync cube-surface-hopping examples/surface-hopping/fob-sh.toml --output build/fob-independent
```

![乙烯二聚体的片段布居及参与数随时间演化。误差棒为八条轨迹平均值的标准误。](_static/fob-sh-ethene.png)

图中起点为 A 的局域空穴。经过 9.676 fs，B 的平均空穴布居约为 0.258，标准误约为 0.059，平均参与数约为 1.587。布居可以随电子相干演化连续变化，图中的曲线与离散的绝热面跳跃次数描述不同的量。

## 四个输入文件

| 文件 | 用途 |
|---|---|
| {download}`fob-sh.input <../../examples/surface-hopping/fob-sh.input>` | 开启 `$surface-hopping` 和 `$surface-hopping-dynamics`。外层输出目录优先 |
| {download}`fob-sh.toml <../../examples/surface-hopping/fob-sh.toml>` | 初态、动量分布、积分和采样 |
| {download}`fob-sh.json <../../examples/surface-hopping/fob-sh.json>` | 片段轨道、质量、中性及带电态力场 |
| {download}`ethene-dimer.xyz <../../examples/surface-hopping/ethene-dimer.xyz>` | 单帧全原子坐标，单位 Å。文件第一项是原子数，第二行是注释 |

路径相对于各自引用它的文件。复制整个算例时保留这四个文件的相对位置。XYZ 需要提前拼回跨周期边界的完整分子，并平移邻居到所需镜像。

```{literalinclude} ../../examples/surface-hopping/fob-sh.input
:language: text
:caption: 总控制文件。只使用这一条工作流。
```

```{literalinclude} ../../examples/surface-hopping/fob-sh.toml
:language: toml
:caption: 动力学设置
```

- `fragment-site = "A"` 令初始波函数局域在正交化后的 A 轨道上，按各绝热态的投影概率抽取初始活性面。也可以改为从 0 起算的 `active-state`，直接制备一个绝热态。两者都省略时使用第 0 面。
- `temperature-k` 为每条轨迹独立抽取 Maxwell 动量并去除质心平动。所有轨迹共用一帧起始坐标，不施加恒温器。也可以删除此项，写入 `momenta` 数组，按 XYZ 顺序列出 $3N$ 个原子单位动量。若使用 MD 速度，先转为 Bohr/原子时间，再乘以电子质量为单位的原子质量。
- `dt-au` 为核步长，1 原子时间约为 0.02418884 fs。`electronic-substeps` 是每个核步的电子子步数。`output-stride` 控制采样间隔，内部仍逐步算力与跳跃。`decoherence` 可取 `none` 或 `edc`。后者使用能隙退相干修正，常数 `edc-constant-hartree` 默认 0.1。
- `seed` 决定各轨迹的随机流。比较步长时保持总时间不变。每步都会抽取跳跃随机数，改变核步长后即使沿用种子也可能得到不同的跳跃历史。

### 原子编号与模型参数

```{literalinclude} ../../examples/surface-hopping/fob-sh.json
:language: json
:caption: 一个空穴、两个片段、十二个原子
```

所有原子编号是**整个 XYZ 文件中从 1 开始的原子行序号**。`atoms` 必须恰好覆盖全部原子一次。片段在 JSON 中的顺序对应输出 `site_ids`。质量 `masses_u` 按原子排列，单位 u。

| 字段 | 物理意义及单位 |
|---|---|
| `carrier` | `hole` 表示阳离子空穴，`electron` 表示阴离子额外电子。切换通道需要换用相应的轨道、能量和力场参数 |
| `pi` | 每行 `[中心原子, 锚点一, 锚点二, 有符号系数]`。三原子同属一个片段，中心不能重复 |
| `zeta_bohr_inv` | 所有 Slater 2p 轨道共用的正指数 $\zeta$，单位 Bohr⁻¹ |
| `coupling_scale_hartree` | 全部片段对共用的有符号 AOM 比例常数 $C$，单位 Hartree |
| `energy_hartree` | 片段带电时的常数能量偏移，所有片段必须采用一致的能量零点 |
| `springs` | 每行 `[i, j, k, r0]` 或 `[i, j, k, r0, rc]`。$k$ 为 Hartree/Bohr²，两种平衡长度均为 Å。仅片段内原子对允许指定 `rc` |
| `nonbonded` | 可选。每个原子一行 `[sigma_Å, epsilon_Hartree, q0_e, qc_e]`，按 XYZ 排列，只计算不同片段间的相互作用。省略即关闭该项 |

例如 `[1,2,3,1.0]` 在 1 号碳原子上构造方向为 $(R_2-R_1)\times(R_3-R_1)$ 的轨道。第二个碳用 `[2,1,6,1.0]`，使两个法向同向。调换两个锚点会反转该原子轨道的符号，必须同步反转它的系数。三个原子接近共线时法向不可靠，请换用更稳定的邻居。氢等原子可以只参与运动和力场，不必都带有 π 轨道。

### 从 PySCF 检查点得到 π 系数

可选的 `fob_projection` 工具读取[标准 PySCF 检查点](https://pyscf.org/pyscf_api_docs/pyscf.scf.html)。下面从二聚体的前六个原子取出一个乙烯，计算阳离子 ROHF/STO-3G，再投影第 8 个空间轨道。命令用独立目录，以免覆盖原计算的检查点。

```bash
uv sync --locked --extra dynamics --extra quantum
uv run --no-sync python - <<'PY'
from pathlib import Path
from pyscf import gto, scf, lib
lib.num_threads(1)
out = Path("build/fob-projection")
out.mkdir(parents=True, exist_ok=True)
xyz = Path("examples/surface-hopping/ethene-dimer.xyz").read_text()
mol = gto.M(atom=";".join(xyz.splitlines()[2:8]), basis="sto-3g", charge=1, spin=1)
mf = scf.ROHF(mol)
mf.chkfile = str(out / "ethene.chk")
mf.kernel()
if not mf.converged or mf.mo_occ[7] != 1:
    raise RuntimeError("Inspect SCF and the singly occupied orbital")
PY
uv run --no-sync python -m cube.surface_hopping.fob_projection build/fob-projection/ethene.chk \
  --orbital 8 --axis 1 2 3 --axis 2 1 6 --zeta 1.55 --grid-level 3
```

`--orbital` 从 1 起算。非限制性计算还需选择 `--spin alpha` 或 `--spin beta`。按轨道占据和形状选择目标轨道，不要把示例编号套用到别的体系。这里的锚点编号相对于单体检查点，写入簇 JSON 时按全局原子编号映射。

设 $G$ 为单体 Slater 轨道重叠矩阵，$b_i=\langle p_i|\psi_\mathrm{MO}\rangle$ 由 PySCF 数值积分网格计算。求解 $Gc=b$，输出投影模方 $b^\mathsf{T}c$ 和归一化后的 `pi`。这里投影模方约 0.98683，两个系数均约 0.61944。它们的相对权重与算例的两个 1.0 一致，因为动力学会在每一步重新归一化。投影模方过低时需检查轨道选择、原子集合、局部法向、指数和网格。工具按绝对值最大的系数固定整体符号，同类片段宜复用同一份单体投影，手动保持相位一致。

### 为自己的材料标定参数

1. 用多种堆积、滑移和转动构型的量化二聚体结果，拟合带符号的 $J_{ij}$。在一致相位下，过原点最小二乘给出 $C=\sum S_{ij}J_{ij}/\sum S_{ij}^2$。可从各构型第 0 步的 `fob.site_overlap` 读取 $S$。保留一组构型检查符号和误差，尤其检查过零区。只有绝对值的表格无法恢复闭合回路的相对符号。
2. 对中性与带电单体分别拟合几何和力。每一条弹簧贡献 $\tfrac12 k(r-r_\mathrm{eq})^2$。计算 $H_{ii}$ 时，仅片段 $i$ 内有 `rc` 的弹簧使用带电平衡长度。一个独立等曲率伸缩模式的四点重组能为 $k(r_c-r_0)^2$，长度先换成 Bohr。耦合的多键模型需用整体优化后的四点法与量化重组能比较。
3. 片段间 Lennard-Jones 势使用 $4\epsilon[(\sigma/r)^{12}-(\sigma/r)^6]$，$\sigma$ 取算术平均，$\epsilon$ 取几何平均。点电荷作用为 $q_aq_b/r$。每个片段的中性电荷之和为 0，带电电荷之和为空穴 +1 或电子 −1。检查是否重复拟合了静电能或分子间约束。
4. 对多个独立的 MD 初始构型、轨迹数、核步长、电子子步和簇边界分别做收敛测试。当前力场使用显式距离弹簧及可选片段间非键项，没有自动导入 GROMACS/LAMMPS 力场，也没有完整的键角、二面角、极化和周期长程项。对含杂原子或明显轨道混合的材料，先验证共用一个 2p 指数的近似。

## 方法与实现

主要依据是 [Spencer、Gajdos 与 Blumberger 的 FOB-SH 方法论文](https://doi.org/10.1063/1.4960144)，特别是式 8、29–33、37–44。晶体中的应用与进一步的算法改进见 [Giannini 等，2019](https://doi.org/10.1038/s41467-019-11775-9)。下列公式采用原子单位。

### 轨道、重叠与 Hamiltonian

以全体系核质心为平移参考。每个中心 $a$ 上局部法向为 $\mathbf n_a$，记 $\mathbf x=\mathbf r-\mathbf R_a$。使用归一化 Slater 轨道

$$
p_a(\mathbf r)=\sqrt{\zeta^5/\pi}\,(\mathbf n_a\cdot\mathbf x)\exp(-\zeta|\mathbf x|).
$$

对两个中心记 $\mathbf d=\zeta(\mathbf R_b-\mathbf R_a)$，$x=|\mathbf d|$。`fob.py` 中的 `slater_2p` 利用以下多项式计算两中心重叠，直接对中心位置和方向求导。

$$
\begin{aligned}
P(x)&=1+x+2x^2/5+x^3/15,\\
B(x)&=-(3+3x+x^2)/15,\\
\langle p_a|p_b\rangle&=e^{-x}\left[P(x)\,\mathbf n_a\cdot\mathbf n_b+
B(x)(\mathbf n_a\cdot\mathbf d)(\mathbf n_b\cdot\mathbf d)\right].
\end{aligned}
$$

片段轨道 $\chi_i$ 是指定 2p 轨道的线性组合。每步按当前几何归一化，保留相对系数。记 $S_{ij}=\langle\chi_i|\chi_j\rangle$，正交片段基为 $\phi=\chi X$，$X=S^{-1/2}$。对角元 $H_{ii}$ 是片段 $i$ 带电时的全簇力场能加位点偏移。解析重叠法（AOM）给出正交片段基中的非对角元 $H_{ij}=C S_{ij}$。此处 $S$ 是正交化前的重叠，得到的 $H$ 无需再次正交化。

### 移动基对电子传播的贡献

核坐标分量 $R$ 对应 $T_{ij}=\langle\chi_i|\partial_R\chi_j\rangle$，有 $\partial_R S=T+T^\mathsf T$。Cube 同时求导局部法向、中心、归一化因子与 Löwdin 变换。正交片段基导数耦合为

$$
D_R=X T X + S^{1/2}\partial_R X .
$$

对 $H$ 求解 $HU=UE$。第 $m$ 个绝热态上的力和不同态之间的导数耦合分别为

$$
F_{mR}=-(U^\mathsf T\partial_R H\,U)_{mm},\qquad
d_{mn,R}=\frac{(U^\mathsf T\partial_R H\,U)_{mn}}{E_n-E_m}
+(U^\mathsf T D_R U)_{mn}.
$$

Cube 在绝热基中传播振幅，$i\dot c=[E-i\sum_R \dot R\,d_R]c$。与原文的具体积分方式有所不同，这里用解析导数、速度 Verlet、电子指数中点子步与 [Tully FSSH](https://doi.org/10.1063/1.459170)。相邻步用完整波函数的交叉重叠对齐相位。每个核步最多尝试一次跳跃，接受时沿总导数耦合调整动量，动能不足则保留原动量。能隙过小或态身份不明确时程序停止。可选 EDC 沿用 Cube 的[能隙退相干修正](https://doi.org/10.1063/1.2715585)。本实现未包含大体系中的平凡交叉重排和抑制远距离人工跃迁的投影算法。

## 读结果与检查精度

以下文件位于 `build/surface-hopping/fob-sh/`。

| 文件 | 检查内容 |
|---|---|
| `result.json` | `site_ids`、`carrier`、输入和实现哈希、最大能量漂移、范数误差、最小能隙、相邻态重叠、接受与受挫跳跃计数 |
| `trajectories.jsonl` | 每行一个快照。`fob.site_overlap`、`fob.site_hamiltonian_hartree`、`fob.centers_bohr`、片段振幅实虚部、活性态力。额外保存跳跃事件帧 |
| `fragment_ensemble.csv` | 共同采样时刻各片段的平均布居及其标准误。`net_charge_e` 留空，轨道布居无法替代真实分区电荷 |
| `fragment_diagnostics.csv` | 参与数、MSD、守恒误差、累计跳跃次数。只在局域初态下计算 MSD |

片段布居为 $p_i=|(Uc)_i|^2$。每条轨迹的参与数为 $1/\sum_i p_i^2$，输出历史字段为 `diabatic_ipr`。均方位移用起始片段质心 $\mathbf C_i(0)$ 作参考，计算 $\langle\sum_i p_i(t)|\mathbf C_i(0)-\mathbf C_\mathrm{start}(0)|^2\rangle$，排除簇的机械平移。有限簇的位移有界，本例不能给出体相迁移率。

```python
from pathlib import Path
import csv
import json

root = Path("build/surface-hopping/fob-sh")
with (root / "trajectories.jsonl").open() as stream:
    first = json.loads(next(stream))
with (root / "fragment_ensemble.csv").open() as stream:
    last = [r for r in csv.DictReader(stream) if r["fragment"] == "B"][-1]
print("J_AB (Hartree)", first["fob"]["site_hamiltonian_hartree"][0][1])
print("B population", float(last["population"]), "+/-", float(last["population_sem"]))
```

首次计算得到 $S_{AB}=-0.02843761$，$J_{AB}=-0.00184844$ Hartree。下表保持总时长、初始采样和 8 条轨迹不变，分别改变两种步长。

| 核步长（a.u.） | 核步数 | 电子子步 | B 末态布居 | 接受 / 受挫 | 全程最大能量漂移（Hartree） |
|---:|---:|---:|---:|---:|---:|
| 2 | 200 | 4 | 0.258111 | 1 / 2 | 1.5614 × 10⁻⁶ |
| 1 | 400 | 4 | 0.232133 | 3 / 1 | 3.9032 × 10⁻⁷ |
| 2 | 200 | 8 | 0.258111 | 1 / 2 | 1.5614 × 10⁻⁶ |

减半核步长后能量漂移约为原来的四分之一。末态布居仍需更多独立初态和轨迹检验。默认例子最大波函数范数误差约 $2.2\times10^{-14}$。这些数值验证代码和量纲，不能检验真实材料的力场精度。

### 排查与回归

- `collinear pi anchors` 说明局部轨道法向无法确定，检查编号和近共线几何。
- `linearly dependent fragment orbitals` 提示重叠矩阵病态，检查是否重复放置了分子或周期镜像。
- `lose overlap/identity` 或 `probability exceeds one` 时先缩短核步长，再检查能隙和轨道相位。精确简并需要另外的处理。
- `existing surface-hopping result` 时请先确认目录。中断或输入已改变的任务换用新目录，避免混入旧输出。

```bash
uv run --no-sync python -m unittest discover -s tests -p test_fob_sh.py -v
uv run --no-sync --with matplotlib python examples/plot_dynamics.py fragments build/surface-hopping/fob-sh build/fob-sh.png
```

回归测试包含独立椭球坐标积分、全部 36 个核坐标的中心差分、跨步波函数重叠、整体平移与旋转、片段相位翻转、三片段耦合、电子通道、复用校验和可选 PySCF 投影。等能二聚体冻结几何时另与 $p_B(t)=\sin^2(Jt)$ 解析解比较。
