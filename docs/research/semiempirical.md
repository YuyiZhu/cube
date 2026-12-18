# 半经验与 DFTB 片段耦合

适用于有限体系、实数闭壳层和一对指定的单体轨道。Cube 提供两条路径。已有计算结果时，直接投影导入的算符。有基于当前几何生成的参数矩阵时，在 Cube 内迭代求解 A、B 和 AB，然后投影。两条路径都使用 NumPy 在 CPU 上执行。

| 方法名 | 电子结构来源 | 片段轨道 |
|---|---|---|
| `scc_dftb` | 二阶原子电荷 SCC，或导入同一模型的矩阵 | 单体广义本征轨道或外部系数 |
| `dftb3` | 增加三阶电荷项，或导入已包含三阶项的矩阵 | 与上一行相同 |
| `dftb1` | 给定一阶 H0 与 S，直接解单体对角块，无 SCC | 单体广义本征轨道 |
| `fo_dftb` | 必须用 `electronic_model` 指定 `dftb1`、`scc_dftb` 或 `dftb3` | 明确采用下文的片段投影 |
| `indo_s`、`zindo_s` | 各自参数化的 INDO 限制性 SCF，或导入外部 Fock 矩阵 | 在指定的半经验 AO 表示下求解或导入 |

FO-DFTB 规定构造耦合的途径。使用同一电子结构输入时，上表前三项可以给出相同的投影结果。INDO/S 和 ZINDO/S 共用忽略部分微分重叠的代数，由输入的一中心积分、共振项及电荷参数区分。**Cube 不内置经验参数表，不从 XYZ 构建 Slater–Koster 矩阵，也不自动调用 DFTB+ 或 ORCA。** 仅换方法名无法生成另一套参数。

## 计算量和编号

以单体 A、B 的轨道为列，把它们分别放入 AB 的相应 AO 行，并按 AB 重叠矩阵 $S$ 归一化得到 $C$。令 $H'=C^\mathsf{T}H C$，$s=(C^\mathsf{T}S C)_{12}$，采用 [AMS DFTB 片段转移积分公式](https://www.scm.com/doc/DFTB/_downloads/72b0c1b7a2460dd9f585203e020be2c1/DFTB.pdf#page=72)

$$
V=\frac{H'_{12}-s(H'_{11}+H'_{22})/2}{1-s^2}.
$$

计算使用对称 Löwdin 正交化。`coupling_ev[0][0]` 是带符号耦合，`scalar_magnitude_ev` 是其绝对值。返回的 `fragment_overlap`、`raw_hamiltonian_ev` 和 `orthogonal_hamiltonian_ev` 可用于复核。已经正交化的片段轨道不需要再手工加重叠修正。

- `orbital_a`、`orbital_b` 为各单体按能量升序的 **1 起算**轨道号。通常取空穴的 HOMO 或电子的 LUMO，需自行核对占据。轨道与其他能级相差不足 $10^{-8}$ eV 时拒绝从单一本征向量推断耦合。可导出选定轨道的系数方式明确指定态。
- `ao_a`、`ao_b` 按单体 AO 顺序列出其在 AB 中的 **1 起算** 行号，两者应恰好覆盖 AB 全部 AO 且互不重叠。导入时默认完整的 A 在前、B 在后。在参数矩阵模式下必须设置两个数组，并按完整原子划分。
- 单体本征向量按绝对值最大的分量为正定相。直接给系数时保留用户相位。换轨道符号会改变带符号耦合。需要相干传播时还应跨构型跟踪轨道及相位。
- 以下 JSON 片段表示单个方法的数据对象，对应 Python API `cube.quantum.semiempirical.evaluate(method, data)` 的第二个参数。

使用 `cube-transfer input.toml` 时，在 `models.json` 的 `hole` 下添加 `fo_dftb` 键，把第一个 JSON 片段作为它的值。外部文件路径相对于 JSON 文件。最小控制文件如下。

```toml
schema_version = 1
[input]
data = "models.json"
[calculation]
methods = ["FO-DFTB"]
carriers = ["hole"]
[output]
file = "couplings.json"
```

## 一阶 FO-DFTB

[HAB79](https://doi.org/10.1063/5.0076010) 采用 MIO 参数和一阶 FO-DFTB。需先按几何生成相应的 H0 和 S。这里给出仅用于检查公式的两轨道数据，后两列的编号按各自单体计算。

```json
{
  "electronic_model": "dftb1",
  "energy_unit": "eV",
  "h0": [[-5,-0.45],[-0.45,-5]],
  "overlap": [[1,0.1],[0.1,1]],
  "ao_a": [1], "ao_b": [2], "orbital_a": 1, "orbital_b": 1
}
```

也可以直接提供 DFTB+ 关闭 SCC 后导出的二聚体 `WriteHS` 文件。保留上述 `ao_a`、`ao_b` 和两个单体轨道号，用 `"h_file": "AB/hamsqr1.dat", "s_file": "AB/oversqr.dat"` 替代 `h0`、`overlap` 和 `energy_unit`。文件中的 H 按 Hartree 读取。程序按两个 AO 对角块构造单体问题，要求实数、单 k 点。请自行核对文件中的 H 没有 SCC 修正项。

## 已有外部算符

下面的数值是演示用的两 AO 模型，结果为 $+0.05050505$ eV。用 `fo_dftb` 调用时指定电子结构来源。机器无法从矩阵本身验证模型来源和 SCC 收敛情况，`converged` 必须由提供者核实后设为 `true`。

```json
{
  "electronic_model": "scc_dftb",
  "converged": true,
  "energy_unit": "eV",
  "hamiltonian": [[-5,-0.45],[-0.45,-5]],
  "overlap": [[1,0.1],[0.1,1]],
  "coefficients_a": [1.0],
  "coefficients_b": [1.0]
}
```

`hamiltonian` 是 AB 最终的有效哈密顿量或完整 Fock 算符。能量单位必须明确指定 `eV` 或 `hartree`。两组系数均只写各自片段上的分量。INDO/S、ZINDO/S 的正交 AO 表示可省略 `overlap` 并显式设置 `orthogonal_ao = true`。构建共振项时用到的 Slater 重叠不一定是求解本征问题采用的度量。

### DFTB+ 的原生矩阵

先在相同的几何、基组及参数下分别对 A、B、AB 做 SCC 并存下三份收敛电荷。在各自目录中用 `Hamiltonian = DFTB { ... ReadInitialCharges = Yes ... }` 读取相应的电荷文件，并用 `Options { WriteHS = Yes }` 另行导出矩阵。[DFTB+ 输入输出手册](https://github.com/dftbplus/dftbplus/blob/main/doc/dftb%2B/manual/dftbp.tex) 说明 `WriteHS` 会在构建矩阵后立即退出，单独执行它无法得到收敛的 SCC 矩阵。

```json
{
  "electronic_model": "dftb3",
  "converged": true,
  "h_a_file": "A/hamsqr1.dat", "s_a_file": "A/oversqr.dat",
  "h_b_file": "B/hamsqr1.dat", "s_b_file": "B/oversqr.dat",
  "h_file": "AB/hamsqr1.dat", "s_file": "AB/oversqr.dat",
  "orbital_a": 6, "orbital_b": 6
}
```

读取未极化分子计算的实数单 k 点方阵，H 的单位为 Hartree。首行应为 `T N 1`，下一行为 `1`，随后为 $N$ 行、每行 $N$ 列。接受 `#` 注释与 Fortran D 指数。保留 DFTB+ 的原子及角动量分量顺序。也可把四个单体文件和轨道编号换成两组外部轨道系数。请勿混用 PySCF 或 ORCA 的 AO 顺序。

### ORCA OPI 导出的矩阵

若 INDO/S 或 ZINDO/S 算例能够按 [ORCA OPI 的 Fock 对角化示例](https://www.faccts.de/docs/opi/1.0/docs/contents/notebooks/fock_matrix_diagonalization.html) 导出 JSON，可给出 `orca_file`、`orca_a_file`、`orca_b_file`、`orbital_a`、`orbital_b` 和 `converged`。读取 `Molecule` 下的 `H-Matrix`、`F-Matrix` 第一个且唯一的自旋块及 `S-Matrix`。此导出约定中完整 Fock 为 H 加 F 修正，能量单位为 Hartree。若版本或方法仅导出完整 Fock，请改用上面的 `hamiltonian` 数组，避免重复加 H。未测试外部程序的可执行文件。这些读入测试采用与公开格式一致的合成矩阵。

## 由给定几何的参数矩阵自洽求解

### SCC-DFTB 和 DFTB3

取电子数过量 $q_A=N_A-N_A^0$，与通常原子净电荷符号相反。对闭壳层 Mulliken 布居 $N_A=\sum_{\mu\in A,\nu}P_{\mu\nu}S_{\mu\nu}$，按 [Gaus、Cui 和 Elstner 的 DFTB3 论文式 15](https://pmc.ncbi.nlm.nih.gov/articles/PMC3509502/) 的电荷能量求导

$$
v_A=(\gamma q)_A+
 \tfrac13\left[2q_A(\Gamma q)_A + (\Gamma^\mathsf T q^2)_A\right],
\qquad H_{\mu\nu}=H^0_{\mu\nu}+
\tfrac12 S_{\mu\nu}(v_A+v_B),\quad \mu\in A,\nu\in B.
$$

$q^2$ 是逐元素平方。二阶模型只保留第一项。`gamma_derivative` 为完整的 $\Gamma_{AB}$，遵循上述过量电子数符号，可以不对称。DFTB3 需要同时用与参数集匹配的 $\gamma$，例如已经包含适当氢键修正。所有能量型参数都使用 `energy_unit`，以电子数为电荷单位。排斥能不参与该固定几何的单电子矩阵。

以下为合成的四 AO 模型。`ao_atoms` 为每个 AO 标注原子编号，从 1 开始。`valence` 为各原子的中性参考价电子数。取子矩阵独立求解两个单体，再自洽求解完整 AB，得到约 −0.115728 eV。

```json
{
  "energy_unit": "eV",
  "ao_a": [1,2], "ao_b": [3,4],
  "ao_atoms": [1,2,3,4], "valence": [1,1,1,1],
  "orbital_a": 1, "orbital_b": 1,
  "h0": [[-5,-1,-0.14,0],[-1,-4,0,-0.08],[-0.14,0,-5,-1],[0,-0.08,-1,-4]],
  "overlap": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
  "gamma": [[2,0.4,0.4,0.4],[0.4,2,0.4,0.4],[0.4,0.4,2,0.4],[0.4,0.4,0.4,2]]
}
```

用 `dftb3` 时再加 `gamma_derivative`。例如给定对角元为 −0.15、−0.32、−0.15、−0.32，其余全零的四阶方阵，结果约 −0.115693 eV。可从 `scc.a`、`scc.b`、`scc.ab` 检查迭代次数、电荷残差和逐原子电子数变化。

### INDO/S 和 ZINDO/S

按 [INDO/S 的一中心积分与加权重叠模型](https://doi.org/10.1021/acs.jctc.7b00618) 和[不同参数集的定义](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/semiempirical.html)，输入时应选用对应的谱学参数。此处只计算限制性基态的轨道耦合，不涉及激发态 CI。沿用上例的编号和能量单位，并作以下更改。

1. 删除 `overlap`。NDO 的本征问题在正交 AO 基中求解。
2. 用 `ndo_core` 代替 `h0`，给出一中心单电子项 $U$ 和按所选参数计算的跨原子共振项。**不要加入**其他原子的核吸引项，求解时会自动加入。
3. `gamma` 只给双中心库仑相互作用，对角元必须为零。`one_center_eri` 按原子顺序提供各自的四维实张量 $(ij|kl)$，每个维度等于该原子 AO 数，顺序与整体一致。
4. 对 A、B 和 AB 都用一中心的 $J-\frac12 K$。异中心作用对对角元贡献 $\sum_{B\ne A}\gamma_{AB}(N_B-N_B^0)$，跨中心非对角元的交换修正为 $-P_{\mu\nu}\gamma_{AB}/2$。在 `scf` 中检查各体系的密度残差。

将上例的 `h0` 数字原样用作测试 `ndo_core`，令 `gamma` 的对角元为零，其余为 0.4，各原子唯一的一中心积分为 1.6 eV，得到约 −0.119095 eV。测试采用人为模型，不可视为任何分子的实测参数。

两个求解器都要求各片段中性、偶数价电子、零温闭壳层且占据边界存在能隙。线性混合步长 `mixing` 默认为 0.2，最多 `max_cycles = 500` 次。最大分量绝对残差阈值 `charge_tolerance` 或 `density_tolerance` 默认 $10^{-10}$。不收敛时报错，不输出最后一轮的临时耦合。验证命令为 `PYTHONPATH=src:tests uv run --no-sync python -m unittest test_semiempirical`。
