# 双态电子耦合的计算与核验

对于一对归一化、非正交的电荷局域态，记重叠为 $s$，未正交化的实哈密顿量为 $H$。Cube 对两个态做对称正交化，得到

$$
V_{ab} = \frac{H_{ab} - s(H_{aa}+H_{bb})/2}{1-s^2}.
$$

下文的 CDFT、ALMO 和 MSDFT2 使用此式。整体相位可改变非对角元的符号。独立计算的构型若要共同拟合带符号的参数，须先对齐相位。GMH 和 FCD 直接输出模值。`scalar_magnitude_ev` 是耦合绝对值，单位 eV。

## 通过控制文件运行

在带有 `quantum` 依赖的环境里运行 `uv run --no-sync cube-transfer transfer.toml`。下列 `transfer.toml` 和 `states.json` 放在同一个目录。例子是 H₂⁺ 的两态模型，主要用于核对计算。

```toml
schema_version = 1
[input]
data = "states.json"
[calculation]
methods = ["MSDFT2"]
carriers = ["hole"]
[output]
file = "report.json"
```

```json
{
  "hole": {
    "MSDFT2": {
      "atoms": [["H", [0, 0, 0]], ["H", [0, 0, 1.3]]],
      "basis": "sto-3g",
      "xc": "pbe",
      "fragments": [[1], [2]],
      "occupations": [[[1, 0], [0, 0]], [[0, 0], [1, 0]]]
    },
    "CDFT": {
      "atoms": [["H", [0, 0, 0]], ["H", [0, 0, 1.3]]],
      "basis": "sto-3g",
      "xc": "pbe",
      "fragments": [[1], [2]],
      "charge": 1,
      "spin": 1,
      "population_difference_targets": [0.8, -0.8]
    }
  }
}
```

`atoms` 的坐标单位为 Å。`fragments` 的编号从 1 起算，必须把全部原子分成两个互不重叠的片段。载流子标签只组织输出，实际带电状态由电子数、总电荷和约束决定。每项任务可选 `grid_level`（默认 3）、`threads`（默认 1）和 `max_iterations`（默认 200）。目前几何计算使用 CPU PySCF、孤立体系和实轨道，支持 HF、LDA,VWN、PBE、PBE0、B3LYP、BLYP、BP86。没有接入 GPU、MM 环境、周期边界或激发态优化。

## GMH 和 FCD

给出两个正交绝热多电子态的能量和性质矩阵。两个例子的数值用于说明格式，填入 `states.json` 对应的载流子对象内，并在 `methods` 中选择相应方法。

```json
{
  "GMH": {
    "energies_ev": [0.0, 0.2],
    "dipoles_au": [[[1, 0.3], [0.3, -1]], [[0, 0], [0, 0]], [[0, 0], [0, 0]]]
  },
  "FCD": {
    "energies_ev": [0.0, 0.2],
    "charge_difference_e": [[0.9, 0.2], [0.2, -0.9]]
  }
}
```

令 $X$ 为局域化算符在两个绝热态上的矩阵，计算

$$
|V|=\frac{|(E_2-E_1)X_{12}|}{\sqrt{(X_{22}-X_{11})^2+4X_{12}^2}}.
$$

- [GMH，Cave 与 Newton](https://doi.org/10.1016/0009-2614(95)01310-5) 的偶极矩阵按 x、y、z 排列，单位为原子单位。对角元是永久偶极，非对角元是跃迁偶极。默认按两态永久偶极之差选投影方向，差为零时沿跃迁偶极方向。可用 `axis` 给定非零三维向量。
- [FCD，Voityuk 与 Rösch](https://doi.org/10.1063/1.1502255) 使用片段电荷差矩阵 $Q^A-Q^B$，单位为元电荷。非对角元需要两态间跃迁密度。按 [Q-Chem 的双态处理](https://manual.q-chem.com/6.1/Ch10.S14.SS1.html) 对正反向矩阵元取对称部分。
- 两个输入矩阵的基底次序必须和能量一致。若性质矩阵正比于单位阵，无法区分局域态，程序报错。普通中性基态检查点不能提供这两个多电子态及其跃迁性质。`orbital_gmh` 是独立的单轨道近似。

## CDFT-CI

几何路径固定总电荷和自旋差 `spin`（$N_\alpha-N_\beta$）。两个目标值是 Mulliken **电子布居**差 $N_A-N_B$，不含核电荷。设 $D$ 是片段符号对角矩阵，A 的 AO 对应 $+1$，B 对应 $-1$。约束算符为 $W=(DS+SD)/2$，其中 $S$ 是 AO 重叠矩阵。在单电子算符上加 $v W$，对每一个目标独立搜索拉格朗日乘子。内部 UKS 自洽收敛并且布居残差不超过 $10^{-6}$ 后，从总能量扣除 $v\langle W\rangle$。如果基组下目标不可达、态发生跳变或优化未收敛，计算可能失败。Mulliken 分区对弥散基组敏感，需检查实际布居、约束强度和轨道分布。

另可直接提供外部约束态的数据。这里的 `constraints` 按两个态依次列出，允许每个态有多个独立约束。

```json
{
  "CDFT": {
    "energies_ev": [-10.0, -9.8],
    "overlap": 0.2,
    "constraints": [
      [{"multiplier_ev": 0.1, "target": 1.0, "transition": 0.03}],
      [{"multiplier_ev": -0.05, "target": -1.0, "transition": 0.02}]
    ]
  }
}
```

按 [Wu 与 Van Voorhis](https://doi.org/10.1063/1.2360263) 及 [CDFT-CI 公式](https://manual.q-chem.com/5.3/sect_CDFT-CI.html)，对每态取

$$
h_i=E_i s+\sum_k v_{ik}\bigl(N_{ik}s-\langle a|W_{ik}|b\rangle\bigr),
\qquad H_{ab}=(h_a+h_b)/2.
$$

`energies_ev` 是已扣除约束势的物理能量。乘子的符号遵循 $H+vW$。`transition` 对应完整的 $\langle a|W|b\rangle$，没有除以态重叠。两个方向的估计值在 `hab_estimates_ev` 中。几何路径会将中间量写入 `ci_input`，可直接回放外部数据路径。

## ALMO 和 MSDFT2

`ALMO` 在这里选择 ALMO(MSDFT) 原始方案。`MSDFT2` 选择 ALMO(MSDFT2)。两者均分别变分优化两个局域态。每个自旋的占据轨道系数只在所属片段的 AO 上变化。优化中用 $P=C(C^T S C)^{-1}C^T$ 构建密度，在完整体系上计算能量和对片段系数的解析导数。L-BFGS-B 收敛且最大导数小于 $10^{-5}$ 才接受结果。有限基组、初猜和局域极小值可能影响结果。

`occupations` 依次表示两个电荷局域态、每个态的两个片段、每片段的 α 和 β 占据数。两态间转移一个电子，并分别守恒两种自旋的总数。以仓库的乙烯二聚体为例，可从根目录运行

```python
from cube.quantum.diabatic import evaluate
from cube.quantum.geometry import read_xyz

data = dict(
    atoms=read_xyz("examples/surface-hopping/ethene-dimer.xyz"),
    fragments=[[1,2,3,4,5,6], [7,8,9,10,11,12]],
    occupations=[[[8,7], [8,8]], [[8,8], [8,7]]],
    basis="sto-3g", xc="pbe", grid_level=0,
)
print(evaluate("msdft2", data)["scalar_magnitude_ev"])
```

此例总电荷为 $+1$，自旋差为 1。低精度网格下本地约为 0.22913 eV，仅用于复现，实际计算应分别收敛网格和基组。

用正交归一的占据空间计算行列式重叠和归一化跃迁密度。每个自旋贡献的密度为
$P_{ab}=C_a(C_b^T S C_a)^{-1}C_b^T$。态重叠等于两个自旋占据交叠矩阵行列式的乘积。接近奇异时直接报错，不用伪逆代替。两种方案的对角元均为各局域态的总能量。

- 原始方案用跃迁密度计算 HF 矩阵元，再加两个态的平均 KS 与 HF 能量差，乘以态重叠得到 $H_{ab}$。
- MSDFT2 用对称部分 $(P_{ab}+P_{ab}^T)/2$ 计算半局域交换关联能。库仑项和杂化泛函的精确交换项保留原跃迁密度，最后乘以态重叠。不同于普通态密度，对称跃迁密度可能不正定，远距离弱重叠时需特别检查方法适用性。

公式依据 [Mao 等的 ALMO 工作](https://arxiv.org/abs/1909.00093) 和 [Q-Chem 5.3 式 10.110–10.119](https://manual.q-chem.com/5.3/subsec_frag_diabat.html)。`tests/test_diabatic.py` 用 H₂⁺ 的单电子极限、He₂⁺ 最小基组全 CI 能谱和 PBE 投影测试检查计算。上述测试不代表与特定商业软件跨体系的一致性。
