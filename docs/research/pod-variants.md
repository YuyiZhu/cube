# POD 家族的转移积分

同一二聚体的 Fock 或 Kohn–Sham 矩阵 $F$、原子轨道重叠矩阵 $S$ 以及两个不相交的原子组 A 和 B，足以构造以下各组轨道。只需一次二聚体 SCF。本文约定 A 是要在 Gram–Schmidt 正交化中保留的片段。

| Cube 方法 | 片段轨道的构造 | `orthogonalization` |
|---|---|---|
| `pod` | 先对整个分子的原子轨道作 Löwdin 正交化，再划分片段 | `global_ao_lowdin` |
| `pod2l` | 先按片段解广义本征方程，再对每一对所选片段轨道作 Löwdin 正交化 | `pairwise_lowdin` |
| `pod2` | 沿用 Cube 既有约定，计算结果与 `pod2l` 相同 | `pairwise_lowdin` |
| `pod2gs` | 解同样的片段方程，保持 A 轨道，逐对对 B 轨道作 Gram–Schmidt 正交化 | `pairwise_gram_schmidt_keep_a` |

[Ghan 等的论文](https://doi.org/10.1021/acs.jctc.0c00887)区分未修正的 POD2 与修正后的 POD2L、POD2GS。[VOTCA 的 podcoupling](https://www.votca.org/xtp/podcoupling.html) 在 POD2 名称下包含了成对 Löwdin 修正。Cube 沿用后一种命名以保持旧输入的结果。需要核对论文中的未修正 POD2 时，可读取 `pod2l` 下的 `raw_hamiltonian_hartree` 和 `pair_overlap`。未修正矩阵元随能量零点变化，不宜直接用于跳跃速率。

## 计算公式

**POD** 的实现按 [Kondov 等的分区方法](https://doi.org/10.1021/jp072217m) 计算 $\tilde F=S^{-1/2}FS^{-1/2}$，在 $\tilde F_{AA}$ 和 $\tilde F_{BB}$ 上各自对角化，得到轨道 $u_A,u_B$。耦合为 $u_A^{\mathsf T}\tilde F_{AB}u_B$。全局变换包含未选中的桥联原子。此时两侧轨道已正交，`pair_overlap` 为零。弥散基函数可能导致明显的片段混合，应检查基组依赖性。

**POD2 系列** 使用原始 AO 分块，解 $F_{XX}c_X=S_{XX}c_X\epsilon_X$，其中 $X=A,B$。对各自归一化的轨道取

$$
h=c_A^{\mathsf T}F_{AB}c_B,\qquad s=c_A^{\mathsf T}S_{AB}c_B.
$$

二态 Löwdin 修正以及保留 A 的 Gram–Schmidt 修正分别给出

$$
J_{\mathrm{POD2L}}=\frac{h-(\epsilon_A+\epsilon_B)s/2}{1-s^2},
\qquad
J_{\mathrm{POD2GS}}=\frac{h-\epsilon_A s}{\sqrt{1-s^2}}.
$$

后式对应 $B'=(B-sA)/\sqrt{1-s^2}$。交换片段及其轨道选择可以保留 B。对不等价片段，交换顺序可能改变 $|J_{\mathrm{POD2GS}}|$，比较结果时应注明顺序。见 [Ghan 博士论文第 3 章，式 3.14–3.28](https://pure.mpg.de/rest/items/item_3556049_1/component/file_3556050/content)和 [Q-Chem 方法说明](https://manual.q-chem.com/latest/subsec_frag_diabat.html)。

在实数闭壳层模型下，Cube 按中性参考确定每个片段的占据轨道数，取片段核电荷总和的一半并向最近整数取整，半整数向上取。共价断键或带电片段需要另行确认前沿轨道的物理归属。多条近简并轨道会保留为矩阵，成对修正独立作用于矩阵的每个元素，不能视为同时正交化整个轨道集合。只有单轨道对提供 `scalar_magnitude_ev`。轨道的相位可以改变耦合的符号，跨实现比较时通常使用绝对值。

## 二聚体检查点的控制文件

已有 Cube 导出的 `ethene.chk` 时，将以下内容保存为 `transfer.toml`，运行 `uv run --no-sync cube-transfer transfer.toml`。一次选择一种方法。可更改方法及输出路径后复用二聚体检查点。

```toml
schema_version = 1

[input]
dimer = "ethene.chk"

[calculation]
methods = ["POD2L"]
carriers = ["hole", "electron"]

[fragments]
a_atoms = "1-6"
b_atoms = "7-12"

[output]
file = "result.json"
```

结果分列在 `results.hole.methods` 与 `results.electron.methods`。使用自己的二聚体时需按检查点中的原子顺序更新两个原子组。

## 复现乙烯二聚体的结果

在仓库根目录安装 `quantum` 依赖后运行。这里使用无密度拟合的 PySCF RHF/STO-3G，展示一个二聚体单点如何为四种请求提供矩阵。API 中原子编号从 0 起，控制文件中的原子编号从 1 起。

```bash
uv run --no-sync python - <<'PY'
import numpy as np
from pyscf import gto, lib, scf
from cube.quantum.config import SCFConfig
from cube.quantum.geometry import read_xyz
from cube.quantum.pod2 import project_many

lib.num_threads(1)
atoms = read_xyz("examples/surface-hopping/ethene-dimer.xyz")
mol = gto.M(atom=atoms, basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
if not mf.converged:
    raise RuntimeError("RHF did not converge")
results = project_many(
    mol, (list(range(6)), list(range(6, 12))),
    mf.get_fock(dm=mf.make_rdm1()), mf.get_ovlp(), ("hole", "electron"),
    SCFConfig(), None, np, methods=("pod2l",),
)
for name, carriers in results.items():
    print(name, [1000 * carriers[key]["scalar_magnitude_ev"] for key in ("hole", "electron")])
PY
```

| 方法 | 空穴耦合绝对值，meV | 电子耦合绝对值，meV |
|---|---:|---:|
| POD | 255.674433 | 167.966283 |
| POD2 / POD2L | 255.611157 | 167.955125 |
| POD2GS | 255.593853 | 167.952042 |

这是数值回归算例。`tests/test_pod_variants.py` 分别用独立矩阵幂、广义本征方程和显式正交轨道验证三个表达式，并检查交换片段、整体能量平移、含桥联原子的 AO 重排与近奇异重叠。
