# P3HT 全原子回映射和共轭段识别

`$polymer` 是独立的 Cube 子模块。当前模板适用于 [Wang 等的三珠子 P3HT 模型](https://zenodo.org/records/18462830)，支持不同链长和链数。要求 head-to-tail 规整开链，至少两个重复单元，正交周期盒，LAMMPS full 格式拓扑和 text dump。它不处理环状链、支化主链、其他聚合物化学模板或混有溶剂的拓扑。CG 模型丢失了原子的内部构象和部分化学方向信息。回映射给出满足几何约束的一组候选坐标，不唯一。

## 用法

在仓库根目录安装依赖。仅回映射需要 NumPy 和 SciPy。提取 HDF5 片段需 h5py，可用 workflow 环境。

```bash
uv sync --locked --extra transport --extra workflow
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
```

将 [backmap.input](backmap.input) 复制到 MD 数据目录，或按控制文件所在位置修改路径。

```text
$polymer
do = 1
model = p3ht
lammps-data = pack.data
lammps-dump = trajectory.dump
lammps-units = real
lammps-timestep = 4
frame = -1
torsion-cutoff = 45
iterations = 2000
output = all-atom
$end
```

```bash
cube backmap.input --check
cube backmap.input
cube all-atom/extract.input
```

`--check` 核对输入、周期盒、化学拓扑及所选帧，不做优化。`frame = -1` 选择末帧，非负整数按 0 起算选择单帧。`real` 体系步长单位为 fs，`metal` 为 ps，含 ITEM: TIME 时可省略步长。拟合使用全体系坐标，默认总计最多 800 步，本例 2000 步。采用新的输出目录。参数或实现发生变化时更换目录，原地复用请用 `--resume` 校验输入、实现和输出摘要。

## 从 CG 到全原子

1. 用 Bonds 展开跨盒分子，沿 P1 路径从编号较小的链端开始。每个 P1 只接受一条 P2–P3 侧链。侧链定位参考[三珠子映射](https://pubs.rsc.org/en/content/articlehtml/2023/nr/d3nr03618a)，P1 对应噻吩环，P2 和 P3 对应己基的前三个与后三个碳及相应氢。
2. 主链切向和侧链方向定义局部基。按同一化学方向放置噻吩环、己基和显式氢，链间不成键。重复单元间连接 C5–C2′，链端各加一个氢。聚合度为 n 的单链组成是 C(10n)H(14n+2)S(n)，有 25n+2 个原子。
3. 用 L-BFGS 分三阶段优化键长、由 1–3 距离表示的键角、环及取代基平面性、珠子质心、主链扭转和周期排斥。逐步加强排斥、放松质心约束。对主链质心赋予侧链的 5 倍权重。排斥半径取 C 1.67、H 1.08、S 1.78 Å。跳过 1–2、1–3 原子对，1–4 接触距离乘 0.83。相邻环二面角与原 P2–P1–P1′–P2′ 的差采用周期惩罚 12(1−cos Δφ)。各项是本实现的几何权重，没有物理能量单位。
4. 在重建后的 S–C5–C2′–S′ 上测有符号二面角 φ。对 −180° 到 180° 的角度，取 δ = min(|φ|, 180° − |φ|)。当 δ 严格小于阈值时合并，否则在这条键处分段。每条链单独处理，孤立一环也算一段。默认 45° 参考 [Generic Model 第 6 节](https://pmc.ncbi.nlm.nih.gov/articles/PMC6376450/)。几何分段不直接等于电子态离域长度。重建角受 CG 角软约束，二者的一致性并非独立验证。

## 文件与检查

| 文件 | 用途 |
|---|---|
| `p3ht.xyz` | 含周期盒的 Extended XYZ，链已展开，单位 Å |
| `p3ht.data`、`p3ht.dump`、`elements.txt` | 带显式键的单帧 LAMMPS 几何输入，可用于 Cube 和 OVITO |
| `atom_map.csv` | 全局原子 ID、链号、单元号、元素及 CG 珠子 ID |
| `segments.csv`、`segments.json` | 链内段号、单元起止、段长。JSON 还含 P1 编号、环原子及完整片段的全局原子编号 |
| `torsions.csv` | 每条主链连接的全原子二面角、平面偏差、原 CG 代理角和两套切分标记 |
| `core.txt` | Cube 片段文件。每段选取全部噻吩环重原子，按链内从 1 编号。侧链保留在结构中 |
| `extract.input` | 重读全原子坐标，在 6 Å 阈值下生成 `fragments/geometry.cube.h5` |
| `report.json` | 输入和输出校验值、拟合停止原因、键长误差、平面偏差、质心残差及重叠检查 |

**使用边界**　data 文件仅含几何和成键，电荷栏是零占位，未分配力场或键级。不能直接用它进行生产 MD 或为 QM/MM 提供电荷。优化器达到步数上限时保留状态，几何检查要求主链质心 RMS < 1 Å、最大键长偏差及最大环外偏差均 < 0.1 Å，未排除的原子对距离不小于对应排斥距离的 70%。不满足时工作流标为 partial。几何检查通过也不能证明力场弛豫或热平衡。

## 复核固定算例

`validate_backmap.py` 专用于前一算例 24 × DP20、第 75000 步和默认 45°。它从全原子坐标独立核对 456 个连接和 HDF5 片段归属，用原例的 P1 接触、有效耦合和无序模型比较两种分段的主方程结果。两组使用相同种子集合，但位点数改变后无法逐位点匹配无序。未重算量子化学参数，也未用这些结果替代实验值。`plot_backmap.py` 另需 Matplotlib 和中文字体。

```bash
python "$ex/validate_backmap.py"
python "$ex/plot_backmap.py"
```
