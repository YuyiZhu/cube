# get_dimers_monomers 模块手册

给定一条固定拓扑的 MD 轨迹和一组分子内部的 core 原子编号，`$get_dimers_monomers` 提取每帧的完整单体坐标，识别构成 dimer 的分子镜像，并记录每个单体或 dimer 周围的完整 MM 分子镜像。本文用 QM 表示准备交给量化计算的中心单体或分子对，用 MM 表示它周围的分子环境。提取结果保存在同一份 HDF5 归档，供量化任务、自己的 Python 程序和 cube-view 共用。

## GROMACS 快速开始

复制仓库根目录的 `input`，在 `$get_dimers_monomers_fragments` 中填写同一体系的 `tpr`、`gro`、`xtc` 和 `fragment-file`。从第一帧每隔 20 帧取一次，设 `frame = 0`、`frame_step = 20`。按主模板运行时，提取结果写到 `./mol/step20/geometry.h5`。

```bash
cube input --plan
cube input
cube-xyz frame0.mol1 --root ./mol/step20/geometry.h5 -o mol1.xyz
```

也可以直接读取现成的 GROMACS 材料归档。在本工作区的 Cube 根目录运行以下命令，可取出 `e_006_ether_9-32_0` 第 2000 帧的 1 号分子，共 86 个原子。

```bash
cube-xyz frame2000.mol1 --root runs/e006_9-32_0_transport/data/geometry.h5
```

完整提取段见[控制文件与 MD 流程](workflow.md)。第 2 节说明 GROMACS 的各输入字段，第 4、5 节用小盒数据演示如何读取归档和环境索引。

## 多种分子与独立片段

本页下文的 `$get_dimers_monomers` 示例使用旧的平铺 core 和 v1 归档。对混合体系和含多个片段的大分子，使用 `$get_dimers_monomers_fragments` 与 `wren-geometry/2`。core 文件支持按 TPR 类型名或显式分子编号分组。各分子内非空片段的原子并集用于 dimer 判定，独立片段及其接触另写入 `neighbors/one_fragment`、`neighbors/two_fragment`。同分子 ID 标志为 `same_molecule`，同一个物理分子副本的分子内接触标志为 `intramolecular`。单体和 dimer 的 MM 阈值可分别设置。仓库中的 `examples/fragments/input` 和 `examples/fragments/core.txt` 是可直接运行的两帧混合体系示例。

## 1. 用仓库自带的小盒跑通提取

在 **Cube 仓库根目录**执行以下命令。示例包含两帧 LAMMPS 轨迹、两个 HF 分子，分子编号分别为 7 和 19。所有输入文件都已随仓库提供。

```bash
uv sync --locked --extra workflow
uv run --locked --extra workflow cube examples/lammps/input --plan
uv run --locked --extra workflow cube examples/lammps/input --only get_dimers_monomers --resume
uv run --locked --extra workflow cube-xyz frame0.mol7 --root build/lammps/mol
```

第三条命令产生 `build/lammps/mol/geometry.cube.h5` 和同目录的 `workflow.json`。第四条把原始帧 0 的分子 7 以两原子的 XYZ 写到标准输出。归档保留原始帧号 0、1，对应 LAMMPS timestep 0、200，时间为 0、0.1 ps。每帧都得到一个 `7_19_img_0_-1_0`。在 2 Å 的 MM 阈值下，分子 19 的这个镜像是分子 7 的 MM 邻居。当两个分子一起作为 QM dimer 时，它们都属于 QM 区，因此这个小盒里的 dimer MM 列表为空。

## 2. 控制文件怎样决定读什么、何时执行

### GROMACS 独立提取

把以下内容保存为 `input`。例中 MD 文件在控制文件的上一级目录。所有输入和输出相对路径均以 **控制文件所在目录** 为基准。段名以 `$` 开头，段以 `$end` 结束，允许用 `#` 写行内注释。

```text
$get_dimers_monomers
do = 1
tpr = ../anneal_a.tpr
gro = ../anneal_a_fix.gro
xtc = ../anneal_a.xtc
fragment-file = ../core.txt
frame = -1
frame_step = 20
dimers_cutoff = 6
monomers-qmmm-cutoff = 6
format = hdf5
output = mol
$end
```

**两个阈值控制不同的物理对象。** `dimers_cutoff` 用两边的 core 原子选 dimer，`monomers-qmmm-cutoff` 用两边的全部原子选 MM 环境。后一个参数同时决定 monomer 和 dimer 的环境半径。例如两个分子的侧链接近至 4 Å、core 最近距离为 7 Å，两个阈值都为 6 Å 时，这个分子镜像会进入单体的 MM 列表，但这两个分子镜像不会组成 dimer。

| 公共字段 | 默认值 | 作用 |
|---|---|---|
| `do` | 省略时由调度器决定 | `1` 发起独立请求，`0` 禁用此子模块。 |
| `fragment-file` | 必填 | 一个分子内从 1 开始的局部原子编号，适用于盒中每个分子。例如 `1 2 3 4 5`。支持空白、逗号和 `#` 注释，编号须唯一且不越界。 |
| `frame` | `-1` | `-1` 只取最后一帧。非负整数指定起始原始帧号，从 0 计数。 |
| `frame_step` | `1` | 正整数。从非负起始帧每隔这么多帧取一次，直到轨迹末尾。`frame = -1` 时忽略步长。 |
| `dimers_cutoff` | `6` Å | 入选条件为 core 原子之间的最近距离严格小于该值。 |
| `monomers-qmmm-cutoff` | `12` Å | 入选条件为完整分子之间的最近原子距离严格小于该值。示例显式设为 6 Å。 |
| `format` | `hdf5` | 一次选择一种输出。正式格式为 `hdf5`，兼容模式为 `xyz`。 |
| `output` | `mol` | 目录名生成 `目录/geometry.cube.h5`。也可直接写文件名，如 `results/anneal.wren.h5`。 |

例如一条含 2001 帧的轨迹，`frame = 10`、`frame_step = 10` 会保存原始帧 10、20、…、2000，共 200 帧。若有 46 帧，`frame = 0`、`frame_step = 20` 会保存 0、20、40。旧控制文件的段名 `$get_dimer` 和该段字段 `cutoff` 分别映射到 `$get_dimers_monomers` 和 `dimers_cutoff`。

### 两种 MD 来源各需哪些文件

| 来源 | 必需输入 | 如何确定坐标、编号和时间 |
|---|---|---|
| GROMACS | `tpr`、`gro`、`xtc`、`fragment-file` | TPR 提供键连、元素、质量和电荷；GRO 核对原子数、原子名顺序和残基分组顺序；选中帧的坐标、晶胞和时间来自 XTC。按 TPR 键连片段顺序从 1 分配分子编号。若 GRO 中一个残基对应一个完整片段且顺序和编号一致，两套编号就对应。 |
| LAMMPS | `lammps-data`、`lammps-dump`、`lammps-units`、`element-map`、`fragment-file` | data 使用 `atom_style full`，给出 molecule-ID、atom-ID、类型、电荷、质量和键。保留原 molecule-ID，单个分子内按 atom-ID 递增确定局部顺序。`element-map` 每行形如 `1 H`。dump 是全体系文本 custom dump，含 `id type` 和一个完整的三维坐标组。 |

每次选择一套来源。对 LAMMPS，支持 `real` 和 `metal`，以及三个方向均周期的正交盒或 restricted triclinic 盒。可读 `x y z`、`xs ys zs`、`xu yu zu`、`xsu ysu zsu`。如果 dump 缺少 `ITEM: TIME`，须提供 `lammps-timestep`，表示每个积分步的时间，在 `real` 下单位 fs，在 `metal` 下单位 ps。归档统一使用 ps。完整的 LAMMPS 控制文件见 [examples/lammps/input](https://github.com/YuyiZhu/cube/blob/6b26a9801ad1c620163254463b7da77d971b84af/examples/lammps/input)。

### 由主模块调用，或只运行提取

| 运行意图 | 如何写控制或命令 |
|---|---|
| 单独提取 | 如上例，在子模块中写 `do = 1`。即使所有主模块关闭，也可独立执行。 |
| 让载流子计算使用提取结果 | 在 `$charge-carrier` 段写 `do = 1` 和 `get_dimers_monomers = 1`，保留提取段及其参数，省略提取段内的 `do`。后续需要几何的子模块可接收本次归档。 |
| 使用已有的归档 | 在相应量化段（如 `$one-mol`）给出 `input = mol/geometry.cube.h5`。要避免再次提取，移除独立提取请求，同时将活动主模块的提取选择设为 `0`，或使用只含下游任务的控制文件。 |
| 先看计划，再只运行提取 | `cube input --plan` 查看任务、请求来源及解析后的字段。`cube input --only get_dimers_monomers` 收窄运行范围，仍遵守各段开关。 |

多个入口请求同一个提取任务时，调度器只执行一次。只含子模块且省略 `do` 的旧式控制文件沿用已有的自动调度。若主模块显式请求提取，而提取段写了 `do = 0`，完整流程执行前会报告开关冲突。

## 3. 怎样从一帧得到 monomer、dimer 和各自的 MM

1. **还原完整分子。** 读取本帧坐标和晶胞，根据拓扑键连展开跨边界的分子，保留完整侧链和原子顺序。当前实现要求固定拓扑、各分子有一致的局部元素和原子名/类型顺序，每个分子的拓扑电荷总和满足 `abs(sum(q)) < 0.01 e`。单个 core 文件据此可以应用到所有分子。含独立 Na⁺、对离子或不同分子类型的混合盒超出了当前提取器的适用范围。
2. **为每个完整单体建 MM 表。** 固定中央分子 i 的镜像为 `(0,0,0)`。对每个候选邻居 j 及整分子镜像，计算两分子所有原子对的最短距离。距离严格小于 MM 阈值时，记入 `(j, image, 最近距离)`。同一分子的两个不同镜像是两个环境成员。自己的非零镜像也可能进入小周期盒的 MM 环境。实现会拒绝小于 0.5 Å 的 QM–MM 原子接触。
3. **用 core 选择 dimer。** 对不同分子 i、j 的无序组合，只保留满足 core 最近原子距离阈值的相对镜像。阈值相等时排除；两个 core 的质量中心距离单独保存为描述量。若所选 1–5 号原子组成共轭平面，程序比较这些原子的位置。平面拟合距离、平面夹角均未参与这一判据。
4. **为 dimer 构造 MM 表。** 假设第二个 QM 分子的相对镜像为 `s`。先取 i 的单体 MM 表，再把 j 表内的每个 `(k,t)` 转为 `(k,t+s)`，合并相同的分子和镜像，并保留较小的最近距离。最后移除两个 QM 成员 `(i,0)` 和 `(j,s)`。这样同时保留只接近其中一个 QM 的邻居，以及同时接近两个 QM 的邻居。

晶胞矩阵的三行依次是晶格矢量 a、b、c。对行向量坐标，`镜像位置 = 原位位置 + image @ cell`。因此 `1_8_img_0_-1_0` 表示原位的分子 1 与沿 −b 平移一个晶胞的分子 8；两个分子都在原位时标识为 `1_8`。在三斜盒中应使用完整矩阵。源码先用两个原子组的包围半径和倒晶格矢量长度，算出有限的整数平移范围，再对候选镜像计算精确的最短原子距离。一次平移作用于完整分子。

## 4. HDF5 为什么只存一份坐标，怎样读索引

同一分子可能出现在本帧许多 dimer 和 MM 环境里。`wren-geometry/1` 把坐标按帧和分子只写一次，邻居表保存分子编号、晶胞平移和距离。需要某个簇时，再用这些索引从坐标表拼出几何。分子拓扑只在归档创建时写一次，晶胞会随帧变化。

下表用 F 表示保存的帧数、M 表示分子数、N 表示全盒原子数。R、E 分别表示某一张邻居表中所有帧累计的 QM 行数与 MM 成员数。两张表各有自己的 R 和 E。

| HDF5 路径 | 形状或字段 | 用途 |
|---|---|---|
| `/topology` | `molecule_id[M]`、`molecule_offset[M+1]`、`atom_id`、`global_atom_index`、`atom_name`、`element`、`charge_e`、`bonds` | 将分子编号映射为连续的原子切片。`global_atom_index` 为来源体系的零基原子索引；`bonds` 的端点按归档原子数组从 0 编号。 |
| `/frames` | `id[F]`、`time_ps[F]`、`cell[F,3,3]`、`origin[F,3]`、`pbc[F,3]` | 保存原始帧号、时间、盒信息。LAMMPS 另存 `lammps_timestep[F]`，其归档坐标以该帧盒原点为参考。 |
| `/geometry/positions` | `[F,N,3]` | 每帧的完整单体坐标，单位 Å，保留读取器提供的浮点精度。按单帧和原子区间分块，使用 shuffle、gzip 无损压缩和块校验。 |
| `/neighbors` | `frame_id`、`core_local_atom_numbers_one_based` 及阈值属性 | `frame_id` 与 `/frames/id` 指向同一数据集。属性 `dimer_core_cutoff_angstrom`、`mm_all_atom_cutoff_angstrom` 可直接查到两种阈值。 |
| `/neighbors/monomer` | `frame_ptr[F+1]`、`qm_mol_id[R]`、`mm_ptr[R+1]`、`mm_mol_id[E]`、`mm_image[E,3]`、`mm_min_angstrom[E]` | 每个保存帧、每个完整单体各占一行，因此 R = F × M。MM 成员按分子和镜像标识，行内顺序不表示距离排名。 |
| `/neighbors/dimer` | 同上，`qm_mol_id[R,2]`，另有 `qm_b_image[R,3]`、`core_min_angstrom[R]`、`core_com_angstrom[R]` | 每个入选的分子对镜像占一行。存第二个 QM 分子的镜像，两个 core 的最近原子距离及质量中心距离。 |
| 根属性 | `schema`、`coordinate_unit`、`time_unit`、`trajectory_frame_count`、`provenance`、`fingerprint`、`content_sha256` 等 | 记录格式、原始轨迹总帧数、解析后的参数、输入文件路径与 SHA256，以及校验归档所需的信息。 |

**从原始帧号找到一份几何。** 先在 `frames/id` 查找原始帧号 X 所在的行 f，再在 `topology/molecule_id` 找到分子编号 Y 所在的行 m。读出相邻的两个偏移 `a,b = molecule_offset[m:m+2]`，`positions[f,a:b,:]` 就是 `frameX.molY`。稀疏帧号和不连续的 LAMMPS 分子编号都适用。

**从一帧找到该帧某个 QM 的 MM 成员。** 先在对应表中取 `lo,hi = frame_ptr[f:f+2]`，在 `[lo,hi)` 内按 QM 编号查行 r。找 dimer 时还须匹配 `qm_b_image`。再取 `a,b = mm_ptr[r:r+2]`，同时切片 `mm_mol_id[a:b]`、`mm_image[a:b]` 和 `mm_min_angstrom[a:b]`。两级偏移均从 0 开始，并且是该表内跨帧的绝对偏移。相邻偏移相等表示该帧有零个 dimer，或某个 QM 有零个 MM 成员，取决于读的是哪一级。

在第 1 节的例子中，monomer 的 `frame_ptr = [0,2,4]`，dimer 的 `frame_ptr = [0,1,2]`。因此原始帧 1 的 monomer 占第 2、3 行，dimer 占第 1 行。dimer 的 `mm_ptr = [0,0,0]` 表明这两个 dimer 行的环境都为空。每一行仍可查询。

## 5. 从 Python 调用

以下示例在安装了 `workflow` 依赖的环境中从 Cube 仓库根目录运行，例如将代码存为脚本后使用 `uv run --locked --extra workflow python 脚本名.py`。第 5.1、5.2 节展示两种调用入口；第 5.3、5.4 节读取第 1 节或第 5.1 节生成的归档。

### 5.1 保留控制文件与工作流报告

```python
import json
from pathlib import Path
from cube.workflow.control import load_input
from cube.workflow.runner import run_workflow

control = load_input("examples/lammps/input")
only = ["get_dimers_monomers"]
plan = control.execution_plan(only=only)
print(plan["tasks"])  # ['get_dimers_monomers']

status = run_workflow(control, only=only, resume=True)
if status != 0:
    raise RuntimeError(f"Cube 工作流返回 {status}")

report = json.loads(Path("build/lammps/mol/workflow.json").read_text())
task = report["tasks"]["get_dimers_monomers"]
print(task["archive"], task["frame_count"])
```

`load_input()` 负责路径、类型、参数和开关解析。`execution_plan()` 还检查能否执行所选任务。`run_workflow()` 返回进程式状态码；归档路径和每帧计数在 JSON 报告中。

### 5.2 直接用参数字典提取

```python
from pathlib import Path
from cube.workflow.dimers import extract_dimers_monomers
from cube.workflow.hdf_archive import frame_summary

source = Path("examples/lammps").resolve()
settings = {
    "lammps-data": str(source / "hf.data"),
    "lammps-dump": str(source / "hf.dump"),
    "lammps-units": "real",
    "element-map": str(source / "elements.txt"),
    "fragment-file": str(source / "core.txt"),
    "frame": 0,
    "frame_step": 1,
    "dimers_cutoff": 2.0,
    "monomers-qmmm-cutoff": 2.0,
    "format": ["hdf5"],
    "output": str(Path("build/extraction-guide/hf.wren.h5").resolve()),
}
archive = extract_dimers_monomers(settings, resume=True)
print(archive)  # pathlib.Path
for row in frame_summary(archive):
    print(row["frame"], row["time_ps"], row["molecule_count"], row["dimer_count"])
# 0 0.0 2 1
# 1 0.1 2 1
```

直接调用时须提供已解析的参数类型。帧号和步长为整数，阈值为数字，`format` 为列表，文件路径为字符串。它执行提取并返回输出路径，不经过主模块路由，也不写 `workflow.json`。已有控制文件时也可直接传入 `load_input(path).sections["get_dimers_monomers"]`（该段须处于活动状态）。对于 GROMACS，把四个 LAMMPS 专用字段替换为 `tpr`、`gro`、`xtc`，保留 `fragment-file` 等公共字段。

### 5.3 随机读取单体，重建一个 dimer

```python
from pathlib import Path
from cube.workflow.frame_geometry import indexed_xyz, pair_geometry
from cube.workflow.hdf_archive import monomer_xyz, read_frame

archive = Path("build/lammps/mol/geometry.cube.h5")
xyz = monomer_xyz(archive, frame=0, molecule=7)
assert xyz == indexed_xyz(archive, "frame0.mol7")
print(xyz)  # 完整 XYZ 文本，可用 Path(...).write_text(xyz) 导出

frame = read_frame(archive, frame=0)
monomers = {mol["id"]: mol for mol in frame["monomers"]}
pair = next(p for p in frame["dimers"] if p["id"] == "7_19_img_0_-1_0")
geometry = pair_geometry(pair, monomers, frame["lattice_angstrom"])
print(geometry["id"], geometry["elements"], geometry["atom_count_a"])
# 7_19_img_0_-1_0 ['H', 'F', 'H', 'F'] 2
```

`monomer_xyz()` 只取所选分子的原位坐标切片。`read_frame()` 读取整帧，把单体坐标减去该分子的几何中心，中心另存于 `transport_position_angstrom`。在这个面向量化的字典里，分子 ID 为字符串。`pair_geometry()` 恢复原位、平移 B，再将整个 dimer 一起居中；原子按 A 后 B 排列，可按 `atom_count_a` 拆分。多帧归档调用 `read_frame()` 时须指定原始帧号。要得到完整 MM 成员，读取下一节的邻居表。

### 5.4 读取单体或 dimer 的 MM 编号、镜像、距离和原位几何

下面的函数是可直接复制的 **h5py 调用示例**。一个 QM 编号表示单体；两个 QM 编号按归档 A、B 顺序给出，再用 `b_image` 指定 B 的镜像。返回每个 MM 分子的编号、整数镜像和到最近 QM 原子的距离。

```python
import h5py
import numpy as np

def mm_members(h, frame_id, qm_ids, b_image=(0, 0, 0)):
    qm_ids = tuple(qm_ids)
    if len(qm_ids) not in (1, 2):
        raise ValueError("qm_ids 应包含一个或两个分子编号")
    frame_ids = h["frames/id"][:].tolist()
    f = frame_ids.index(frame_id)
    kind = "monomer" if len(qm_ids) == 1 else "dimer"
    table = h[f"neighbors/{kind}"]
    lo, hi = table["frame_ptr"][f:f+2]
    ids = table["qm_mol_id"][lo:hi]
    if kind == "monomer":
        matches = ids == qm_ids[0]
    else:
        matches = np.all(ids == qm_ids, axis=1)
        matches &= np.all(table["qm_b_image"][lo:hi] == b_image, axis=1)
    indices = np.flatnonzero(matches)
    if len(indices) != 1:
        raise KeyError((frame_id, qm_ids, b_image))
    row = int(lo) + int(indices[0])
    a, b = table["mm_ptr"][row:row+2]
    return [(int(m), tuple(map(int, image)), float(d))
            for m, image, d in zip(table["mm_mol_id"][a:b], table["mm_image"][a:b],
                                   table["mm_min_angstrom"][a:b], strict=True)]

with h5py.File("build/lammps/mol/geometry.cube.h5", "r") as h:
    neighbors = mm_members(h, 0, (7,))
    print(neighbors)  # [(19, (0, -1, 0), 1.38293...)]
    print(mm_members(h, 0, (7, 19), (0, -1, 0)))  # []

    # 取上述单体的第一个 MM 邻居，让它与原位 QM 处于同一坐标系
    molecule, image, distance = neighbors[0]
    f = h["frames/id"][:].tolist().index(0)
    m = h["topology/molecule_id"][:].tolist().index(molecule)
    a, b = h["topology/molecule_offset"][m:m+2]
    mm_xyz = h["geometry/positions"][f, a:b] + np.asarray(image) @ h["frames/cell"][f]
    mm_charges = h["topology/charge_e"][a:b]
    print(mm_xyz.shape, mm_charges.shape)  # (2, 3) (2,)
```

这里得到的是归档原位坐标系下的 MM 几何。若给已经居中的 QM 几何配套使用，须从这些 MM 坐标中减去**同一个** QM 中心。对大量查询，可在打开文件后缓存帧号和分子编号到数组行号的映射。

**在实际 GROMACS 归档上核对。** 对用 `anneal_a.xtc` 生成的 `mol/anneal.wren.h5`，两个提取阈值均为 6 Å。原始帧 2000 中，单体 1 的环境有 22 个 MM 分子镜像；分子 1 与分子 8 的 −b 镜像构成的 dimer 有 172 个 QM 原子和 36 个 MM 分子镜像。沿用上面定义的函数可复核这两个环境的大小。此例使用该材料的归档文件。

```python
with h5py.File("mol/anneal.wren.h5", "r") as h:
    print(len(mm_members(h, 2000, (1,))))                # 22
    print(len(mm_members(h, 2000, (1, 8), (0, -1, 0))))  # 36
```

## 6. 能给下游程序产生什么输入

| 用途 | 提供给下游的输入 | 怎样取得 |
|---|---|---|
| Cube 单体及 dimer 量化 | 单体的元素和坐标，或按 A/B 顺序组装的周期 dimer | 在 `$one-mol` 或 `$two-mol` 中填 `input = mol/geometry.cube.h5`，工作流遍历归档中的帧。提取本身只准备几何，轨道、检查点和转移积分由量化模块生成。 |
| 外部单体程序 | 标准单体 XYZ；Gaussian 气相单点的 GJF | 例如 `cube-xyz frame0.mol7 --root build/lammps/mol -o mol7.xyz`，再运行 `xyz2gjf mol7.xyz mol7.gjf`。也可用 `xyz2gjf frame0.mol7 mol7.gjf --root build/lammps/mol` 直接转换。 |
| 冻结环境的重组能 | 中央 QM 分子、完整 MM 分子镜像、原子电荷；采用原力场 LJ 时还需要力场数据 | `$reorganization-energy` 可指定归档为 `input`。现有 `mm-source = manifest` 路线会核验并重读原 MD 来源；`mm-vdw = tpr` 所需的原子对 LJ 参数来自原始 GROMACS TPR。HDF5 中的电荷和键不足以还原整套 LJ 参数。 |
| 外部 QM/MM 程序 | `coordinates.extxyz`（含 QM/MM 标签和冻结信息）、`topology.json`、`export.json`；启用 LJ 时另有 `forcefield.json` | 对 GROMACS 单体簇，可从仓库根目录运行 `python scripts/export_qmmm_cluster.py mol/anneal.wren.h5 --frame 2000 --molecule 1 --cutoff 6 --output exported-mol1`。输出目录须为新目录；加 `--lj` 可导出 LJ 参数，需要原 TPR 及可用的 `gmx`。 |
| cube-view 可视化 | 同一份 `.wren.h5` | 在 cube-view 仓库中运行 `uv run --locked --extra hdf5 cube-view /绝对路径/geometry.cube.h5`。选择帧、monomer 或 dimer，按阈值显示邻居。显示阈值在归档 MM 阈值内时读索引，超过时用本帧坐标重新搜索。 |

如需旧版输出布局，显式使用 `format = xyz`。每帧子目录含 `monomers.zip`、`dimers.csv`、`clusters.csv` 和 `manifest.json`；多帧另写 `frames.json`。`clusters.csv` 是旧格式的历史文件名，正式 HDF5 使用 `neighbors/monomer`。

## 7. 源码路径与实现顺序

下表中的路径均相对于 Cube 仓库根目录，链接指向本文对应的实现。顺着前五行阅读，可从命令入口追到 HDF5 的实际写入位置。

| 源码位置 | 入口与职责 |
|---|---|
| [src/cube/workflow/cli.py](https://github.com/YuyiZhu/cube/blob/v0.1/src/cube/workflow/cli.py) | `main()` 接受 `input`、`--plan`、`--only`、`--resume`，调用控制解析与运行器。 |
| [src/cube/workflow/control.py](https://github.com/YuyiZhu/cube/blob/v0.1/src/cube/workflow/control.py) / [calculations.py](https://github.com/YuyiZhu/cube/blob/v0.1/src/cube/workflow/calculations.py) | `load_input()` 解析段、检查文件并将字段转成数值或绝对路径。`route_sections()` 汇合主模块与独立子模块请求，`WorkflowInput.execution_plan()` 检查依赖和显式开关冲突。 |
| [src/cube/workflow/runner.py](https://github.com/YuyiZhu/cube/blob/v0.1/src/cube/workflow/runner.py) | `run_workflow()` 发起提取并写报告。`_dataset_sources()` 将同一 HDF5 展开为带原始帧号的引用，供后续任务逐帧读取。 |
| [src/cube/workflow/dimers.py](https://github.com/YuyiZhu/cube/blob/v0.1/src/cube/workflow/dimers.py) / [lammps.py](https://github.com/YuyiZhu/cube/blob/v0.1/src/cube/workflow/lammps.py) | `extract_dimers_monomers()` 计算输入哈希并按格式分派。`_trajectory()` 为两种 MD 来源提供共同读取接口；`LammpsTrajectory` 索引文本 dump 的帧位置。|
| [src/cube/workflow/neighbors.py](https://github.com/YuyiZhu/cube/blob/v0.1/src/cube/workflow/neighbors.py) | `contact_images()`、`_mm_shells()`、`dimer_shell()` 分别处理周期接触、单体环境、dimer 环境合并，HDF5 和 XYZ 输出共用这些算法。 |
| [src/cube/workflow/hdf_archive.py](https://github.com/YuyiZhu/cube/blob/v0.1/src/cube/workflow/hdf_archive.py) | `write_archive()` 逐帧处理。首个选中帧建立公共拓扑、坐标数组和两张邻居表；`_write_frame()` 写坐标与接触，`_write_rows()` 追加绝对偏移及 MM 成员。读端提供 `frame_summary()`、`monomer_xyz()`、`read_frame()`。 |
| [src/cube/workflow/frame_geometry.py](https://github.com/YuyiZhu/cube/blob/v0.1/src/cube/workflow/frame_geometry.py) | `indexed_xyz()` 根据 `frameX.molY` 取单体；`load_frame()` 统一读取 HDF5 和旧清单；`pair_geometry()` 重建两分子几何。 |
| [src/cube/workflow/embedding.py](https://github.com/YuyiZhu/cube/blob/v0.1/src/cube/workflow/embedding.py) / [scripts/export_qmmm_cluster.py](https://github.com/YuyiZhu/cube/blob/6b26a9801ad1c620163254463b7da77d971b84af/scripts/export_qmmm_cluster.py) | 由原始轨迹和拓扑构造冻结环境，或导出外部程序可读的分区坐标、拓扑和可选力场文件。 |
| [tests/test_hdf_archive.py](https://github.com/YuyiZhu/cube/blob/6b26a9801ad1c620163254463b7da77d971b84af/tests/test_hdf_archive.py) / [tests/test_lammps_extraction.py](https://github.com/YuyiZhu/cube/blob/6b26a9801ad1c620163254463b7da77d971b84af/tests/test_lammps_extraction.py) | 用三斜盒和不连续的分子编号核对周期镜像和距离，并覆盖空环境、多帧、归档复用与错误输入。 |

**重复运行。** 首次运行逐帧写临时文件，计算并保存内容校验值，关闭完整归档后才发布到目标路径。目标已存在时，普通运行报错；`--resume` 或 API 的 `resume=True` 校验输入、选帧、格式与内容后复用完整产物。调整 core、阈值或选帧时，为新归档指定新的 `output`。中断后重新运行会从头构建尚未发布的归档。
