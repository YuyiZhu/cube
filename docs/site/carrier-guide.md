# 从输入到迁移率

第一次使用时，先跑一条已知解的周期链。这样可以只检查 KMC 的单位、网络和统计量，再接入自己的分子数据。

## 先选入口

| 手头的数据 | 建议入口 | 会运行的主要任务 |
|---|---|---|
| 自定义事件及速率，或 `KMC1` 文件 | [通用事件引擎](kmc-core.md) | 事件选择和物理时间推进 |
| 位点能、电子耦合、重组能与晶胞 | `$kmc` 的 `input` | 构建跳跃率和计算输运 |
| 已提取的几何、耦合 CSV、重组能索引 | `$kmc` 的 `manifest` 等字段 | 对齐每个位点及周期镜像，组网后计算 |
| MD 轨迹、拓扑和片段定义 | `$charge-carrier` | 按开关运行提取、量化、重组能与 KMC |
| 有机位点之外，还明确提供了可接收电子的离子态 | [陷阱与首次俘获](first-capture.md) | 稳态驻留、首次进入和迁移率对照 |

## 第一次运行

在含 `pyproject.toml` 的 Cube 源码目录执行。只需要 Python 3.11 或更新版本以及 uv。本节无需显卡和量化软件。

```bash
uv sync --locked --extra transport
uv run --no-sync cube examples/charge-carrier/input --plan
uv run --no-sync cube examples/charge-carrier/input --check
uv run --no-sync cube examples/charge-carrier/input
```

`--plan` 用于查看各模块的调用关系，可检查未配齐的流程。`--check` 还会检查执行所需的上游模块和通道。给定完整 KMC 网络时，它会读取网络并检查参数、连通性和速率。两者都不启动轨迹、量化或 GPU，也不生成结果目录。只有执行时才读取实际 MD 帧和检查按帧生成的产物。

本例的 `check.kmc.electron` 应报告 1 个位点、2 条正速率通道和周期输运秩 1。虽然只有一个位点，向左右相邻晶胞跳跃仍可产生沿 x 轴的长程扩散。

```{literalinclude} ../../examples/charge-carrier/input
:language: text
:caption: examples/charge-carrier/input
```

控制文件中的相对路径以该控制文件所在目录为基准。复制算例时同时复制网络文件并核对 `output`。仓库根目录的 {download}`完整 input 模板 <../../input>` 预设为提取 MD 帧，直接运行需要准备自己的输入数据。

## 读懂结果

从仓库根目录运行下列代码，先看电子沿 x 的结果。数组下标 `[0][0]` 表示 xx 分量。此处使用零场、正反向重组能相同的模型。

```python
import json
from pathlib import Path

root = Path("build/charge-carrier/chain")
result = json.loads((root / "result.json").read_text())
electron = result["carriers"]["electron"]
fit = electron["estimate"]
print(electron["status"], fit["reason"])
print("rank", electron["periodic_transport_rank"])
if "einstein_mobility_tensor_cm2_Vs" in fit:
    print("µxx (cm²/V/s)", fit["einstein_mobility_tensor_cm2_Vs"][0][0])
print("relative error", fit.get("reference_relative_error"))
```

| 文件或字段 | 怎么用 |
|---|---|
| `network.json` | 确认实际使用的位点、输入单位与重组能模型。 |
| `electron_rates.json` | 逐方向核对位点、镜像、能差、场功和速率。缺数据不能以零耦合代替。 |
| `electron_samples.npz` | `time_s` 为观测时间，`displacement_m` 为轨迹 × 时间 × xyz 的展开位移。 |
| `electron_traces.json` | 检查详细事件。默认只保留前几条轨迹，位点从 0 编号，名称查 `site_ids`。 |
| `electron_observations.csv` | 检查拟合时间段内的位移协方差是否近似线性。轨迹被截断或少于 4 条时可能没有该表。 |
| `estimate` | 轨迹统计与收敛诊断。查看 `status` 和 `reason` 后再解释张量。 |
| `exact_reference` | 在给定网络上解主方程得到的渐近扩散参照。因规模或数值条件跳过时，查看 `reason`。 |

### 哪个数是迁移率

- **零场且每条边正反使用相同重组能**。可看 `estimate.einstein_mobility_tensor_cm2_Vs`。本例 x 方向的解析值约为 0.02375 cm²/(V·s)。用 `exact_reference` 中的同名字段对照。
- **方向重组能或有限场**。看 `mobility.tensor_cm2_Vs`，这是指定电场处的微分迁移率。非零电场另有沿场割线值 `mobility.longitudinal_secant_cm2_Vs`。详见[电场与电解质](field-and-electrolyte.md)。
- **周期输运秩为零**。有限簇内可以跳跃，位移有界，长时扩散为零。瞬态拟合只保存在 `estimate.finite_window_fit`。检查周期镜像、截断距离和零耦合通道。

## 换成自己的网络

```{literalinclude} ../../examples/charge-carrier/chain.json
:language: json
:caption: examples/charge-carrier/chain.json
```

1. 把三个晶格矢量依次写入 `lattice_angstrom` 的三行。位点的 `position_angstrom` 也用 Å，晶胞需为右手系。
2. 给每个位点唯一 ID。每个请求的载流子通道都要有 `free_energy_ev`。同一通道所有值要用同一个能量参考。等能假设请显式填零。
3. 每对通道只写一次。目标位置是 `target` 的坐标加 `image` 对应的晶格平移。例子中 `[1,0,0]` 是沿 a 方向的下一晶胞。程序自动补反向通道，重复写反向边会报错。
4. `coupling_ev` 和 `reorganization_ev` 都用 eV。给定 8 meV 时填 0.008。一个标量表示两向共用的重组能，分方向时用含 `forward` 和 `reverse` 两个正值的对象。对模型与四点组合有疑问时查阅[方向速率说明](charge-carrier-xtp.md)。
5. 仅计算电子时设置 `carriers = electron`。读取网络时，移除 `site-energy-model`、`site-energies`、`manifest`、`couplings` 和 `reorganization`。对只含标量重组能的网络，移除模板的 `pair-reorganization-model` 行。

## 从 MD 到量化再到 KMC

从完整模板开始，先执行 `uv sync --locked --extra workflow --extra transport`。GPU 量化还需要 `--extra quantum-cuda13`，GPU 轨迹则使用 `--extra transport-cuda13`。同一次同步中写齐所需的 extra，之后用 `uv run --no-sync` 保持环境。

1. **选帧与片段**。按[结构提取](get-dimers-monomers.md)设置轨迹、拓扑、片段和截断半径。可先选 `frame = -1` 跑末帧。dimer 依据 core 原子最近距离，完整 MM 环境使用两分子全部原子的最近距离。
2. **试运行提取**。保留提取段的 `do = 1`，关闭其他独立任务。核对分子 ID、分子数、晶胞与接触对。带内容摘要的 HDF5 被修改后请从原始结构重新提取。无摘要的旧档需要另查来源。
3. **计算电子参数**。打开 `$charge-carrier` 及所需子模块。确保 `$two-mol`、`$reorganization-energy` 覆盖 `$kmc` 所需的通道。单体和 dimer 应采用一致的电子结构设置。模板中有 GPU 量化选项，纯 CPU 要逐段改成 `qc-engine = pyscf` 并核对资源预算。先验证小样本的 SCF 与优化收敛，再扩到所有位点。
4. **组网**。自动组网要让量化和 KMC 读取同一帧、同一来源。已有外部结果时可改用下方独立控制文件。多帧计算分开解释，不能把独立快照当作一条时间演化轨迹。
5. **检查假设**。对自己的材料要独立检查位点能定义、耦合方向、重组能、尺寸与不同快照的收敛。冻结 MM 不会自动给出环境的外球重组能。

```text
$kmc
do = 1
carriers = electron
manifest = frame2000/manifest.json
couplings = frame2000/transfer_integrals.csv
reorganization = frame2000/reorganization-index.json
site-energy-model = four-point-adiabatic
pair-reorganization-model = four-point-directional
output = results/frame2000
$end
```

此段用的是单帧路径示意。`reorganization-index.json` 用分子 ID 映射到该分子的四点结果，例如 `{"1":"reorganization/1.json","2":"reorganization/2.json"}`。相对路径以索引所在目录为基准。不要把四点汇总 CSV 当成这个索引。缺少原子记录的旧结果无法校验几何，外部文件还需确认电荷、冻结环境和能量参考一致。

## 结果不收敛时

| 表现 | 优先检查 |
|---|---|
| `no_diffusion_signal` | 查看总事件数和位移变化。延长时长，检查单位、慢通道、陷阱和下溢。 |
| `reference_mismatch` | 局部来回跳跃可能已采足，跨胞慢事件仍很少。增加时长并比较不同窗口。 |
| `insufficient_samples_for_late_window` | 增加 `samples` 以分开两个时间窗口。建议从 51 开始。 |
| `increase_duration_or_trajectories` | 查看 `relative_95ci_norm` 和 `late_window_relative_change`，按误差来源增加轨迹数或时长。 |
| `event_cap_reached` | 检查时长与速率的数量级，再提高 `max-events`。先确认是输运还是独立首次俘获触发上限。 |
| `ill-conditioned stationary system` | 相差悬殊的速率使稳态解不可靠。核对异常位点、单位、连接和能量差，避免随意删除慢通道。 |

`relative-tolerance` 同时用于相对统计误差、晚窗变化和有解析参照时的相对张量偏差。三个量按张量的 Frobenius 范数计算。不要为取得成功状态而放宽阈值。

`cube input` 返回 0 表示请求的工作流完成。运行错误通常返回 1，材料计算的 `partial` 或仅准备了上游参数的 `prepared` 会返回 2。命令行用法错误也可能返回 2，请同时看标准错误和 `workflow.json`。用 `--resume` 会校验输入与实现指纹、结果摘要、产物清单和文件哈希。它复用已结束的任务，包括已结束的 `partial`。要改参数或延长采样，请使用新输出目录。
