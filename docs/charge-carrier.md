# Charge-carrier：控制文件到静态 KMC

从参数网络或量化结果构建静态快照，用经典非绝热 Marcus 速率推进独立单载流子轨迹。支持零场和均匀有限场，CPU 与 GPU 共用同一套速率、观测和分析约定。

## 主模块

```text
$charge-carrier
do = 1
get_dimers_monomers = 1
one-mol = 1
two-mol = 1
reorganization-energy = 1
kmc = 1
$end
```

字段决定本主流程调用哪些子模块；1 请求，0 跳过，省略保留旧自动调度。相应模块仍需自己的设置段。关闭前处理后，下游必须有明确的已有输入；配置缺失在科学计算前报错。子模块自身 `do=1` 是独立请求，因此主模块的 `one-mol=0` 不会取消独立单体请求。子模块明确 do=0 而主流程显式请求 1 时报告冲突。根 `input` 默认开启独立结构提取。只计算已有网络时可使用下面的最小算例。

主模块只请求参数准备、没有 KMC 任务时，仍报告 prepared / kmc_not_requested，退出码 2。只有 KMC 与指定统计诊断完成才报告载流子 completed；欠采样报告 partial。不会把量化准备成功当成迁移率完成。

## 不运行量化的完整示例

```bash
uv sync --locked --extra transport
uv run --extra transport cube examples/charge-carrier/input --plan
uv run --extra transport cube examples/charge-carrier/input --check
uv run --extra transport cube examples/charge-carrier/input
uv run --extra transport cube examples/charge-carrier/input --resume
```

该例将四个前处理开关置 0、kmc 置 1，读取合成一维周期链。空穴／电子各 512 条轨迹，和解析 D=k a² 对照。参数没有材料测量含义。需要完整 MD/量化链时使用 workflow 和对应 GPU 量化 extra。

`$kmc` 可在全部主模块全关时通过自身 `do=1` 独立运行，沿用同一实现。

## KMC 设置

```text
$kmc
# do = 1
input = charge-network.json
output = results/charge-carrier
backend = python
carriers = hole,electron
temperature = 300
electric-field-v-m = 0,0,0
duration = 1e-9
# electron-duration = 2e-9
# hole-duration = 5e-10
# trap-sites = Na1,Na2
# capture-start = outside
# capture-duration = 2e-11
# capture-trajectories = 8192
trajectories = 128
samples = 51
seed = 42
max-events = 1000000
fit-start = 0.5
relative-tolerance = 0.25
trace-trajectories = 3
exact-max-sites = 512
$end
```

温度用 K，时间用 s。可用 `electron-duration` 和 `hole-duration` 分别覆盖对应通道的时长。每个通道内各轨迹的目标时长相同。每条轨迹达到 `max-events` 而时间未到时标为截断，未观测位移以 NaN 保存。两个后端均用补偿求和推进时钟，恰在截止时刻的事件计入结果。

`samples` 至少 5，`fit-start` 在 0 与 0.9 之间。轨迹少于 4 条、存在截断，或有周期输运路径却缺少扩散信号时，结果标为 `partial`。若晚窗与主拟合窗重合，请增加 `samples`。例如 `samples=5` 且 `fit-start=0.5` 时两个窗口都只剩末尾三个点。

`relative-tolerance` 同时检查轨迹 jackknife 的 1.96 倍标准误范数相对值、晚窗斜率相对变化，以及有解析参照时的 `reference_relative_error = ‖D − Dref‖F / ‖Dref‖F`。未定义的相对误差写为 `null`。若报告 `reference_mismatch`，需检查轨迹是否长到足以跨过慢通道。数值诊断通过后，仍需检查尺寸、形貌和采样时长的影响。

## 陷阱统计

在网络中显式提供可占据的局域态、位点自由能和跃迁通道，再用 `trap-sites = Na1,Na2` 指定已有位点。每帧必须包含这些 ID，至少保留一个组外位点。多个 ID 合为一组，仅跨组事件计为俘获或释放。它不会把 MM 点电荷自动转换为电子位点。

在 `carriers.<通道>.trap_statistics` 中，`stationary` 给出稳态驻留和单向通量，`sampled` 给出所有轨迹实际计数与停留时间。查看 `exchange_sampling` 确认两个方向是否都被采到。即使扩散拟合通过，稀有的陷阱交换也可能采样不足。见[可运行的对照及公式](../examples/charge-carrier/traps/README.md)。

若关心注入后首次进入陷阱组的时间，可另设 `capture-start = outside`，按组外条件稳态分布注入。也可以设 `capture-start = site:A` 从指定组外位点开始。`capture-duration` 和 `capture-trajectories` 省略时沿用主轨迹的时限（秒）和条数。独立随机流不改变主输运。`first_capture`、`*_first_capture.csv` 和 `*_first_capture.npz` 包含统计、时间曲线和逐次结局。步数上限导致未知结局时查看比例上下界。[从完整控制文件到解析验证](site/first-capture.md)

`--check` 检查已有网络的通道、速率和连通性。自动组网时会核对归档来源，读取带内容摘要的 HDF5 时校验内容，防止量化结果覆盖显式给定的外部参数文件。缺少摘要的历史几何请另查来源。

使用 `input` 读取网络时，Cube 直接使用各位点的 `free_energy_ev`。此时请移除
`site-energy-model`、`site-energies`、`manifest`、`couplings` 和 `reorganization`。
需要更换位点能模型时，按下方示例重新组网。材料 KMC 的 backend 支持 python 和 gpu，四语言通用 KMC1 核心仍可独立使用。

独立运行的工作流报告保存在控制文件旁的 `cube-results/workflow.json`。
本次包含提取任务时，报告与提取清单或 HDF5 归档同目录。请勿将控制文件或输入数据放在报告路径。
Cube 只会替换该位置的旧工作流报告，检测到输入冲突、符号链接或其他文件就停止。

## 参数网络格式

见 [完整合成网络](../examples/charge-carrier/chain.json)。`schema=cube-charge-network-1`：

- `lattice_angstrom`：3×3，行向量为 a、b、c，有限右手非退化晶胞。
- sites：唯一 id、材料坐标中的 position_angstrom、各载流子的 free_energy_ev。
- pairs：唯一 id、source/target、三个整数 image、各载流子的 coupling_ev 与 reorganization_ev。

每个 pair 是一个无向周期通道，程序生成正反两条边；不要重复提供反向 pair。允许同一对位点不同镜像与自镜像。位移 `r_j-r_i+image@cell` 以 m 累积。缺失耦合不是 0；非连通正速率网络需先显式选择连通组分，避免未定义初态组分权重。当前不自动删除位点或补耦合。

位点能是该载流子形成的自由能**模型**，不是自动读取的 HOMO/LUMO 能。显式 uniform 必须在网络中写零值，或在量化组网中指定 uniform，不能依赖隐含填零。成对重组能可写为 `{"forward":0.25,"reverse":0.35}`（eV），分别对应本记录的 source→target 和反向。标量输入表示两向共用。参见 [VOTCA 的输运理论](https://www.votca.org/xtp/transport_theory.html) 与本仓库 [符号契约](research/transport-theory.md)。

## 本次／已有量化结果到网络

默认使用本次提取的 manifest、`$two-mol` 的 `transfer_integrals.csv` 和
`$reorganization-energy` 的完整四点 JSON。自动组网时，提供计算结果的模块须覆盖
`$kmc` 请求的每种载流子。Cube 在开始量化前检查通道，组网时核对各模块所用
单帧清单或 HDF5 归档的 SHA-256 及帧号。相同帧号来自不同归档时也会拒绝混用。
如需使用单独的 XYZ 或 QM/MM 簇计算的重组能，请先完成计算，再按下例提供索引。

```text
$kmc
manifest = mol/frame2000/manifest.json
couplings = mol/frame2000/qc/two-mol/transfer_integrals.csv
reorganization = reorganization-index.json
site-energy-model = four-point-adiabatic
pair-reorganization-model = four-point-directional
output = results/charge-carrier
$end
```

reorganization-index.json 内容为 `{"1":"path/1/reorganization.json","2":"path/2/reorganization.json"}`，其中路径相对该索引文件。couplings 使用 cube 输出列 dimer、mol_i、mol_j、VH_meV、VL_meV；dimer 与镜像必须逐项对应 manifest。所有所需通道／位点参数必须完整。

当重组能 JSON 含 `input.atoms` 且清单提供单体坐标时，Cube 比对初始 QM 原子的元素、顺序和坐标。
整体平移不影响匹配，移除平移后每个坐标分量允许相差 `1e-5 Å`。核对过的单体数见
`network.json` 的 `provenance.reorganization_geometries_checked`。
旧记录缺少原子信息时仍按编号读取。外部 CSV 和索引无法单凭编号证明来自同一帧，
请另行核对外部数据的来源和 MM 环境。

重组能模块还会在每帧的重组能输出根目录生成 `hole.csv` 和 `electron.csv`（只生成
`carriers` 请求的通道）。例如默认位置为 `mol/frame2000/reorganization/hole.csv`，
每个分子一行，`mol` 对应 manifest 的分子 ID；直接输入 XYZ 时使用文件名标识。
自定义 `output` 时表格放在该目录，多帧则分别放在其中的 `frameNNNN` 目录。

```csv
mol,E0_R0,Eq_R0,Eq_Rq,E0_Rq,charged_relaxation,neutral_relaxation,total
```

四点能量 `E0_R0`、`Eq_R0`、`Eq_Rq`、`E0_Rq` 单位为 **Hartree**；
`charged_relaxation`、`neutral_relaxation`、`total` 单位为 **eV**。
其中 `charged_relaxation = (Eq_R0 - Eq_Rq) × Hartree转eV系数`，
`neutral_relaxation = (E0_Rq - E0_R0) × Hartree转eV系数`，`total` 为两项之和，即重组能。
CSV 表头保持上述格式，不插入单位行；`workflow.json` 的 `csv` 和 `csv_units` 同时记录路径及单位。
每完成一个分子更新汇总，`--resume` 复用结果时也会重建表格。表格仅包含本次选择中完成的分子；
运行失败或尚未完成时可能只有部分行，整体完成状态以 `workflow.json` 为准。
完整的四点 JSON、优化结构、日志和检查点继续保存在各分子子目录，供审计和 KMC 读取。

site-energy-model 可选 uniform、four-point-adiabatic 或 dos。four-point-adiabatic 使用 `Eq(Rq)-E0(R0)` 近似形成自由能。dos 按帧、时间与分子 ID 读取位点表，空穴取 IE，电子取 −EA。

从 i 到 j 的四点内重组能为 `neutral_relaxation_i + charged_relaxation_j`。默认 four-point-directional 分别将两个方向的重组能传入 Marcus 式，用于实际轨迹。显式 four-point-mean 可复算采用平均值的平衡 KMC。four-point-equivalent 额外要求两向在 rtol=1e-4、atol=1e-6 eV 内一致。来自四点的网络另写逐方向 `*_xtp_rates.csv`，包含 XTP 原始方向速率与实际抽样速率。冻结 MM 模型的外球松弛取零。[公式、符号与跨软件数值验证](site/charge-carrier-xtp.md)

新提取清单保存 transport_position_angstrom。旧单体已居中，不能用其 XYZ 均值重建材料位点；仅在原始 MD 的来源哈希一致时重读原坐标。为避免误用旧缓存，提取指纹版本更新为 3；可使用新输出目录重新提取，或跳过提取并指定已有清单及可核实 MD 来源。

多帧本次流程逐帧匹配量化结果，每帧独立 KMC，输出到 frameNNNN。不能把多个快照当作同一条动态轨迹拼接。外部单个耦合/重组索引配多帧不自动复用，须逐帧运行或由本次工作流提供逐帧结果。

## 输出和解释

result.json 保存输入／实现哈希、模型范围、轨迹事件数、正反速率诊断、周期输运秩、张量与收敛状态。另写：

- network.json：归档参数网络；`*_rates.json`：定向速率与 eV ΔG。
- `*.kmc`：SI 单位 KMC1 图，可供原四语言通用程序读取。
- `*_traces.json`：指定前几条轨迹，包含事件、位点、未折回位移及终止观测。
- `*_samples.npz`：等物理时间采样；截断后未知位置为 NaN，不用于迁移率拟合。
- `*_observations.csv`：均值和中心化协方差。

有限时间扩散由中心化位移协方差斜率的一半得到，轨迹间 jackknife 给出标准误。方向速率或有限场模型从网络稳态起步，微分迁移率取稳态漂移对外电场在指定场强处的导数，结果见 `carriers.<通道>.mobility.tensor_cm2_Vs`。有限场还报告扣除零场漂移的纵向割线迁移率。该响应来自主方程，轨迹抽样误差属于扩散估计。零场对称重组能模型另有 Einstein 迁移率。

位点数在 exact-max-sites 以内时另输出渐近扩散参照。该上限不限制方向模型的弱场迁移率。周期回路平移秩为 0 时长时扩散和迁移率为零，短时拟合保存在 `estimate.finite_window_fit`。

`--resume` 复用同一输入和实现已经结束的 `completed` 或 `partial` 结果。程序核对输入指纹、报告摘要、通道、必需文件清单及每个文件的哈希。这些校验用于发现损坏或遗漏。旧版报告、延长时长或更换实现时请换新输出目录重新运行。`partial` 的退出码为 2，需要检查具体原因。
