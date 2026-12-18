# 在单载流子 KMC 中区分静电效应和电子俘获

这个算例回答一个可检验的问题。如果允许电子离开原有输运通道，进入一个只能原路返回的局域态，沿链迁移率会变多少？

**Na1 是示意标签。** 下面用假设参数检验模型和代码。真实材料中是否存在 Na 局域电子态、这种态有多稳定以及如何与周围分子耦合，需要另行计算。

## 从 A 注入后，20 ps 内能否进入 Na1

```bash
uv run --locked --extra transport cube examples/charge-carrier/traps/input-capture --check
uv run --locked --extra transport cube examples/charge-carrier/traps/input-capture
```

[注入算例](input-capture)另用独立随机流追踪首次到达。8,192 条轨迹中有 5,645 条在 20 ps 内进入，抽样值 68.91%，解析值 69.19%。结果在 `build/charge-carrier/traps/capture/`。用 [首次俘获教程](../../../docs/site/first-capture.md) 比较不同时间的进入概率和瞬时占据。

## 跑两次，再比较

在 Cube 仓库根目录运行以下命令。两个控制文件都独立启用 `$kmc`，不调用量化软件。

```bash
uv run --locked --extra transport cube examples/charge-carrier/traps/input-host
uv run --locked --extra transport cube examples/charge-carrier/traps/input
uv run --locked --extra transport python examples/charge-carrier/traps/compare.py
```

两次计算都在 300 K、零场下使用 2048 条独立电子轨迹，每条 2 ns，随机种子为 42。结果分别在 `build/charge-carrier/traps/{host,explicit}/result.json`。用相同参数复用已结束的任务时在前两条命令末尾加 `--resume`。改变参数后请更换两个输出目录，并把新目录的路径依次作为 `compare.py` 的两个位置参数。

- [对照组](input-host)读取[周期链](../chain.json)。每个晶胞只有位点 A，电子可向左右相邻晶胞跳跃，间距 10 Å，耦合 8 meV。
- [实验组](input)读取[增加局域态的网络](chain-with-trap.json)。主链完全相同，另加组内唯一位点 Na1，形成自由能低 0.05 eV，与 A 的耦合为 5 meV。所有边的重组能都是 0.35 eV。Na1 只与本晶胞 A 相连。
- `trap-sites = Na1` 开启统计。**删除这一行只会关闭统计。** 删除位点及关联边才会去掉俘获通道。多个陷阱写成 `trap-sites = Na1,Na2`，名称区分大小写，组内跃迁不计为释放和再俘获。

## 如何核算

令每个主链方向的速率为 k，A → Na1 的速率为 c，Na1 → A 的速率为 r。稳态下有 π_A c = π_Na r，且 π_A + π_Na = 1。每次离开主链后只能原路返回，进入与返回的位移抵消。零场下有

- π_Na = c / (c + r)，一次陷阱驻留的平均时长为 1/r。
- D₀,xx = k a²，Dₓₓ = π_A D₀,xx。由 Einstein 关系，沿链迁移率之比也是 π_A。
- 该比例适用于这个零场模型。施加电场、增加通往其他晶胞的捷径或允许陷阱间长程输运后，需要重新求解网络。

| 量 | 解析参照 | 固定种子的 CPU 抽样示例 |
|---|---:|---:|
| 陷阱占据率 | 87.3701% | 87.2648% |
| 主链 μₓₓ，cm²/(V·s) | 0.023751 | 0.024929 |
| 接入局域态后的 μₓₓ，cm²/(V·s) | 0.003000 | 0.003248 |

本例的平均陷阱驻留约 117.5 ps。2048 条轨迹合计俘获 30751 次、释放 30781 次，起点在陷阱中有 1793 条，终点有 1763 条。差额符合起点数加俘获次数减释放次数等于终点数。

## 读懂输出

`carriers.electron.trap_statistics` 包含两套量。

| 字段 | 含义 |
|---|---|
| `stationary.trapped_fraction` | 所有标记位点的稳态占据之和。 |
| `stationary.capture_flux_s_1`、`release_flux_s_1` | 跨组边界的单向通量 Σ πᵢ kᵢⱼ，按每个载流子每秒计。稳态两者相等。 |
| `stationary.mean_trapped_sojourn_s` | 稳态组内占据除以释放通量。多位点时包含一次进入至离开之间的所有组内跳跃。 |
| `sampled.trapped_fraction`、`trapped_fraction_sem` | 物理停留时间占比和独立轨迹之间的标准误。所有轨迹都参与，包含初始和末尾等待段。 |
| `sampled.captures`、`releases` | 所有轨迹穿越组边界的实际事件总数。初始已在陷阱不算一次俘获。 |
| `exchange_sampling` | `both_directions_observed` 只表示两个方向都观测到过。`incomplete_exchange_sampling` 提示至少有一个方向未采到。交换采样和扩散收敛分别判断。 |

打开统计后，`electron_samples.npz` 还保存逐轨迹的 `observed_time_s`、`trapped_time_s`、`captures`、`releases`、`started_trapped` 和 `ended_trapped`。即便 `trace-trajectories = 0` 也保留这些数组。达到事件上限时只记录已经模拟的时长与计数，组内占比和通量估计为 `null`，任务标记为 `partial`。稳态参考值可独立查看。

## 用于真实含钠体系时

1. 固定构型，在两组中保持相同的有机位点、相同的电势参考和相同的有机通道。可先将离子作为静电环境计算有机位点能。示例的均匀主链只用于校验，未做静电嵌入。
2. 验证含 Na 的局域受电子态。应在同一电子数、几何和环境约定下比较电荷与自旋局域、态间自由能、重组能和电子耦合，处理离子被还原后的环境响应，避免重复计入固定正电荷。气相垂直能差不能直接代替凝聚相自由能差。
3. 若局域跳跃模型适用，在第二个网络中显式加入离子位点和可逆边，比较占据、交换与迁移率。初态按稳态分布抽取，所得占据率不等于从有机位点注入后首次俘获的概率。当前模型不模拟离子迁移、多人占据、化学反应或动态极化。

[Wang 等，Phys. Rev. E 107, 044404 (2023)](https://doi.org/10.1103/PhysRevE.107.044404) 计算了 B-DNA 的电子输运，分析 Na⁺ 相关态与溶剂介电环境的作用。该研究采用量子输运方法，不能直接给出本算例的俘获速率。[Armleder 等，Nature Communications (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10008838/) 在有机半导体 KMC 中显式考虑主体至分子掺杂剂的电子转移与掺杂激活。此处借鉴的是将电荷转移作为可发生事件的建模思路，材料、态定义与速率模型均需独立核验。
