# 电子会在多长时间内进入陷阱

用一个周期链算例区分三个问题。电子仍可沿有机位点 A 迁移，还可以进入局域态 Na1，再从 Na1 回到 A。

| 问题 | 看哪个结果 | 本例 |
|---|---|---:|
| 长期观察，电子有多少时间在 Na1 上 | 稳态占据率 | 87.37% |
| 从 A 注入，20 ps 内至少进入 Na1 一次的概率是多少 | 首次俘获概率 | 69.19% |
| 进入后平均多久才离开 | 平均驻留时间 | 117.50 ps |

表中为模型的解析参照。以下示例可独立运行。

```{important}
Na1 是人为指定的位点。位点能差 −0.05 eV、耦合 5 meV、重组能 0.35 eV 均为教学假设。它们不能证明某个实际含钠材料中的 Na⁺ 能捕获电子。
```

## 运行首次俘获实验

在仓库根目录执行。若已有更完整的环境，可跳过同步，直接用 `uv run --no-sync`。

```bash
uv sync --locked --extra transport
uv run --no-sync cube examples/charge-carrier/traps/input-capture --check
uv run --no-sync cube examples/charge-carrier/traps/input-capture
```

```{literalinclude} ../../examples/charge-carrier/traps/input-capture
:language: text
:caption: 例一 · 主轨迹与注入实验
```

本次先以稳态分布生成 2,048 条、每条 2 ns 的输运轨迹。另用独立随机流，从 A 注入 8,192 次，观测时限 20 ps。首次进入 Na1 就记录成功并停止该条注入轨迹。主输运仍允许电子从 Na1 释放，迁移率由主轨迹或稳态响应计算。

| 参数 | 含义与默认值 |
|---|---|
| `trap-sites = Na1,Na2` | 一个或多个已有位点，大小写敏感。省略时不统计陷阱。只填这一项时统计主轨迹的驻留、俘获和释放。 |
| `capture-start = site:A` | 开启独立首次俘获实验，全部从组外的 A 出发。指定的 ID 必须出现在每一帧。 |
| `capture-start = outside` | 与上一种写法二选一。在组外按稳态权重重新归一化后注入，各站点不一定等概率。 |
| `capture-duration` | 秒。省略时继承本通道的时长，优先取 `electron-duration` 或 `hole-duration`，再取 `duration`。 |
| `capture-trajectories` | 1 至 2,000,000 次独立注入。省略时取 `trajectories`。 |

两批轨迹共用温度、场、跳跃率、`samples`、`max-events` 和 `backend`。相同 `seed` 下，开关首次俘获不会改变主输运随机流。CPU 与 GPU 使用同一初态定义。无需为了算首达时间而开启详细轨迹。

## 从报告取数

结果在 `build/charge-carrier/traps/capture/`。在仓库根目录运行下面的 Python 代码。

```python
import json
from pathlib import Path

out = Path("build/charge-carrier/traps/capture")
data = json.loads((out / "result.json").read_text())
channel = data["carriers"]["electron"]
print("transport", channel["estimate"]["status"])
print("steady", channel["trap_statistics"]["stationary"]["trapped_fraction"])
capture = channel["first_capture"]
print("experiment", capture["status"])
print("counts", capture["sampled"]["hits"], "/", capture["trajectories"])
print("probability", capture["sampled"]["probability"])
print("bounds", capture["sampled"]["fraction_bounds"])
print("reference", capture["reference"])
```

固定种子 CPU 示例中，5,645 次在时限内进入，2,547 次到时未进入。样本概率为 **68.91%**，逐时刻 95% Wilson 区间在末时刻约为 **67.90% 至 69.90%**。时限内没有进入的电子仍在分母内。步数上限导致的未知结果另行处理。

### 观察时间如何影响概率

下图使用本例的两态解析式。拖动时限，比较“曾经进入过”和“此刻仍在里面”。后者允许释放。曲线由浏览器本地计算，不会启动量化或 KMC。

```{raw} html
<figure class="capture-demo" id="capture-demo">
  <figcaption>从 A 注入后的两种概率</figcaption>
  <svg viewBox="0 0 520 238" role="img" aria-label="从 0 到 100 皮秒，首次进入概率逐渐趋向一，瞬时占据趋向稳态占据率">
    <g class="capture-grid">
      <path d="M56 18H500 M56 106H500 M56 194H500 M56 18V194 M278 18V194 M500 18V194"/>
    </g>
    <g class="capture-labels">
      <text x="48" y="23" text-anchor="end">100%</text><text x="48" y="111" text-anchor="end">50%</text>
      <text x="48" y="199" text-anchor="end">0%</text><text x="56" y="219" text-anchor="middle">0</text>
      <text x="278" y="219" text-anchor="middle">50 ps</text><text x="500" y="219" text-anchor="end">100 ps</text>
    </g>
    <path id="capture-entry" class="capture-entry" fill="none" stroke-width="3"/>
    <path id="capture-current" class="capture-current" fill="none" stroke-width="3" stroke-dasharray="8 4"/>
    <path id="capture-cursor" stroke="currentColor" stroke-width="1.25" fill="none"/>
    <circle id="capture-entry-dot" class="capture-entry" r="5"/>
    <circle id="capture-current-dot" class="capture-current" r="5"/>
  </svg>
  <div class="capture-fields">
    <label for="capture-time">时限 <output id="capture-selected" for="capture-time">20 ps</output></label>
    <input id="capture-time" type="range" min="0" max="100" step="1" value="20"/>
    <button type="button" id="capture-reset">复位</button>
  </div>
  <div class="capture-readings" aria-live="polite">
    <span>实线 · 曾经进入 <strong id="capture-p"></strong></span>
    <span>虚线 · 此刻在内 <strong id="capture-q"></strong></span>
  </div>
  <noscript>请启用 JavaScript 查看曲线，或用下方公式计算。</noscript>
</figure>
```

令 c 为 A → Na1 速率，r 为 Na1 → A 速率。本例取 c ≈ 0.058873 ps⁻¹、r ≈ 0.0085105 ps⁻¹。只要每个主链位点都有相同的俘获速率，沿链平移就不会改变首次进入的风险。

- 从 A 出发，到 t 为止至少进入一次的概率为 $1-\exp(-ct)$。
- 从 A 出发，恰在 t 时刻处于 Na1 的概率为 $c[1-\exp(-(c+r)t)]/(c+r)$。
- 稳态占据率为 $c/(c+r)$。首次俘获的无限时间均值为 $1/c$，平均陷阱驻留为 $1/r$。

### 正确解释等待时间

把首次命中的时间记为 τ，观测时限记为 T。

| 量 | 例一参照值 | 解释 |
|---|---:|---|
| `reference.mean_first_passage_s` | 16.986 ps | E[τ]，不设观测时限的平均首达时间。 |
| `reference.restricted_mean_s` | 11.753 ps | E[min(τ,T)]。每条未命中的轨迹按完整时限计。 |
| `sampled.restricted_mean_s` | 11.738 ps | 上一量的 KMC 样本估计。不要只对成功进入的轨迹取平均。 |

多个位点组成陷阱组时，首达实验在第一次进入任一成员时停止。`sampled.by_site` 给出各位点成为第一个入口的次数和概率，概率分母是全部注入次数。主输运的驻留统计把组内跃迁计在同一次访问中。只在首次俘获实验里忽略不改变位点 ID 的自镜像事件，因为它们不改变进入哪一组，却会改变主轨迹的实际位移。

## 检查输出与截断

- `electron_first_capture.csv` 按物理时间列出累计命中数、未知数、概率、Wilson 区间、上下界及可用的精确参照。区间逐时刻计算，不能据此声称整条曲线同时具有 95% 覆盖率。
- `electron_first_capture.npz` 保留每次注入的 `initial_site`、`final_site`、`observed_time_s`、`events`、`hit` 和 `capped`。位点索引从 0 开始，查 `site_ids` 还原 ID。
- `electron_samples.npz` 保存主轨迹。在 `trap-sites` 开启时，还包括每条轨迹观察时长、陷阱停留时间、俘获和释放次数，以及起终点是否在陷阱组内。

若某一时刻已有 h 次命中，另有 u 条轨迹提前触及事件上限、结局未知，则样本比例只能限定在 h/N 至 (h+u)/N。这两个数是**未知结局的上下界**。此时 `probability` 和 `wilson95` 为 `null`，CSV 对应单元格留空。在首个截断之前仍可读取正常的逐时刻概率。提高 `max-events` 后换输出目录重跑。

`first_capture.status = completed` 表示到达时限前每次注入的结局都已知。若命中为零，请查看 Wilson 上界并考虑延长时限或增加注入数。若有截断，该实验和通道状态为 `partial`。主输运有独立的 `estimate.status`，两者都要检查。

## 解析参照如何计算

程序把陷阱集合设为吸收态，用组外的连续时间生成矩阵 Q 和注入行向量 p₀ 计算未吸收分布 $p(t)=p_0\exp(Qt)$。每个吸收目标的概率由流入量积分得到，限制均值由总生存概率积分得到。无限均值通过组外跳链的线性方程求解。矩阵指数和均值分别计算，并核对总概率和剩余平均等待时间。

节点总数超过 `exact-max-sites`、缺少 SciPy 或数值可靠性不足时，参照会显示 `skipped` 并给出原因。这不会把抽样值自动视为正确。区间算法见 [NIST 对 Wilson 区间的说明](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)。

## 应用于含钠材料

先用同一构型下的电子结构结果验证有机局域态和 Na 局域态。比较自旋密度、态间自由能、重组能和耦合，统一总电荷与环境处理，避免将被还原的 Na 又当成固定的正点电荷。只有静电点电荷时，网络中没有可供电子进入的 Na 位点。气相垂直能差不能直接替代凝聚相自由能差。

对照实验要从网络中移除 Na 位点及其边，同时保留相同的有机主链参数。仅删除 `trap-sites` 行不会删除物理跃迁通道。以下两个控制文件及比较脚本使用共同的主链。

```bash
uv run --no-sync cube examples/charge-carrier/traps/input-host
uv run --no-sync cube examples/charge-carrier/traps/input
uv run --no-sync python examples/charge-carrier/traps/compare.py
```

相关研究中，[Wang 等](https://doi.org/10.1103/PhysRevE.107.044404) 分析了 B-DNA 中 Na⁺ 相关电子态和介电环境对电子输运的影响。[Armleder 等](https://pmc.ncbi.nlm.nih.gov/articles/PMC10008838/) 在有机半导体 KMC 中考虑了主体和分子掺杂剂之间的电子转移。两项工作支持区分环境静电与显式电荷转移的研究思路，均未给出本算例所需的真实含钠材料参数。
