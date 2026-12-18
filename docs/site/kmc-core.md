# 把自己的事件交给 KMC

只有事件、没有分子坐标时，可以直接使用通用引擎。每个状态都要给出当前各事件的非负速率，状态改变后引擎重新求值。适用于两次事件之间速率恒定的连续时间马尔可夫过程。

## 运行一个两态模型

```bash
uv run --locked cube-kmc examples/two_state.kmc 8 42 6
```

三个数字依次是最多执行 8 个事件、种子 42、绝对截止时间 6。输入文件如下。

```{literalinclude} ../../examples/two_state.kmc
:language: text
```

- 第二个数据行 `2 2 0` 表示两个位点、两条有向边、从位点 0 开始。
- 后两行给出起点、终点、速率和三维位移。0 → 1 的速率为 2 s⁻¹，1 → 0 为 1 s⁻¹。
- 等待时间服从总速率对应的指数分布。本例在位点 1 平均停留 1 秒，在位点 0 平均停留 0.5 秒，所以位点 1 的长期时间占比为 2/3。只统计访问次数会得到约 1/2。

该命令生成 4 个事件，最后一行是第 6 秒的观测。标准输出是 CSV，标准错误报告状态。`event = -1` 表示初态或截止时刻的观测，不能计为一次事件。碰巧落在截止时间的事件会执行。

```text
step,time,event,x,y,z,state0
0,0,-1,0,0,0,0
1,3.4708881179789031,0,1.0000000000000001e-09,0,0,1
...
4,6,-1,0,0,0,0
```

## 自定义模型

下面实现一台可停机和恢复的设备。状态由 Python 对象保存。把代码保存为 `machine.py`，运行 `uv run --locked python machine.py`。示例用相邻观测的时间差乘以前一状态的指示量，包含最后一段没有事件的时间。

```python
from cube import Engine

class Machine:
    def __init__(self):
        self.online = True

    def propensities(self):
        return [0.1, 0.0] if self.online else [0.0, 0.4]

    def fire(self, event):
        self.online = (event == 1)

    def state(self):
        return (int(self.online),)

engine = Engine(Machine(), seed=42)
rows = engine.run(max_steps=100000, until=10000.0)
previous = next(rows)
online_time = 0.0
for row in rows:
    online_time += previous.state[0] * (row.time - previous.time)
    previous = row

assert engine.status == "time_limit"
print(round(online_time / engine.time, 4))
```

这里每小时的停机速率为 0.1，恢复速率为 0.4。长期在线比例接近 0.4 / (0.1 + 0.4) = 0.8。速率的单位由模型决定，所有事件与截止时间应使用一致的时间单位。

### 实现时的三个检查

1. `propensities()` 返回固定顺序的当前速率，`fire(event)` 就地修改状态。可选的 `state()` 和 `position()` 供记录使用。事件集合随状态改变时，也可以用 `EventModel` 和事件工厂。参见 {download}`队列和 Ising 示例 <../../examples/generic.py>`。
2. 用迭代或 `step()` 推进。`run()` 返回惰性迭代器。若在指定时间之前达到事件数上限，状态是 `step_limit`，实际观测长度为 `engine.time`。总速率为零时状态吸收。给定有限时限时，吸收态也能观测到末尾。
3. 验证物理时间平均、守恒量、分支概率，再扩大规模。对显式连续变动的速率、非指数等待或带历史记忆的过程，需要相应的算法或状态扩展。

## 复核四种语言

按[安装说明](installation.md)构建默认 CMake 目标后，在单配置构建目录中运行：

```bash
uv run --locked cube-kmc examples/two_state.kmc 8 42 6
build/cmake/bin/ukmc-cpp examples/two_state.kmc 8 42 6
build/cmake/bin/ukmc-rust examples/two_state.kmc 8 42 6
build/cmake/bin/ukmc-fortran examples/two_state.kmc 8 42 6
ctest --test-dir build/cmake -R four_language_conformance --output-on-failure
```

四种实现共享输入格式、事件顺序和可移植随机流。浮点文本的科学计数法可能不同，比较时应读取为数值。原生自定义模型示例可下载 {download}`C++ <../../examples/generic.cpp>`、{download}`Rust <../../rust/examples/generic.rs>` 和 {download}`Fortran <../../examples/generic.f90>`。

### 从材料网络导出

材料工作流的 `electron.kmc` 和 `hole.kmc` 可以直接交给四个通用程序。它们保存有向速率、位移和固定的起点编号。材料工作流另按稳态抽取初态、派生每条轨迹的随机流，并使用补偿时钟。用文件重放一条通用轨迹时，不要期待它与材料工作流的第 0 条轨迹逐跳相同。

详见 {download}`KMC1 格式 <../format.md>`、{download}`四语言 API <../api.md>` 和 {download}`算法与数值精度 <../algorithm.md>`。
