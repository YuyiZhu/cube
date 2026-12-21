# 验证与性能

## Cube v0.1

[发布版](https://github.com/YuyiZhu/cube/releases/tag/v0.1)通过了 [CMake 构建与测试](https://github.com/YuyiZhu/cube/actions/runs/50752827402)和[文档构建](https://github.com/YuyiZhu/cube/actions/runs/50752827346)。本地 CUDA 12 单卡验证覆盖了 GPU4PySCF、cuTENSOR 和载流子 KMC。双卡动态调度使用真实几何和模拟计算任务验证了两个方向的任务接管，尚无双卡完整材料计算的计时结果。

| 验证内容 | 记录与复现 |
|---|---|
| 通用 KMC 的四语言一致性与速度 | [纯计算与 CSV 输出计时](https://github.com/YuyiZhu/cube/blob/v0.1/runs/performance_2026-11-02/README.md) · [测速脚本](../benchmarks/README.md) |
| 100 个分子、550 对耦合的输运网络 | [计算条件](https://github.com/YuyiZhu/cube/blob/v0.1/runs/e_006_ether_12-17_0/README.md) · [数值结果](https://github.com/YuyiZhu/cube/blob/v0.1/runs/e_006_ether_12-17_0/summary.json) · [均方位移与解析结果对照](https://github.com/YuyiZhu/cube/blob/v0.1/runs/e_006_ether_12-17_0/kmc_validation.png) |
| MD 结构提取与量化工作流 | [多帧提取与续算](https://github.com/YuyiZhu/cube/blob/v0.1/runs/frame_extraction_2026-11-08/README.md) · [GPU 小分子验证](https://github.com/YuyiZhu/cube/blob/v0.1/runs/cube_input_gpu_2026-11-07/README.md) |
| 转移积分 | [乙烯方法对照](../benchmarks/ethene-transfer-methods.csv) · [GPU 实测](https://github.com/YuyiZhu/cube/blob/v0.1/runs/transfer_gpu_2026-11-06/README.md) |
| 冻结 MM 的四点法 | [静电嵌入](https://github.com/YuyiZhu/cube/blob/v0.1/runs/qmmm_frozen_mm_2026-11-07/README.md) · [加入范德华作用](https://github.com/YuyiZhu/cube/blob/v0.1/runs/qmmm_lj_2026-11-07/README.md) · [G16 对照条件](https://github.com/YuyiZhu/cube/blob/v0.1/runs/g16_gpu_qmmm_6A_2026-11-08/README.md) |

## 早期 KMC 内核验证记录

日期：2026-11-02；环境：Linux x86_64。

### 已执行并通过

- `UV_CACHE_DIR=/tmp/ukmc-uv-cache python3 scripts/check.py`
  - C++17 编译（GCC 16.2.1，`-Wall -Wextra -Wpedantic -Werror`），库测试与通用回调示例。
  - Fortran 2008 编译（gfortran 16.2.1，`-fcheck=all`），静态库、库测试与通用回调示例。
  - Rust 1.94.1 / Cargo 1.94.1，离线构建 CLI 和示例，4 个集成测试全部通过。
  - Python 3.13.11 / uv 0.12.24，19 个单元、统计及跨语言集成测试全部通过。
  - uv 生成 wheel 与 sdist。
- wheel 已安装到独立的 `build/wheel-check` 环境；确认导入路径来自该环境，并成功运行 `ukmc` 命令。
- 四语言通用队列示例在 seed=42、until=100 时一致：剩余任务 0，完成任务 199，实际事件 398。
- 源码包包含四种语言实现、示例、测试、构建脚本、文档和许可证，排除本机 build/target/缓存目录。

### 验证覆盖

1. 最小两方法模型；任意数据结构与实数属性；动态事件目录；禁用事件。
2. 指数等待时间均值与方差、事件分支概率。
3. 时间边界、零步数、零总速率、吸收态、终端观测。
4. 非法速率、非有限值、输入截断、越界、整数/总速率溢出。
5. 三种 seed、五个模型、按步数/按时间终止的跨语言 CSV 一致性。
6. 图坐标、反应组合数、物质守恒、两态时间占据、固定时间随机游走、出生死亡过程。
7. M/M/1 时间平均队列长度与解析值比较；三自旋 Ising 全部状态/翻转的详细平衡。
8. 原生速率函数与 Python 数值核对。

### 未执行的可选路径

当前主机无 CMake，临时获取时 PyPI DNS 不可用，因此附带的 CMake 配置未执行验证。C++/Fortran 的正式验收使用 `scripts/build.py` 直接编译。未执行 rustfmt（当前 Rust 工具链未安装该组件）；C++ 已用 clang-format 格式化。

这是本机回归与统计验证，不是对所有平台、无限规模或任意用户物理模型的正确性保证。没有安装/运行完整 VOTCA 或 MOMAP 做端到端复现；参考来源见 references.md。


### 真实结构与电子耦合验证

迁移到独立仓库后重新构建、测试并打包。标准 uv 环境执行 21 项 Python 测试，其中 19 项通过，2 项需要 NumPy 的可选分析测试跳过；这 2 项已另外在提供 NumPy 的系统 Python 中通过。详见 [真实体系报告](https://github.com/YuyiZhu/cube/blob/v0.1/runs/e_006_ether_12-17_0/README.md)：四语言分别对空穴和电子逐事件核对，另运行各 256 条 10 ns 轨迹，并与精确有限时间 CTMC 基准比较。
