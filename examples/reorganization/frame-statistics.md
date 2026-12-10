# 同一帧内不同分子的四点重组能

在一个 MD 帧中，对同一载流子通道的分子逐个计算四点重组能。使用该帧的 `electron.csv` 或 `hole.csv` 作为输入。`mol` 为分子编号，`charged_relaxation` 和 `neutral_relaxation` 分别为带电态及中性态的弛豫能，`total` 为两者之和，三列的单位均为 eV。四个原始单点能量用 Hartree 表示。

从仓库根目录可运行下面的例子。[输入表](toy-electron.csv) 提供四组人为设定的能量，用于复现统计步骤。

```bash
uv run --script scripts/summarize_reorganization.py \
  examples/reorganization/toy-electron.csv --output-dir build/reorganization-demo
```

`summary.csv` 按两项弛豫能和总重组能分别给出分子数、均值、样本标准差（分母为 N−1）、线性插值分位数和极值对应的分子编号。只有一个分子时，标准差栏留空。`distribution.png` 左侧按分子编号显示总重组能，右侧是同一组数值的直方图。可用 `--title` 标记体系和帧号。

每次输入一帧和一个电荷通道，每个分子保留一行。所得分布描述该帧的分子间差异；要描述时间波动，应为每个分子另外收集多帧结果。
