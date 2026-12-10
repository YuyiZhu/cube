# 从两个 XYZ 计算 POD2 转移积分

从仓库根目录运行下列命令。两个 XYZ 以 Å 为单位，须保留二聚体中的相对位置和朝向。示例中的两个乙烯分子平行放置，平面相距 3.50 Å。

```bash
uv run --script examples/quantum/pyscf_pod2.py \
  examples/quantum/ethylene_a.xyz examples/quantum/ethylene_b.xyz > coupling.tsv
```

脚本使用 PySCF 在真空中做一次中性闭壳层二聚体单点，默认 B3LYP/6-31G(d,p)，密度拟合辅助基组为 def2-universal-jkfit。它分别求解两个片段的 Fock 块，对所选片段轨道对作 Löwdin 重叠修正，输出各自的轨道编号、重叠和耦合。只算电子通道可加 `--carrier electron`。用已经安装匹配 CUDA 版本 GPU4PySCF 的 Python 直接运行脚本并加 `--gpu`，即可在 GPU 上执行 SCF。[POD2 方法论文](https://doi.org/10.1021/acs.jctc.0c00887)

Cube 的对应命令如下。

```bash
uv run --locked --extra quantum cube-transfer \
  --fragment-a examples/quantum/ethylene_a.xyz --fragment-b examples/quantum/ethylene_b.xyz \
  --method pod2 --xc b3lyp --basis '6-31G(d,p)' --backend cpu --output coupling.json
```

可比较 TSV 的 `abs_J_meV` 与 JSON 中 `results.<carrier>.methods.pod2.coupling_mev` 的绝对值。此几何在上述设置下的 CPU 参考值为空穴 422.464 meV、电子 475.573 meV。简并窗口内有多个前沿轨道时，TSV 对每个轨道组合各写一行，JSON 保存对应的耦合矩阵。
