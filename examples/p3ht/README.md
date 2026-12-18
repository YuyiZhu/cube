# P3HT 粗粒化形貌与空穴迁移率

本算例用 LAMMPS 生成 P3HT 堆积，用 Cube 计算静态周期网络中的单空穴零场迁移率。适配器只识别本例的三珠子 DP20 拓扑。它演示如何处理聚合物的链内连接、链间接触和跨周期边界的位移。

## 从头运行

在 Cube 仓库根目录执行以下命令。需要支持 class2、角势表、lj/gromacs 和 multi/harmonic 的 LAMMPS、C++17、NumPy 和 SciPy。绘图另需 Matplotlib 和中文字体。请在新建的空目录中运行，脚本会写入当前目录。

```bash
uv sync --extra transport
root="$PWD"
export PATH="$root/.venv/bin:$PATH"
export PYTHONPATH="$root/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ex="$root/examples/p3ht"
mkdir -p build
mkdir build/p3ht-new && cd build/p3ht-new
curl -fL 'https://zenodo.org/records/18462830/files/wenj-xia/p3ht-cg-md-model-v1.0.1.zip?download=1' -o model.zip
python "$ex/prepare.py" model.zip
lmp -in pack.in >md.log
grep -x PACK_DONE md.log
g++ -O3 -std=c++17 -I"$root/cpp/include" "$ex/walk.cpp" -o walk
python "$ex/transport.py" kmc sweep
python "$ex/verify.py"
cp "$ex/input" .
python -m cube input --check
uv run --no-project --with matplotlib --with numpy --with scipy python "$ex/plot.py"
```

如已有结果包，可解压后在结果目录直接用所附 `src` 设置 `PYTHONPATH=$PWD/src`，执行 `python examples/p3ht/verify.py` 和 `python -m cube input --check`。若要重跑 KMC，在新目录中放入 `pack.data` 和 `trajectory.dump`，从编译步骤开始。不同 LAMMPS 版本和硬件会使 MD 轨迹分叉，严格对照请用保存的轨迹。

`python -m cube input` 可用标准 Python 后端独立重算同一网络，耗时更长。两种采样器的随机数流不同，比较张量及统计误差。正式跑批用 `walk.cpp` 调用 Cube 的 C++ `ukmc::Engine`，每步只列当前位点的出边。速率、平衡分布、去漂移协方差拟合、收敛诊断、主方程参考解均由 Cube Python 模块完成。服务器辅助脚本 `after_md.sh` 只用于等待同目录的 `md.pid` 和 `md.log`，按上面的命令顺序执行时无需它。

## 模型选择

1. 使用 [Wang 等的 P3HT 模型](https://doi.org/10.1016/j.polymer.2022.125159) 和 [Zenodo v1.0.1 力场、拓扑及许可](https://zenodo.org/records/18462830)。复制原始数据的第一条链并随机旋转和平移。24 条链，每条 20 个重复单元，初始立方盒边长 94 Å。每个单元一个主链珠子 P1、两个侧链珠子 P2 和 P3。保留原模板中 300 K 目标温度的力场参数。
2. 三维周期边界，4 fs 步长，先最小化。1000 K 下用 40 ps 从 1 atm 压到 1000 atm，保持 20 ps。80 ps 降温至 300 K 并减压至 100 atm，再用 60 ps 降至 1 atm。最后 100 ps 在 300 K、1 atm 采样。总长 300 ps 是短程流程验证，不能由密度平台推断结晶或链构象已充分平衡。
3. 借鉴 [Generic Model for Lamellar Self-Assembly in Conjugated Polymers，第 6 节](https://pmc.ncbi.nlm.nih.gov/articles/PMC6376450/)。用 P2–P1–P1′–P2′ 二面角近似主链扭转。偏离顺式或反式平面小于 45° 时合并相邻单元，以展开后的段中心为位点，消去共轭段内的快速运动。原文在单珠子上设置三类速率，本例简化为两类有效耦合，不能视作文献的定量复现。
4. 沿每条开链只连接连续共轭段，链内耦合取 100 meV。不同链的任意 P1 对最短距离小于 7 Å 时连接对应的段，链间耦合取 10 meV。每对段在同一周期镜像下只计一条通道。保留不同镜像，忽略同一条链的非相邻段接触。7 Å 是首个配位壳附近的建模选择，另测 6 和 7.5 Å。粗粒珠子间距不等于原子间距。
5. 所有边的有效 Marcus 重组能取 0.10 eV。每段独立抽取高斯位点自由能，标准差取自 [Ballantyne 等对薄膜 TOF 的 GDM 分析](https://doi.org/10.1117/12.680655) 的 71 meV。将该值用于共轭段且忽略空间相关性是额外假设。未做原子回映射、逐对量化耦合或 QM/MM 重组能计算。实验数据参与了无序参数选择，不能作为完全独立的预测验证。
6. 末帧采用 4096 条 1 ns 轨迹，Boltzmann 初态，51 个采样点。拟合后半段位移协方差随时间的斜率，除以 2 得扩散张量。通过 Einstein 关系换算迁移率，以张量迹的三分之一表示各向平均值。沿轨迹做 jackknife 估计统计标准误。张量对主方程的相对偏差、切换拟合窗口的变化和 1.96 倍标准误范数的相对值用 15% 阈值检查。统计检验仅针对给定网络。

## 核对结果

- `trajectory.dump` 和 `packed.data` 可在 OVITO 打开。LAMMPS 原子类型 1 是主链。按分子 ID 着色，使用镜像标记展开跨盒链。
- `network.json` 的 provenance 给出每段的主链原子编号和各链间通道的最短接触距离。`rates.csv` 给出有向速率和位移。`verify.py` 用全距离矩阵复核链间通道，检查整链平移不变性以及孤立开链的零长程扩散。
- `kmc.json` 包含 KMC 和主方程结果，`msd.csv` 中时间单位为 s、位移为 m、协方差为 m²。`check.json` 是标准控制文件输入检查。
- `sensitivity.csv` 汇总 220、260、300 ps 三个相关快照的主方程计算，每个快照取 10 组无序。每次只改一个参数，零无序对照每帧仅算一次。不同快照重新划分共轭段，不能把它们当作动态轨迹或独立样品。`rdf.csv` 是最后 100 ps 内 10 帧不同链的 P1–P1 径向分布，平滑宽度 0.2 Å。

## 从同一帧重建全原子结构

在含有 `pack.data` 和 `trajectory.dump` 的算例目录运行。基准输运示例不会自动启动回映射。详见 [P3HT 回映射说明](backmap.md)。

```bash
cp "$ex/backmap.input" .
python -m cube backmap.input --check
python -m cube backmap.input
python -m cube all-atom/extract.input
python "$ex/validate_backmap.py"
```

## 力场弛豫与基于电子结构的输运

[Q-Force 全原子弛豫、GPU4PySCF 和迁移率计算](quantum.md)从回映射的原子拓扑开始，在弛豫后重新划分共轭段。该流程采用独立的量化输入和输出。上面的经验参数算例仅用于对照。
