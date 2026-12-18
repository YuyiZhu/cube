# 从 P3HT 全原子结构到空穴迁移率

这是 24 × DP20 算例的批处理脚本。输入沿用[回映射模块](backmap.md)的一整个 `all-atom/` 输出目录。GROMACS 处理全原子结构，量化阶段计算氢封端的共轭主链。每次在独立目录工作，保留不同批次的文件和输入摘要。

## 1. 力场与弛豫

从 [PolyP3HT 2020RA-qforce](https://github.com/ricalessandri/PolyP3HT/tree/3f44947f0ad1910e484bbccbfc5ea7dbd6628955) 的氢封端模板生成拓扑。其成键项基于 [Q-Force 工作](https://doi.org/10.26434/chemrxiv.12277931)，非键项来自 GROMOS。仅用 `pdb2gmx` 建立连接和参数，初始坐标全部取自原盒。PolyP3HT 和 Cube 的链方向相反，`order.csv` 保存两套编号及每个原子的电荷。脚本核对化学键集合、元素、分子号、重复单元及单链电中性。

本例是修订版参数。Q-Force 的 RTP 默认采用简谐键和角，但其中保留了 GROMOS 53A6 的侧链宏 `gb_27` 和 `ga_11`。这里将这两类项分别指定为 GROMACS 函数 2 的四次键伸缩和余弦角势。每条链检查 100 个键和 520 个角，保留其余拟合参数。两种伸缩势的力常数具有不同量纲，见 [GROMACS 成键势公式](https://manual.gromacs.org/current/reference-manual/functions/bonded-interactions.html)。原始力场的授权文件保留在 qf/LICENSE。

固定三维周期盒，PME 静电，实空间截断 1.2 nm，LJ 在 1.0–1.2 nm 强制平滑切换。先做最陡下降和 L-BFGS，再从未舍入的 TRR 坐标启动共轭梯度精修。核对 GROMACS 的 GROMOS 历史双截断警告及 BFGS 截断建议，保留原始日志。这里只做局部能量最小化，未对 300 K 新系综重新采样。使用 `gmx traj -fp` 从 `polish.trr` 提取全精度坐标到 `final.xvg`，并与 `final.gro` 的原子编号及舍入坐标逐项比对。

## 2. 从弛豫后的链生成量化输入

按键展开周期边界，按原 Cube 原子顺序导出 `relaxed.xyz`。对相邻 S–C5–C2′–S′ 测二面角 φ。当 min(|φ|,180°−|φ|) ≥ 45° 时切分。方法动机见 [P3HT 形貌与传输模型第 6 节](https://pmc.ncbi.nlm.nih.gov/articles/PMC6376450/)。几何分段没有直接测定空穴离域长度。每个段作为一个输运位点。单环只有在分段后单独成段时才会成为一个位点。

不同段的噻吩重原子间最短距离严格小于 6 Å 时加入网络，包括链内相邻段、同链折返和其他链或镜像。对同一段在非零镜像的自接触计一次。坐标使用展开段的环重原子中心，跃迁位移再加对应晶格向量。用原子级拓扑和环间连接检查相邻段没有漏失。

`sites.json` 保存每个单体和二聚体的实际量化坐标。己基截去，用沿原键方向、键长 1.08 Å 的氢代替。单段两端封氢。直接相连的段对保留中间的真实 C–C 键，只有外侧断键补氢。该截断保留侧链对形貌的影响，未保留其全部电子效应。

## 3. 电子结构

- 正式计算用 GPU4PySCF，B3LYP/6-31G(d)，密度拟合辅助基 def2-universal-jkfit，网格级别 2，能量收敛阈值 10⁻⁸ Hartree。CPU 流程小样使用 PySCF B3LYP/STO-3G、网格级别 0，不作定量依据。另用 B3LYP/6-31G(d)、网格级别 1 对两个截取的联噻吩阳离子做自旋诊断。二者输出相互隔离。
- 由收敛的中性二聚体 Fock 和重叠矩阵计算 [POD2L](https://doi.org/10.1021/acs.jctc.0c00887) 空穴转移积分。GPU 计算电子结构，NumPy 做子块对角化及两态正交化。为避免共价切面悬键的 σ 轨道，在每个片段的最高 8 个占据参考轨道中，选择能量最高且环法向 p 轨道 Löwdin 权重 ≥ 0.40 的轨道。阈值为本例选择，原始权重存入 pi_analysis。未找到时记录失败。
- 每个段独立做真空四点法。优化中性单重态 R0 和阳离子双重态 Rq，再计算 E0(R0)、Eq(R0)、Eq(Rq)、E0(Rq)。采用两态弛豫能之和作为段的内重组能，段对取两个总内重组能的算术平均，保证使用同一 λ 的正反 Marcus 率满足详细平衡。未加入外球重组、固体极化和环境静电。未做频率检验。
- 位点能近似取绝热电离能 Eq(Rq)−E0(R0)。无额外经验高斯无序。若强耦合或显著离域，经典跳跃模型可能不适用。逐对输出 |J|/λ 与 |J|/(kBT) 作为复核指标，不能单凭阈值证明非绝热近似成立。

## 4. Rocky 执行

设置 `PYTHONPATH` 指向源码 `src` 和 `examples/p3ht`，使用安装了 NumPy、SciPy、PySCF、geomeTRIC、h5py 的环境。正式作业还需要 GPU4PySCF、CuPy 和 CUDA。新目录中保留源码树、`cpp/include/ukmc.hpp` 和回映射输出 `all-atom`。运行包已带 qf 时略过生成步骤。模板生成时使用 GROMACS 2025.4，Rocky 运行弛豫时使用 GROMACS 2025.5。

```bash
git clone https://github.com/ricalessandri/PolyP3HT.git
git -C PolyP3HT checkout 3f44947f0ad1910e484bbccbfc5ea7dbd6628955
bash examples/p3ht/prepare_forcefield.sh PolyP3HT
export PYTHONPATH="$PWD/src:$PWD/examples/p3ht" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash examples/p3ht/relax.sh >stages.log 2>&1
bash examples/p3ht/polish.sh >polish-stage.log 2>&1
python examples/p3ht/relaxed_sites.py
python examples/p3ht/spin_probe.py
python -u examples/p3ht/segment_qc.py --cpu-sample >cpu.log 2>&1 && echo SAMPLE_DONE >> stages.log
# 核对弛豫、CPU 收敛和站点专用的 Python 环境路径后提交
bash examples/p3ht/queue_gpu.sh
squeue -j "$(cat gpu.jobid)"
```

`quantum.slurm` 为 Rocky 申请一张 GPU。逐个保存有校验值的成功结果，重启时复用相同输入和配置的成果。已生成 `gpu.jobid` 的目录不自动重复提交。作业检查生产代码和坐标摘要，CPU 小样不会被读取为正式数据。失败原因写入 Slurm 日志，完整结果齐备才运行输运。

## 5. 自旋分布与适用范围

`spin_probe.py` 截取实际结构中跨分段边界的一对相邻单环、同一段中最接近平面的两个相邻环，均单独氢封端。保持固定坐标，计算双重态阳离子。输出两个环及各自氢的 Löwdin 和 Mulliken 净自旋布居，检查总和为 1。电子和空穴的轨道弛豫不同，自旋布居并不直接等于空穴概率。孤立的两个近似对称的环会偏向均分，不宜用它推断长链的真实局域化长度。后续可在较长链和带环境电荷的模型中比较。

## 6. 正式输出

- `transfer_integrals.csv` 给出单通道 |J| 和段对 λ，单位 eV。`hole.csv` 中四个绝对能量为 Hartree，弛豫能、总内重组能和 IP 为 eV。
- `network.json` 是标准 Cube 周期网络。`master-equation.json` 用零场平衡电导逐点消元求扩散张量。每条无向边的电导为平衡概率乘以有向速率。消元时在邻居间加入两条入射电导乘积除以总入射电导的等效边。并联边保留加权平均镜像及镜像差的方差贡献。该方法避免强无序体系中直接求解病态矩阵。条件允许时同步核对 Cube 稠密解。
- `kmc.json` 用 Cube C++ 内核运行 4096 条独立零场轨迹，300 K，51 个采样点。总时间上限 1 ns，并根据平均与最大逃逸率限制事件预算。以去漂移位移协方差的后半窗斜率和 Einstein 关系求张量。检查 status、窗口变化、统计误差和主方程偏差。`partial` 表示有限窗口估计未通过诊断。极强能量无序可能导致动力学时间不足，不应将未收敛的 KMC 值报告为确定的材料迁移率。
