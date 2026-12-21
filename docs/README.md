# Cube 使用指南

[安装与编译](site/installation.md) · [升级与 Slurm 提交](../examples/yy/README.md) · [完整 input 模板](../input) · [下载 v0.1 中文手册](https://github.com/YuyiZhu/cube/releases/download/v0.1/cube-v0.1-manual-zh_CN.zip)

## 从现有数据开始

| 已有数据 | 计算目标 | 示例与说明 |
|---|---|---|
| GROMACS 或 LAMMPS 轨迹 | 提取单体、二聚体、片段和 QM/MM 环境 | [原子编号与周期镜像](site/get-dimers-monomers.md) · [HDF5 格式](hdf5-geometry.md) |
| 粗粒化聚合物结构 | 回映射全原子结构并识别共轭段 | [P3HT 示例](../examples/p3ht/backmap.md) · [片段对](site/two-fragment.md) |
| 单体与二聚体的 XYZ 或 PySCF 检查点 | 计算空穴和电子转移积分 | [方法选择](site/transfer-methods.md) · [POD2](../examples/quantum/pod2.md) · [分步计算](pyscf-transfer-workflow.md) |
| 分子结构、环境电荷或两态能量 | 计算真空或冻结 MM 环境下的重组能 | [四点法与其他方法](site/reorganization.md) · [逐分子统计](../examples/reorganization/frame-statistics.md) |
| 位点能、转移积分和重组能 | 用 KMC 计算迁移率、扩散和俘获概率 | [迁移率](site/carrier-guide.md) · [首次俘获](site/first-capture.md) · [GPU KMC](site/gpu-kmc.md) |
| 激发能转移、衰变和猝灭速率 | 计算激子寿命与传播距离 | [单激子 KMC](site/exciton.md) · [周期链输入](../examples/exciton/input) |
| 片段轨道或多态模型 | 模拟非绝热动力学 | [FOB-SH](site/fob-sh.md) · [FSSH](site/fragment-hopping.md) · [GPU 轨迹与 cuEST 试算](site/surface-cuda.md) |
| 分子轨道、周期晶胞或紧束缚模型 | 计算态密度和电容 | [DOS](site/dos-guide.md) · [电场与电解质](site/field-and-electrolyte.md) |
| 自定义状态、事件和速率 | 实现通用 KMC 模型 | [入门示例](site/kmc-core.md) · [四语言 API](api.md) · [KMC1 格式](format.md) · [算法与精度](algorithm.md) |

## 运行自己的计算

将 [input](../input) 复制到算例目录，按[字段说明](cube-input.md)设置模块开关和数据路径。相对路径以控制文件所在目录为准。

```bash
cube input --plan     # 查看要执行的模块和资源预算
cube input --check    # 检查依赖和已有的输运网络
cube input            # 启动计算
```

续算时执行 `cube input --resume`，复用通过校验的结果。多卡任务先看[资源分配与动态调度](site/workflow.md)。[双卡示例](../examples/yy/dynamic.input)让二聚体与重组能任务共享 GPU。

## 开发与验证

- [按控制段查源码](site/implementation.md) · [分支协作](development-branches.md) · [理论与参考文献](site/references.md)
- [测试、实测数据与性能](validation.md) · [材料模型的验证范围](site/validation.md)
