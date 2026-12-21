# <img src="src/cube/assets/cube.svg" width="32" alt=""> Cube

[English](README.en.md) · [使用文档](docs/README.md) · [控制文件模板](input) · [v0.1](https://github.com/YuyiZhu/cube/releases/tag/v0.1) · [MIT 许可](LICENSE)

Cube 从分子动力学轨迹或晶体结构出发，用[动力学蒙特卡洛（KMC）](docs/site/kmc-core.md)计算有机材料中的电子和空穴迁移率、激子寿命与传播距离。Cube 支持 GPU4PySCF 量化计算和 GPU 并行载流子模拟。

## 安装

Linux x86_64 需要 Git、C 编译器和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。以下命令安装 CUDA 12 版。仅用 CPU 时，将 `--cuda12` 换成 `--cpu`。

```bash
git clone https://github.com/YuyiZhu/cube.git
cd cube
bash scripts/install.sh --cuda12 --prefix "$HOME/opt/cube-0.1"
source "$HOME/opt/cube-0.1/env.sh"
cube --version
```

## 运行迁移率示例

在仓库根目录运行[周期链示例](examples/charge-carrier/input)。该示例使用 CPU，已包含所需数据。

```bash
cube examples/charge-carrier/input --check
cube examples/charge-carrier/input
```

结果保存在 `build/charge-carrier/chain/result.json`。电子沿 x 方向的迁移率应接近 **0.02375 cm²/(V·s)**。详见[结果解读](docs/site/carrier-guide.md)。
