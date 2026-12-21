# <img src="src/cube/assets/cube.svg" width="32" alt=""> Cube

[简体中文](README.md) · [Documentation (Chinese)](docs/README.md) · [Input template](input) · [v0.1](https://github.com/YuyiZhu/cube/releases/tag/v0.1) · [MIT license](LICENSE)

Cube models charge and exciton transport in organic materials. Starting from molecular dynamics trajectories or crystal structures, it uses [kinetic Monte Carlo (KMC)](docs/site/kmc-core.md) to estimate carrier mobilities, exciton lifetimes and travel distances. GPU4PySCF accelerates quantum chemistry calculations, and independent carrier trajectories can run in parallel on a GPU.

## Install

On Linux x86_64, install Git, a C compiler, and [uv](https://docs.astral.sh/uv/getting-started/installation/). The commands below build the CUDA 12 version. For a CPU-only build, replace `--cuda12` with `--cpu`.

```bash
git clone https://github.com/YuyiZhu/cube.git
cd cube
bash scripts/install.sh --cuda12 --prefix "$HOME/opt/cube-0.1"
source "$HOME/opt/cube-0.1/env.sh"
cube --version
```

## Run a mobility calculation

Run the [periodic chain example](examples/charge-carrier/input) from the repository root. It runs on the CPU and includes all the input data.

```bash
cube examples/charge-carrier/input --check
cube examples/charge-carrier/input
```

Open `build/charge-carrier/chain/result.json`. The electron mobility along x should be close to **0.02375 cm²/(V·s)**. See the [results guide (Chinese)](docs/site/carrier-guide.md).
