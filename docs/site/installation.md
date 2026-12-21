# 安装与命令

Linux x86_64 用户可以用 uv、C 编译器和 CMake 构建独立的 Cube 可执行程序。
新集成工作区位于 `cube`，命令均在该仓库根目录运行。

稳定版使用 `main`，开发版使用 `develop`。若需固定本次发布，将下面的 `--branch main` 改为 `--branch v0.1`。旧版单分支克隆的迁移命令见[安装与更新说明](https://github.com/YuyiZhu/cube/blob/main/examples/yy/README.md)。

```bash
git clone --branch main https://github.com/YuyiZhu/cube.git cube
cd cube
```

## 编译可执行程序

准备 Git、C 编译器和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。在源码根目录执行以下命令。

```bash
bash scripts/install.sh --cuda12 --prefix "$HOME/opt/cube-0.1" --jobs 4
source "$HOME/opt/cube-0.1/env.sh"
file "$CUBE_PREFIX/bin/cube"
cube --version
cube --help
```

安装脚本用 uv 获取构建用的 Python 3.11、Cython、CMake、Ninja 及锁定的依赖，启用 `CUBE_BUILD_EXECUTABLE` 并关闭 `CUBE_BUILD_PYTHON`。命令入口和调度器编译进 ELF 程序。私有 CPython、编译后的辅助模块、科学计算库和 GPU 运行库在 `libexec/cube` 中。可直接从计算目录执行 `cube input`。复制或移动安装时需保留整个目录。需要 GROMACS 读取 TPR 力场时请另外提供 `gmx`。

默认选择 CUDA 12.8，量化依赖含 GPU4PySCF 1.9.1、CuPy 13.4.1 和 cuTENSOR 2.2.0。在分配到 NVIDIA GPU 后运行 `cube-check-gpu` 验证张量收缩和 H₂ 单点。仅使用 CPU 时把 `--cuda12` 改成 `--cpu`。两个模式使用不同安装目录。

其他 KMC 编译目标按工具链自动检测，`--all-native` 要求具备 C++17、Fortran 和 Rust/Cargo，`--skip-native-kmc` 只跳过这些额外目标。安装到旧版目录时请选择空目录。更新同一版本时重新拉取源码并运行安装脚本。请避开正在使用该安装的计算任务。

## 开发用 Python 环境

下面的命令供开发人员从源码运行，已经编译了 ELF 的用户可以跳过。

```bash
uv sync --locked --extra workflow --extra transport --extra dynamics --extra dos
uv run --no-sync cube --help
uv run --no-sync cube-dos --help
uv run --no-sync cube-transfer --help
uv run --no-sync cube-surface-hopping --help
uv run --no-sync cube-kmc --help
```

只跑[通用 KMC](kmc-core.md)可使用 `uv sync --locked`。从已有网络计算[迁移率](carrier-guide.md)或[首次俘获](first-capture.md)只需加 `--extra transport`。重复同步时一次列出所需的全部 extra，避免移除前一次安装的依赖。

[单激子 KMC](exciton.md) 可只用标准库。解析对照和[片段表面跳跃](fragment-hopping.md)需要 `--extra dynamics`，从 MD 归档准备激子网络需要 `--extra workflow`。

[表面跳跃的 GPU 版](surface-cuda.md) 可单独安装。支持 CUDA 13 的驱动可用 `uv sync --locked --extra dynamics-cuda13`。

GPU 分子量化使用锁定的 GPU4PySCF/CuPy/CUDA 依赖，需要兼容的 NVIDIA GPU 与驱动。

```bash
uv sync --locked --extra workflow --extra quantum-cuda13
```

单体与周期 DOS 均可指定 `qc-engine = gpu-pyscf`。数值展宽、元素投影与有效 Hamiltonian 对角化可独立选择 `dos-backend = gpu`。周期量化使用 GPU4PySCF 的 PBC 接口，运行记录包含实际 SCF 类和显卡型号。

## 用 CMake 构建开发用 wheel 和原生库

准备 CMake 3.25 或更新版本、C++17 编译器、Fortran 编译器、Cargo/Rust、Python 3.11+ 和 uv。默认构建编译 C++、Fortran 和 Rust，调用 uv 生成 Python wheel。已有 Ninja 时可在首条 CMake 命令添加 `-G Ninja`。在 Linux 仓库根目录运行：

```bash
uv sync --locked --extra workflow --extra dos --extra dynamics --extra transport
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build/cmake --parallel
ctest --test-dir build/cmake --output-on-failure
cmake --install build/cmake --prefix "$HOME/.local"
```

安装前缀的 `bin/` 包含主命令 `cube`、Python 入口、`ukmc-cpp`、`ukmc-rust` 和 `ukmc-fortran`。Python 启动器使用 PATH 中的 `python3`；计算 DOS 或 QM/MM 时先激活装有相应科学依赖的环境。也可以直接在选定环境安装 `build/cmake/dist/` 下的 wheel。C++ 头文件与当前 Fortran 编译器生成的模块文件位于前缀的 `include/cube`。CMake 消费工程可通过 `find_package(Cube CONFIG REQUIRED)` 引用 `Cube::ukmc_cpp` 和 `Cube::ukmc_fortran`。

| 需要的产物 | 命令或配置 |
|---|---|
| wheel 和源码包 | `cmake --build build/cmake --target cube_package` |
| 只重新构建 Python wheel | `cmake --build build/cmake --target cube_python` |
| 四语言计时所需的原生程序 | `cmake --build build/cmake --target cube_benchmarks` |
| 同时构建并安装网页使用手册 | 配置时加 `-DCUBE_BUILD_DOCS=ON` 并在所选 Python 环境安装 `docs` extra |
| 只构建 C++/Fortran | 配置时加 `-DCUBE_BUILD_PYTHON=OFF -DCUBE_BUILD_RUST=OFF -DBUILD_TESTING=OFF` |
| 只使用 Python | `uv sync --locked`，按计算类型选择 extras |

单配置生成器的原生程序在 `build/cmake/bin/`。可用 CUBE_BUILD_CPP、CUBE_BUILD_FORTRAN、CUBE_BUILD_RUST 和 CUBE_BUILD_PYTHON 四个 CMake 选项选择语言。不同编译器或 Debug/Release 安装请各用一个前缀，以保持 Fortran 模块与库匹配。多配置生成器构建时使用 `--config Release`、测试时使用 `-C Release`、安装时使用 `--config Release`。CTest 会选择本次构建的程序做 Python、C++、Rust、Fortran 的逐事件比较。原 `scripts/build.py` 和 `scripts/check.py` 调用同一套 CMake 构建。GPU 量化按版本选用 `quantum-cuda12` 或 `quantum-cuda13`，避免在同一环境混装。

## 构建网页文档

```bash
uv sync --locked --extra docs
cmake -S . -B build/manual -DCUBE_BUILD_DOCS=ON -DBUILD_TESTING=OFF \
  -DCUBE_BUILD_CPP=OFF -DCUBE_BUILD_FORTRAN=OFF -DCUBE_BUILD_RUST=OFF \
  -DCUBE_BUILD_PYTHON=OFF -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build/manual --target cube_docs
uv run --no-sync python -m http.server 38501 --bind 127.0.0.1 --directory build/manual/html
```

生成的入口为 `build/manual/html/index.html`。可选执行
`cmake --install build/manual --prefix "$HOME/.local" --component Documentation` 安装手册。
网页含侧栏、搜索、代码块与数学公式。公式由 MathJax 显示，默认需要能访问其脚本来源。
源文档随软件版本管理。部署流程可使用相同静态构建产物，不需要将用户科学数据发布到网站。


## 从 Wren 迁移

安装包为 `cube`，Python 工作流命令为 `python -m cube input`，通用事件引擎可用 `cube-kmc`。
已有脚本的 `wren` 命令与 `import wren` 通过兼容入口调用同一实现。若按目录寻址，新提取默认写
`geometry.cube.h5`；已有的 `geometry.wren.h5` 也可按文件名或所在目录读取。
HDF5 中的版本标识（例如 `wren-geometry/2`）沿用原格式，cube-view 可以继续读取。
