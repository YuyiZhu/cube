#!/usr/bin/env bash
# Linux user installation. No GPU is required on the build/login node.
set -euo pipefail
usage() {
    cat <<'EOF'
Usage: bash scripts/install.sh [--cuda12|--cpu] [--prefix DIR] [--jobs N]
                               [--all-native|--skip-native-kmc]
Default: CUDA 12.8, CPython 3.11, $HOME/opt/cube-0.1, 4 build jobs.
uv installs the locked dependencies, CMake and Ninja in a build environment.
C++ / Fortran / Rust targets are enabled when their compilers are available.
--all-native requires all three toolchains. --skip-native-kmc skips native KMC.
Environment: CUBE_PREFIX, CUBE_BUILD_JOBS, CUBE_BUILD_DIR, UV_OFFLINE.
EOF
}
fail() { printf 'cube install: %s\n' "$*" >&2; exit 1; }
src=$(cd "$(dirname "$0")/.." && pwd -P)
prefix=${CUBE_PREFIX:-"$HOME/opt/cube-0.1"}
jobs=${CUBE_BUILD_JOBS:-4}
mode=cuda12
native=auto
while (($#)); do
    case "$1" in
        --cuda12) mode=cuda12 ;;
        --cpu) mode=cpu ;;
        --all-native) native=all ;;
        --skip-native-kmc) native=none ;;
        --prefix|--jobs)
            (($# >= 2)) || fail "$1 needs a value"
            if [[ $1 == --prefix ]]; then prefix=$2; else jobs=$2; fi
            shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "unknown option $1 (see --help)" ;;
    esac
    shift
done
[[ $jobs =~ ^[1-9][0-9]*$ ]] || fail "invalid job count: $jobs"
[[ $(uname -s) == Linux ]] || fail "this installer targets Linux"
if [[ $mode == cuda12 && $(uname -m) != x86_64 ]]; then
    fail "GPU4PySCF CUDA 12 requires Linux x86_64; try --cpu"
fi
[[ -n $prefix ]] || fail "empty prefix"
prefix=$(realpath -m "$prefix")
[[ $prefix != / && $prefix != *[[:space:]]* && $prefix != *:* ]] ||
    fail "choose a dedicated prefix without spaces or colons"
marker="$prefix/.cube-elf-install"
if [[ -f $marker ]]; then
    [[ $(cat "$marker") == "$mode" ]] || fail "use a separate prefix for $mode"
elif [[ -e $prefix && -n $(ls -A "$prefix") ]]; then
    fail "$prefix is not an installation managed by this script. Use --prefix with an empty directory."
fi
command -v "${CC:-cc}" >/dev/null || fail "a C compiler is required to build the cube executable"
command -v uv >/dev/null || fail "install uv first: https://docs.astral.sh/uv/getting-started/installation/"
cpp=OFF
fortran=OFF
rust=OFF
if [[ $native != none ]]; then
    command -v "${CXX:-c++}" >/dev/null && cpp=ON
    command -v "${FC:-gfortran}" >/dev/null && fortran=ON
    if cargo --version >/dev/null 2>&1 && rustc --version >/dev/null 2>&1; then rust=ON; fi
fi
echo "Cube $mode | C++=$cpp Fortran=$fortran Rust=$rust | $prefix"
if [[ $native == all && $cpp$fortran$rust != ONONON ]]; then
    fail "missing native toolchain(s): check CXX, FC, cargo and rustc"
fi
build=$(realpath -m "${CUBE_BUILD_DIR:-$src/build/install-$mode}")
[[ $build != "$prefix" && $build != "$src" && $build != / && $build != "$prefix"/* ]] ||
    fail "use a separate build directory"
if [[ -e $build/venv && ! -f $build/.cube-build ]]; then
    fail "unmanaged build environment at $build/venv. Choose another CUBE_BUILD_DIR."
fi
[[ ! -L $build/venv ]] || fail "refusing to sync a symlinked environment"
umask 077
mkdir -p "$prefix" "$build"
touch "$build/.cube-build"
printf '%s\n' "$mode" > "$marker"
cd "$src"
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
export UV_PROJECT_ENVIRONMENT="$build/venv"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
extras=(--extra workflow --extra dos --extra dynamics --extra transport)
if [[ $mode == cuda12 ]]; then extras+=(--extra quantum-cuda12); fi
uv sync --locked --managed-python --python 3.11 --no-install-project --group installer "${extras[@]}"
py="$UV_PROJECT_ENVIRONMENT/bin/python"
uv pip check --python "$py"
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
cmake --fresh -S "$src" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DPython3_EXECUTABLE="$py" -DCUBE_BUILD_PYTHON=OFF -DCUBE_BUILD_EXECUTABLE=ON \
    -DCUBE_BUILD_CPP="$cpp" -DCUBE_BUILD_FORTRAN="$fortran" \
    -DCUBE_BUILD_RUST="$rust" -DBUILD_TESTING=ON
cmake --build "$build" --parallel "$jobs"
if [[ $cpp$fortran$rust != OFFOFFOFF ]]; then
    ctest --test-dir "$build" --output-on-failure
fi
cmake --install "$build"
install -m 644 input "$prefix/input"
install -m 644 scripts/env.sh "$prefix/env.sh"
if [[ $mode == cuda12 ]]; then
    mkdir -p "$prefix/cache/cuda" "$prefix/cache/cupy"
fi
install -d "$prefix/examples/yy" "$prefix/examples/parallel" "$prefix/examples/dynamic"
install -m 644 examples/yy/dynamic.input "$prefix/examples/dynamic/input"
install -m 644 examples/yy/dynamic.sbatch "$prefix/examples/dynamic/run.sbatch"
install -m 644 examples/yy/{h2-*.xyz,input,run.sbatch} "$prefix/examples/yy/"
install -m 644 examples/yy/README.md "$prefix/INSTALL.md"
install -m 644 examples/yy/parallel.input "$prefix/examples/parallel/input"
install -m 644 examples/yy/parallel.sbatch "$prefix/examples/parallel/run.sbatch"
install -m 644 examples/quantum/methods/manifest.json "$prefix/examples/parallel/"
install -d "$prefix/examples/reorganization/separated"
install -m 644 examples/reorganization/preopt.input "$prefix/examples/reorganization/"
install -m 644 examples/reorganization/separated/{coordinates.extxyz,topology.json,forcefield.json} \
    "$prefix/examples/reorganization/separated/"
"$py" -I cmake/check_executable.py "$prefix"
echo "ELF executable: $prefix/bin/cube"
echo "Installed. Run: source $prefix/env.sh"
