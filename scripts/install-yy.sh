#!/usr/bin/env bash
# Offline build on c20. Run from a source tree with the yy build tools available.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd -P)
prefix=${CUBE_PREFIX:-"$HOME/opt/cube-0.1"}
tools=${CUBE_TOOLS:-"$HOME/opt/cube-build-kit"}
base=${CUBE_BASE_PYTHON:-"$HOME/opt/cube/python"}
build=${CUBE_BUILD_DIR:-"$src/build/yy"}
for path in tools/bin/uv tools/cmake/data/bin/cmake tools/plot/matplotlib rust/bin/cargo wheels; do
    [[ -e "$tools/$path" ]] || { echo "Missing $tools/$path. Set CUBE_TOOLS to the yy offline kit." >&2; exit 1; }
done
umask 077
export PATH="$tools/tools/bin:$tools/tools/cmake/data/bin:$tools/rust/bin:$PATH"
export UV_OFFLINE=1 UV_CACHE_DIR="$build/uv-cache" CARGO_HOME="$build/cargo-home"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for tool in cmake uv cargo rustc g++ gfortran; do
    command -v "$tool"
done
[[ "$prefix" = /* && "$prefix" != *" "* && "$prefix" != / ]]
mkdir -p "$prefix"
if [[ -e "$prefix/python" ]]; then
    test -f "$prefix/.cube-yy-runtime" || { echo "Refusing to replace an unmanaged Python in $prefix" >&2; exit 1; }
else
    test -x "$base/bin/python3.11"
    cp -a --reflink=auto "$base" "$prefix/python"
    touch "$prefix/.cube-yy-runtime"
fi
py="$prefix/python/bin/python3.11"
site="$prefix/python/lib/python3.11/site-packages"
printf '%s\n' "$prefix/share/cube/python" > "$site/cube-install.pth"
uv pip install --offline --no-index --find-links "$tools/wheels" --python "$py" \
    --link-mode copy --no-deps numpy==2.2.6 cupy-cuda12x==13.4.1 cutensor-cu12==2.2.0 cloudpickle==3.1.2
mkdir -p "$prefix/plot" "$prefix/cache/cuda" "$prefix/cache/cupy"
cp -a "$tools/tools/plot/." "$prefix/plot/"
printf '%s\n' "$prefix/plot" > "$site/cube-plot.pth"
"$py" -I -m pip check
"$py" -I -c 'from importlib.metadata import version
for name in ("numpy","scipy","geometric","pyscf","gpu4pyscf-cuda12x","gpu4pyscf-libxc-cuda12x","cupy-cuda12x","cutensor-cu12","MDAnalysis","h5py"):
    print(name, version(name))'
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DPython3_EXECUTABLE="$py" \
    -DCUBE_PIN_PYTHON=ON -DCUBE_BUILD_RUST=ON -DBUILD_TESTING=ON
cmake --build "$build" --parallel "${CUBE_BUILD_JOBS:-4}"
ctest --test-dir "$build" -E '^python_suite$' --output-on-failure
cmake --install "$build"
ln -sfn ../python/bin/python3.11 "$prefix/bin/cube-python"
install -m 644 "$src/input" "$prefix/input"
install -m 644 "$src/scripts/yy-env.sh" "$prefix/env.sh"
if [[ ! -e "$prefix/gromacs" && -x "$HOME/opt/cube/gromacs/bin.SSE2/gmx" ]]; then
    cp -a --reflink=auto "$HOME/opt/cube/gromacs" "$prefix/gromacs"
fi
if [[ -x "$prefix/gromacs/bin.SSE2/gmx" ]]; then
    test -s "$prefix/gromacs/share/gromacs/top/residuetypes.dat"
    install -m 755 "$src/scripts/yy-gmx.sh" "$prefix/bin/gmx"
fi
install -d "$prefix/examples/yy"
install -m 644 "$src"/examples/yy/{h2-*.xyz,input,run.sbatch} "$prefix/examples/yy/"
install -m 644 "$src/examples/yy/README.md" "$prefix/INSTALL-YY.md"
install -d "$prefix/examples/parallel"
install -m 644 "$src/examples/yy/parallel.input" "$prefix/examples/parallel/input"
install -m 644 "$src/examples/yy/parallel.sbatch" "$prefix/examples/parallel/run.sbatch"
install -m 644 "$src/examples/quantum/methods/manifest.json" "$prefix/examples/parallel/"
"$prefix/bin/cube" --help
