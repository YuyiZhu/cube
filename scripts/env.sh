# Source from Bash before running Cube, including in Slurm batch scripts.
export CUBE_PREFIX="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ ${PATH%%:*} != "$CUBE_PREFIX/bin" ]]; then
    export PATH="$CUBE_PREFIX/bin:$PATH"
fi
if [[ $(<"$CUBE_PREFIX/.cube-elf-install") == cuda12 ]]; then
    export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$CUBE_PREFIX/cache/cuda}"
    export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-$CUBE_PREFIX/cache/cupy}"
fi
