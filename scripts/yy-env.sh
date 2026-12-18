# Source from Bash in the login shell or in a Slurm batch script.
export CUBE_PREFIX="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export CUDA_HOME=/usr/local/cuda-12.8
if [[ -d "$CUBE_PREFIX/cache/cuda" ]]; then
    export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$CUBE_PREFIX/cache/cuda}"
    export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-$CUBE_PREFIX/cache/cupy}"
fi
case ":$PATH:" in
    *":$CUBE_PREFIX/bin:"*) ;;
    *) export PATH="$CUBE_PREFIX/bin:$CUDA_HOME/bin:$PATH" ;;
esac
case ":${LD_LIBRARY_PATH:-}:" in
    *":$CUDA_HOME/lib64:"*) ;;
    *) export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac
