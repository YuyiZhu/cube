#!/bin/bash
#SBATCH --job-name=p3ht-qm-kmc
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=7-00:00:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/src:$PWD/examples/p3ht"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PATH="/opt/cuda-13.4/bin:$PATH"
export LD_LIBRARY_PATH="/opt/cuda-13.4/lib64:${LD_LIBRARY_PATH:-}"
PY=$HOME/cube-transfer-validation-20261106/.venv/bin/python
sha256sum -c production.sha256
g++ -O3 -std=c++17 -Icpp/include examples/p3ht/walk.cpp -o walk
"$PY" -u examples/p3ht/segment_qc.py
"$PY" -u examples/p3ht/segment_transport.py
echo PIPELINE_FINISHED
