#!/bin/bash
#SBATCH --job-name=cube-dynamic
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:5090:2
#SBATCH --mem=64G
#SBATCH --output=dynamic-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${CUBE_PREFIX:-$HOME/opt/cube-0.1}/env.sh"
command -v gmx >/dev/null || { echo 'mm-vdw=tpr requires gmx on PATH' >&2; exit 1; }
cube input --check
srun -n1 cube input "$@"
